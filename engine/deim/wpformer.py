"""
WPFormer-Det: WPFormer (CVPR 2025) converted to a box detector inside DEIM / D-FINE.

What is kept from WPFormer (fengyan-cv/WPFormer, model/WPFormer.py + model/wavelet.py):
  * PVTv2 backbone (engine/backbone/pvtv2.py)
  * WPFormer FPN neck (Translayer 1x1 + top-down upsample-add + 3x3 conv), channel=64
  * the decoder cross-attention: WCA branch (Haar DWT, MSCW-modulated high frequency, attention)
    and PCA branch (prototype learning + MSCW gating), computed in parallel and summed,
    each decoder layer attending ONE feature level, coarse -> fine (1/32, 1/16, 1/8)

What comes from D-FINE / DEIM:
  * query selection, anchor-box queries, layer-by-layer FDR box refinement, denoising,
    MAL / FGL / DDF losses, Dense O2O augmentation (all unchanged, see dfine_decoder.py)

Detection-specific adaptations (documented in 05_detection_conversion.md):
  1. PCA: WPFormer adds prototype k to query k (requires #prototypes == #queries == 16).
     Detection needs ~300 queries, so each query now aggregates the 16 prototypes with
     softmax(q p^T / sqrt(d)) before the same MSCW gating.
  2. WCA: no square-feature-map assumption (H, W passed explicitly); odd sizes are padded.
  3. Keys get a sine positional embedding + per-level embedding, as in WPFormer.
"""
import math
from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core import register
from .dfine_decoder import DFINETransformer

__all__ = ['WPFormerFPN', 'WPFormerDFINETransformer', 'WPFormerDFINETransformerM1', 'WPFormerDFINETransformerM2',
           'DEIMCriterionOrient', 'DFINETransformerLocal']


# ----------------------------------------------------------------------------- WPFormer blocks
class convbnrelu(nn.Module):
    def __init__(self, in_channel, out_channel, k=3, s=1, p=1, g=1, d=1, bias=False, bn=True, relu=True):
        super().__init__()
        conv = [nn.Conv2d(in_channel, out_channel, k, s, p, dilation=d, groups=g, bias=bias)]
        if bn:
            conv.append(nn.BatchNorm2d(out_channel))
        if relu:
            conv.append(nn.ReLU(inplace=True))
        self.conv = nn.Sequential(*conv)

    def forward(self, x):
        return self.conv(x)


class BasicConv2d(nn.Module):
    """WPFormer's BasicConv2d: conv + BN (its ReLU is defined but never applied)."""
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1):
        super().__init__()
        self.conv = nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride,
                              padding=padding, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_planes)

    def forward(self, x):
        return self.bn(self.conv(x))


class DSConv3x3(nn.Module):
    def __init__(self, in_channel, out_channel, stride=1, dilation=1, relu=True):
        super().__init__()
        self.conv = nn.Sequential(
            convbnrelu(in_channel, in_channel, k=3, s=stride, p=dilation, d=dilation, g=in_channel),
            convbnrelu(in_channel, out_channel, k=1, s=1, p=0, relu=relu),
        )

    def forward(self, x):
        return self.conv(x)


class MSCW(nn.Module):
    """Multi-scale channel weights (paper: MSCM). Token-wise local branch + global (mean) branch."""
    def __init__(self, d_model=64):
        super().__init__()
        self.local_attn = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, d_model))
        self.global_attn = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, d_model))

    def forward(self, x):
        pool = torch.mean(x, dim=1, keepdim=True)
        return torch.sigmoid(self.local_attn(x) + self.global_attn(pool))


class WavePool(nn.Module):
    """Fixed (non-learnable) Haar DWT, identical filters to WPFormer's wavelet.get_wav()."""
    def __init__(self, in_channels):
        super().__init__()
        L = torch.tensor([[1., 1.]]) / math.sqrt(2)
        H = torch.tensor([[-1., 1.]]) / math.sqrt(2)
        filters = {'LL': L.t() * L, 'LH': L.t() * H, 'HL': H.t() * L, 'HH': H.t() * H}
        for k, f in filters.items():
            self.register_buffer(k, f.reshape(1, 1, 2, 2).repeat(in_channels, 1, 1, 1), persistent=False)
        self.c = in_channels

    def forward(self, x):
        w = lambda k: getattr(self, k).to(x.dtype)
        return tuple(F.conv2d(x, w(k), stride=2, groups=self.c) for k in ('LL', 'LH', 'HL', 'HH'))


def sine_pos_embed(h, w, dim, device, dtype, temperature=10000.):
    """Normalised 2D sine embedding (same formula as WPFormer's PositionEmbeddingSine), shape [h*w, dim]."""
    npf = dim // 2
    y = (torch.arange(1, h + 1, device=device, dtype=torch.float32) / (h + 1e-6) * 2 * math.pi)
    x = (torch.arange(1, w + 1, device=device, dtype=torch.float32) / (w + 1e-6) * 2 * math.pi)
    dim_t = torch.arange(npf, device=device, dtype=torch.float32)
    dim_t = temperature ** (2 * (dim_t // 2) / npf)
    px = x[:, None] / dim_t
    py = y[:, None] / dim_t
    px = torch.stack((px[:, 0::2].sin(), px[:, 1::2].cos()), dim=2).flatten(1)  # [w, npf]
    py = torch.stack((py[:, 0::2].sin(), py[:, 1::2].cos()), dim=2).flatten(1)  # [h, npf]
    pos = torch.cat((py[:, None, :].expand(h, w, npf), px[None, :, :].expand(h, w, npf)), dim=-1)
    return pos.reshape(h * w, dim).to(dtype)


# ----------------------------------------------------------------------------- neck
@register()
class WPFormerFPN(nn.Module):
    """WPFormer's neck. Input: PVTv2 stages (strides 4, 8, 16, 32).
    Output (strides 8, 16, 32): [d2, d3, x4_t] exactly as WPFormer feeds its decoder
    (note x4_t is the stride-32 feature *before* FPN fusion, as in the original code).
    If return_stride4=True, d1 (stride 4) is appended as a 4th output (for auxiliary heads)."""

    def __init__(self, in_channels=[64, 128, 320, 512], channel=64, return_stride4=False):
        super().__init__()
        self.return_stride4 = return_stride4
        self.Translayer2_1 = BasicConv2d(in_channels[1], channel, 1)
        self.Translayer3_1 = BasicConv2d(in_channels[2], channel, 1)
        self.Translayer4_1 = BasicConv2d(in_channels[3], channel, 1)
        self.latlayer2 = BasicConv2d(channel, channel, 1)
        self.latlayer3 = BasicConv2d(channel, channel, 1)
        self.outconv2 = convbnrelu(channel, channel, k=3, s=1, p=1)
        self.outconv3 = convbnrelu(channel, channel, k=3, s=1, p=1)
        if return_stride4:
            self.Translayer1_1 = BasicConv2d(in_channels[0], channel, 1)
            self.latlayer1 = BasicConv2d(channel, channel, 1)
            self.outconv1 = convbnrelu(channel, channel, k=3, s=1, p=1)

    @staticmethod
    def up_add(x, y):
        return F.interpolate(x, size=y.shape[-2:], mode='bilinear', align_corners=False) + y

    def forward(self, feats: List[torch.Tensor]):
        x1, x2, x3, x4 = feats
        x2_t, x3_t, x4_t = self.Translayer2_1(x2), self.Translayer3_1(x3), self.Translayer4_1(x4)
        d3 = self.outconv3(self.up_add(x4_t, self.latlayer3(x3_t)))
        d2 = self.outconv2(self.up_add(d3, self.latlayer2(x2_t)))
        outs = [d2, d3, x4_t]
        if self.return_stride4:
            d1 = self.outconv1(self.up_add(d2, self.latlayer1(self.Translayer1_1(x1))))
            outs.append(d1)
        return outs


# ----------------------------------------------------------------------------- decoder cross-attention
class WPCrossAttention(nn.Module):
    """WPFormer's MultiheadAttention (WCA + PCA in parallel) with D-FINE's cross-attention interface:
    forward(query, reference_points, value, spatial_shapes); value is D-FINE's per-level split
    [bs, n_head, head_dim, H*W]. reference_points are not used (dense attention, as in WPFormer)."""

    def __init__(self, d_model=256, n_head=8, level_idx=0, proto_size=16, dropout=0.0):
        super().__init__()
        self.d_model = d_model
        self.level_idx = level_idx
        self.level_embed = nn.Parameter(torch.zeros(d_model))
        # WCA
        self.pool = WavePool(d_model)
        self.attn_wca = nn.MultiheadAttention(d_model, n_head, dropout=dropout, batch_first=True)
        self.mscw1 = MSCW(d_model)
        self.norm1 = nn.LayerNorm(d_model)
        # PCA
        self.proto_size = proto_size
        self.conv3x3 = DSConv3x3(d_model, d_model)
        self.Mheads = nn.Linear(d_model, proto_size, bias=False)
        self.mscw2 = MSCW(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        nn.init.normal_(self.level_embed, std=0.02)

    def level_map(self, value, spatial_shapes):
        v = value[self.level_idx]                        # [bs, n_head, head_dim, H*W]
        bs = v.shape[0]
        h, w = spatial_shapes[self.level_idx]
        feat = v.reshape(bs, self.d_model, h, w)         # head-major channel order == original order
        pos = sine_pos_embed(h, w, self.d_model, v.device, v.dtype)       # [h*w, C]
        key = feat.flatten(2).transpose(1, 2) + pos[None] + self.level_embed.to(v.dtype)  # [bs, HW, C]
        feat = key.transpose(1, 2).reshape(bs, self.d_model, h, w)       # WPFormer builds feat from key
        return feat, key, h, w

    def forward(self, query, reference_points, value, spatial_shapes):
        feat, key, h, w = self.level_map(value, spatial_shapes)
        bs = query.shape[0]

        # ---------------- WCA (wavelet-enhanced cross-attention)
        fpad = F.pad(feat, (0, w % 2, 0, h % 2))
        LL, LH, HL, HH = self.pool(fpad)
        high_fre = (HL + LH + HH).flatten(2).transpose(1, 2)
        low_fre = LL.flatten(2).transpose(1, 2)
        wei = self.mscw1(high_fre + low_fre)
        fre = wei * high_fre + low_fre
        x1 = self.attn_wca(query=query, key=fre, value=fre, need_weights=False)[0]
        x1 = self.norm1(x1 + query)

        # ---------------- PCA (prototype-guided cross-attention)
        t = self.conv3x3(feat).flatten(2).transpose(1, 2)              # [bs, HW, C]
        weights = F.softmax(self.Mheads(t), dim=1)                     # softmax over spatial tokens
        protos = weights.transpose(1, 2) @ key                         # [bs, P, C]
        # adaptation: each query aggregates the P prototypes (WPFormer: protos[k] + query[k])
        sim = (query @ protos.transpose(1, 2)) / math.sqrt(self.d_model)
        agg = F.softmax(sim, dim=-1) @ protos                          # [bs, Nq, C]
        attn = self.mscw2(agg + query)
        x2 = self.norm2(query * attn + query)

        return x1 + x2


@register()
class WPFormerDFINETransformer(DFINETransformer):
    """D-FINE decoder whose deformable cross-attention is replaced by WPFormer's WCA+PCA.
    level_order: feature level attended by decoder layer i (cycled). Levels are indexed in
    encoder output order (0: stride 8, 1: stride 16, 2: stride 32); WPFormer goes coarse -> fine."""
    __share__ = ['num_classes', 'eval_spatial_size']

    def __init__(self,
                 num_classes=80,
                 hidden_dim=256,
                 num_queries=300,
                 feat_channels=[64, 64, 64],
                 feat_strides=[8, 16, 32],
                 num_levels=3,
                 num_points=4,
                 nhead=8,
                 num_layers=3,
                 dim_feedforward=1024,
                 dropout=0.,
                 activation="relu",
                 num_denoising=100,
                 label_noise_ratio=0.5,
                 box_noise_scale=1.0,
                 learn_query_content=False,
                 eval_spatial_size=None,
                 eval_idx=-1,
                 eps=1e-2,
                 aux_loss=True,
                 cross_attn_method='default',
                 query_select_method='default',
                 reg_max=32,
                 reg_scale=4.,
                 layer_scale=1,
                 mlp_act='relu',
                 level_order=[2, 1, 0],
                 proto_size=16,
                 ):
        assert layer_scale == 1, 'WPFormer-Det keeps all decoder layers at the same width'
        super().__init__(num_classes=num_classes, hidden_dim=hidden_dim, num_queries=num_queries,
                         feat_channels=feat_channels, feat_strides=feat_strides, num_levels=num_levels,
                         num_points=num_points, nhead=nhead, num_layers=num_layers,
                         dim_feedforward=dim_feedforward, dropout=dropout, activation=activation,
                         num_denoising=num_denoising, label_noise_ratio=label_noise_ratio,
                         box_noise_scale=box_noise_scale, learn_query_content=learn_query_content,
                         eval_spatial_size=eval_spatial_size, eval_idx=eval_idx, eps=eps, aux_loss=aux_loss,
                         cross_attn_method=cross_attn_method, query_select_method=query_select_method,
                         reg_max=reg_max, reg_scale=reg_scale, layer_scale=layer_scale, mlp_act=mlp_act)
        self.level_order = list(level_order)
        for i, layer in enumerate(self.decoder.layers):
            layer.cross_attn = WPCrossAttention(hidden_dim, nhead, level_idx=self.level_order[i % len(self.level_order)],
                                                proto_size=proto_size, dropout=dropout)


# ============================================================================= Module 1
# Orientation-aware WCA (template-free):
#   (a) an orientation head on the stride-4 FPN feature d1, supervised with trace-direction targets
#       (18 x 10-deg bins + background, see orient.py; gaps inside open-circuit boxes carry the trace direction);
#   (b) its predicted orientation distribution is projected and added to the keys of every decoder level
#       (zero-initialised, so training starts from the baseline behaviour);
#   (c) the WCA no longer sums LH + HL + HH: each sub-band gets its own MSCW gate.
class OrientHead(nn.Module):
    def __init__(self, in_ch=64, mid=64, n_out=19):
        super().__init__()
        self.net = nn.Sequential(convbnrelu(in_ch, mid, 3, 1, 1), convbnrelu(mid, mid, 3, 1, 1), nn.Conv2d(mid, n_out, 1))

    def forward(self, x):
        return self.net(x)


class WPCrossAttentionM1(WPCrossAttention):
    def __init__(self, d_model=256, n_head=8, level_idx=0, proto_size=16, dropout=0.0,
                 n_orient=19, direction_gating=True, orient_embed=True):
        super().__init__(d_model, n_head, level_idx, proto_size, dropout)
        self.direction_gating, self.use_orient_embed = direction_gating, orient_embed
        if direction_gating:
            del self.mscw1
            self.mscw_dir = nn.ModuleList([MSCW(d_model) for _ in range(3)])   # LH, HL, HH
        if orient_embed:
            self.orient_proj = nn.Conv2d(n_orient, d_model, 1)
            nn.init.zeros_(self.orient_proj.weight)
            nn.init.zeros_(self.orient_proj.bias)
        self.orient_prior = None   # set by the decoder before every forward

    def forward(self, query, reference_points, value, spatial_shapes):
        feat, key, h, w = self.level_map(value, spatial_shapes)
        if self.use_orient_embed and self.orient_prior is not None:
            p = F.adaptive_avg_pool2d(self.orient_prior.to(feat.dtype), (h, w))
            feat = feat + self.orient_proj(p)
            key = feat.flatten(2).transpose(1, 2)

        # ---------------- WCA, direction-separated gating
        fpad = F.pad(feat, (0, w % 2, 0, h % 2))
        LL, LH, HL, HH = self.pool(fpad)
        low_fre = LL.flatten(2).transpose(1, 2)
        if self.direction_gating:
            fre = low_fre
            for gate, band in zip(self.mscw_dir, (LH, HL, HH)):
                b = band.flatten(2).transpose(1, 2)
                fre = fre + gate(b + low_fre) * b
        else:
            high_fre = (HL + LH + HH).flatten(2).transpose(1, 2)
            fre = self.mscw1(high_fre + low_fre) * high_fre + low_fre
        x1 = self.attn_wca(query=query, key=fre, value=fre, need_weights=False)[0]
        x1 = self.norm1(x1 + query)

        # ---------------- PCA (unchanged from the baseline adaptation)
        t = self.conv3x3(feat).flatten(2).transpose(1, 2)
        weights = F.softmax(self.Mheads(t), dim=1)
        protos = weights.transpose(1, 2) @ key
        sim = (query @ protos.transpose(1, 2)) / math.sqrt(self.d_model)
        agg = F.softmax(sim, dim=-1) @ protos
        attn = self.mscw2(agg + query)
        x2 = self.norm2(query * attn + query)
        return x1 + x2


@register()
class WPFormerDFINETransformerM1(WPFormerDFINETransformer):
    """WPFormer-Det decoder + Module 1. Expects 4 encoder outputs: [d2, d3, x4_t, d1] (WPFormerFPN return_stride4)."""
    __share__ = ['num_classes', 'eval_spatial_size']

    def __init__(self,
                 num_classes=80, hidden_dim=256, num_queries=300, feat_channels=[64, 64, 64], feat_strides=[8, 16, 32],
                 num_levels=3, num_points=4, nhead=8, num_layers=3, dim_feedforward=1024, dropout=0., activation="relu",
                 num_denoising=100, label_noise_ratio=0.5, box_noise_scale=1.0, learn_query_content=False,
                 eval_spatial_size=None, eval_idx=-1, eps=1e-2, aux_loss=True, cross_attn_method='default',
                 query_select_method='default', reg_max=32, reg_scale=4., layer_scale=1, mlp_act='relu',
                 level_order=[2, 1, 0], proto_size=16,
                 orient_in_channels=64, n_orient=19, direction_gating=True, orient_embed=True, orient_head=True):
        # orient_head=False (with direction_gating=False, orient_embed=False) removes every part of Module 1:
        # used by the "baseline + Module 2" ablation, where d1 is only consumed by Module 2.
        assert orient_head or not orient_embed, 'orient_embed needs the orientation head'
        super().__init__(num_classes=num_classes, hidden_dim=hidden_dim, num_queries=num_queries,
                         feat_channels=feat_channels, feat_strides=feat_strides, num_levels=num_levels,
                         num_points=num_points, nhead=nhead, num_layers=num_layers, dim_feedforward=dim_feedforward,
                         dropout=dropout, activation=activation, num_denoising=num_denoising,
                         label_noise_ratio=label_noise_ratio, box_noise_scale=box_noise_scale,
                         learn_query_content=learn_query_content, eval_spatial_size=eval_spatial_size,
                         eval_idx=eval_idx, eps=eps, aux_loss=aux_loss, cross_attn_method=cross_attn_method,
                         query_select_method=query_select_method, reg_max=reg_max, reg_scale=reg_scale,
                         layer_scale=layer_scale, mlp_act=mlp_act, level_order=level_order, proto_size=proto_size)
        for i, layer in enumerate(self.decoder.layers):
            layer.cross_attn = WPCrossAttentionM1(hidden_dim, nhead, level_idx=self.level_order[i % len(self.level_order)],
                                                  proto_size=proto_size, dropout=dropout, n_orient=n_orient,
                                                  direction_gating=direction_gating, orient_embed=orient_embed)
        self.orient_head = OrientHead(orient_in_channels, 64, n_orient) if orient_head else None

    def forward(self, feats, targets=None):
        assert len(feats) == 4, 'Module 1 needs the stride-4 feature (WPFormerFPN.return_stride4: True)'
        if self.orient_head is None:
            return super().forward(feats[:3], targets)
        logits = self.orient_head(feats[3])
        prior = F.softmax(logits.float(), dim=1)
        for layer in self.decoder.layers:
            layer.cross_attn.orient_prior = prior
        out = super().forward(feats[:3], targets)
        for layer in self.decoder.layers:
            layer.cross_attn.orient_prior = None
        if self.training:
            out['orient_logits'] = logits
        return out


@register()
class DEIMCriterionOrient(nn.Module):
    """DEIMCriterion + cross-entropy on the orientation map (ignore=255, background class down-weighted)."""
    __share__ = ['num_classes', ]
    __inject__ = ['matcher', ]

    def __init__(self, matcher, weight_dict, losses, alpha=0.2, gamma=2.0, num_classes=80, reg_max=32,
                 boxes_weight_format=None, share_matched_indices=False, mal_alpha=None, use_uni_set=True,
                 orient_weight=1.0, orient_bg_weight=0.2, n_orient=19):
        super().__init__()
        from .deim_criterion import DEIMCriterion
        self.det = DEIMCriterion(matcher, weight_dict, losses, alpha, gamma, num_classes, reg_max,
                                 boxes_weight_format, share_matched_indices, mal_alpha, use_uni_set)
        cw = torch.ones(n_orient)
        cw[n_orient - 1] = orient_bg_weight
        self.register_buffer('orient_class_weight', cw, persistent=False)
        self.orient_weight = orient_weight

    def forward(self, outputs, targets, **kwargs):
        losses = self.det(outputs, targets, **kwargs)
        if 'orient_logits' in outputs and all('orient' in t for t in targets):
            logits = outputs['orient_logits'].float()
            gt = torch.stack([t['orient'] for t in targets]).long().to(logits.device)
            if gt.shape[-2:] != logits.shape[-2:]:
                gt = F.interpolate(gt[:, None].float(), size=logits.shape[-2:], mode='nearest')[:, 0].long()
            if (gt != 255).any():
                l = F.cross_entropy(logits, gt, weight=self.orient_class_weight, ignore_index=255)
            else:
                l = logits.sum() * 0.0
            losses['loss_orient'] = l * self.orient_weight
        return losses


# ============================================================================= Module 2
# Gap-context PCA (template-free):
#   WPFormer-Det's decoder attention is global (reference boxes unused) and coarse: after the Haar DWT the WCA
#   sees an open circuit as 0.8 / 1.6 / 3.2 tokens, and the 16 PCA prototypes summarise the whole image.
#   Module 2 gives every query a box-aligned, high-resolution view of its own candidate:
#   (a) a G x G grid of bilinear samples of the stride-4 FPN feature d1, over the query's reference box
#       enlarged `local_expand` times, so both ends of a gap are inside the window (DsPCBSD+ only keeps opens
#       whose two ends are visible);
#   (b) the samples (+ a learned grid-position embedding: inside / outside / which side of the box) are
#       pooled into `local_protos` local prototypes with the same soft spatial assignment as WPFormer's PCA;
#   (c) the query attends the union {16 global prototypes (the board's normal layout), local prototypes
#       (this candidate)} in ONE softmax, followed by the unchanged MSCW gating. No zero-initialised side path.
#   WCA keeps Module 1 (direction-separated gating + orientation embedding).
def fixed_partition_weights(grid=9, protos=8):
    """Equal-weight, NON-overlapping 2 x (protos/2) partition of the grid x grid samples (row-major), [G2, Pl].
    9 x 9 with 8 cells: rows split 5 + 4, columns 3 + 2 + 2 + 2 (np.array_split order); each column sums to 1."""
    assert protos % 2 == 0, 'fixed aggregation uses 2 rows of protos/2 cells'
    rows = np.array_split(np.arange(grid), 2)
    cols = np.array_split(np.arange(grid), protos // 2)
    w = torch.zeros(grid * grid, protos)
    for ri, rr in enumerate(rows):
        for ci, cc in enumerate(cols):
            idx = [r * grid + c for r in rr for c in cc]
            w[idx, ri * (protos // 2) + ci] = 1.0 / len(idx)
    return w


def _init_local(mod, c, d_model, local_grid, local_expand, local_protos, local_min_cells, local_agg):
    """Module 2 local-prototype parameters (shared by WPCrossAttentionM2 and DeformLocalCrossAttention).
    local_agg='learned': WPFormer-PCA soft spatial assignment (content + position-specific bias);
    local_agg='fixed'  : ablation A, equal-weight non-overlapping 2 x (Pl/2) partition of the same samples."""
    assert local_agg in ('learned', 'fixed')
    mod.local_in_channels = c
    mod.local_agg = local_agg
    mod.local_expand, mod.local_min_cells = float(local_expand), float(local_min_cells)
    if local_agg == 'learned':
        mod.local_conv = DSConv3x3(c, c)                                    # assignment features (PCA: conv3x3)
        mod.local_heads = nn.Linear(c, local_protos, bias=False)            # PCA: Mheads
        mod.local_head_bias = nn.Parameter(torch.zeros(local_grid ** 2, local_protos))   # position-specific
    else:
        mod.register_buffer('local_fixed_w', fixed_partition_weights(local_grid, local_protos), persistent=False)
    mod.local_pos = nn.Parameter(torch.zeros(local_grid ** 2, c))       # grid-position embedding (kept in both)
    nn.init.normal_(mod.local_pos, std=0.02)
    # projection AFTER pooling (linear, so identical to projecting every sample, but G*G times cheaper)
    mod.local_proj = nn.Sequential(nn.Linear(c, d_model), nn.LayerNorm(d_model))
    lin = torch.linspace(-0.5, 0.5, local_grid)
    ys, xs = torch.meshgrid(lin, lin, indexing='ij')
    mod.register_buffer('local_offsets', torch.stack([xs, ys], -1).reshape(-1, 2), persistent=False)
    mod.local_feat = None      # stride-4 feature, set by the decoder before every forward
    mod.use_local = True       # inference-time ablation switch


class WPCrossAttentionM2(WPCrossAttentionM1):
    def __init__(self, d_model=256, n_head=8, level_idx=0, proto_size=16, dropout=0.0,
                 n_orient=19, direction_gating=True, orient_embed=True,
                 local_in_channels=64, local_grid=9, local_expand=2.0, local_protos=8, local_min_cells=8.0,
                 local_agg='learned'):
        super().__init__(d_model, n_head, level_idx, proto_size, dropout, n_orient, direction_gating, orient_embed)
        _init_local(self, local_in_channels, d_model, local_grid, local_expand, local_protos, local_min_cells, local_agg)
        self.use_global = True

    def local_windows(self, ref, h1, w1):
        """ref [bs, Nq, 4] normalised cxcywh -> sample points [bs, Nq, G*G, 2] (normalised x, y)."""
        min_wh = ref.new_tensor([self.local_min_cells / w1, self.local_min_cells / h1])
        win = torch.maximum(ref[..., 2:] * self.local_expand, min_wh)
        return ref[..., None, :2] + self.local_offsets.to(ref.dtype) * win[..., None, :]

    def local_prototypes(self, fmap, reference_points):
        ref = reference_points[:, :, 0, :] if reference_points.dim() == 4 else reference_points
        h1, w1 = fmap.shape[-2:]
        pts = self.local_windows(ref.float(), h1, w1)                       # [bs, Nq, G2, 2]
        if self.local_agg == 'fixed':
            v = F.grid_sample(fmap.float(), pts * 2 - 1, mode='bilinear', padding_mode='zeros', align_corners=False)
            v = v.permute(0, 2, 3, 1)                                       # [bs, Nq, G2, C]
            pooled = self.local_fixed_w.t() @ (v + self.local_pos)          # [bs, Nq, Pl, C_in]
            return self.local_proj(pooled)
        fm = torch.cat([fmap, self.local_conv(fmap)], 1).float()
        s = F.grid_sample(fm, pts * 2 - 1, mode='bilinear', padding_mode='zeros', align_corners=False)
        s = s.permute(0, 2, 3, 1)                                           # [bs, Nq, G2, 2C]
        v, a = s.split(self.local_in_channels, dim=-1)
        w = F.softmax(self.local_heads(a).float() + self.local_head_bias, dim=2)   # soft assignment over G2
        pooled = w.transpose(2, 3) @ (v + self.local_pos)                   # [bs, Nq, Pl, C_in]
        return self.local_proj(pooled)                                      # [bs, Nq, Pl, d_model]

    def forward(self, query, reference_points, value, spatial_shapes):
        feat, key, h, w = self.level_map(value, spatial_shapes)
        if self.use_orient_embed and self.orient_prior is not None:
            p = F.adaptive_avg_pool2d(self.orient_prior.to(feat.dtype), (h, w))
            feat = feat + self.orient_proj(p)
            key = feat.flatten(2).transpose(1, 2)

        # ---------------- WCA (Module 1, unchanged)
        fpad = F.pad(feat, (0, w % 2, 0, h % 2))
        LL, LH, HL, HH = self.pool(fpad)
        low_fre = LL.flatten(2).transpose(1, 2)
        if self.direction_gating:
            fre = low_fre
            for gate, band in zip(self.mscw_dir, (LH, HL, HH)):
                b = band.flatten(2).transpose(1, 2)
                fre = fre + gate(b + low_fre) * b
        else:
            high_fre = (HL + LH + HH).flatten(2).transpose(1, 2)
            fre = self.mscw1(high_fre + low_fre) * high_fre + low_fre
        x1 = self.attn_wca(query=query, key=fre, value=fre, need_weights=False)[0]
        x1 = self.norm1(x1 + query)

        # ---------------- PCA with global (image) + local (gap-context) prototypes
        t = self.conv3x3(feat).flatten(2).transpose(1, 2)
        weights = F.softmax(self.Mheads(t), dim=1)
        protos = weights.transpose(1, 2) @ key                                       # [bs, P, C]
        sim_g = (query @ protos.transpose(1, 2)) / math.sqrt(self.d_model)          # [bs, Nq, P]
        if self.use_local and self.local_feat is not None:
            lp = self.local_prototypes(self.local_feat, reference_points).to(query.dtype)  # [bs, Nq, Pl, C]
            sim_l = (query.unsqueeze(2) * lp).sum(-1) / math.sqrt(self.d_model)     # [bs, Nq, Pl]
            if not self.use_global:
                sim_g = torch.full_like(sim_g, float('-inf'))
            att = F.softmax(torch.cat([sim_g, sim_l], dim=-1).float(), dim=-1).to(query.dtype)
            P = protos.shape[1]
            agg = att[..., :P] @ protos + (att[..., P:, None] * lp).sum(2)
        else:
            agg = F.softmax(sim_g, dim=-1) @ protos
        attn = self.mscw2(agg + query)
        x2 = self.norm2(query * attn + query)
        return x1 + x2


@register()
class WPFormerDFINETransformerM2(WPFormerDFINETransformerM1):
    """WPFormer-Det decoder + Module 1 + Module 2 (gap-context PCA). Expects [d2, d3, x4_t, d1]."""
    __share__ = ['num_classes', 'eval_spatial_size']

    def __init__(self,
                 num_classes=80, hidden_dim=256, num_queries=300, feat_channels=[64, 64, 64], feat_strides=[8, 16, 32],
                 num_levels=3, num_points=4, nhead=8, num_layers=3, dim_feedforward=1024, dropout=0., activation="relu",
                 num_denoising=100, label_noise_ratio=0.5, box_noise_scale=1.0, learn_query_content=False,
                 eval_spatial_size=None, eval_idx=-1, eps=1e-2, aux_loss=True, cross_attn_method='default',
                 query_select_method='default', reg_max=32, reg_scale=4., layer_scale=1, mlp_act='relu',
                 level_order=[2, 1, 0], proto_size=16,
                 orient_in_channels=64, n_orient=19, direction_gating=True, orient_embed=True, orient_head=True,
                 local_grid=9, local_expand=2.0, local_protos=8, local_min_cells=8.0, local_agg='learned'):
        super().__init__(num_classes=num_classes, hidden_dim=hidden_dim, num_queries=num_queries,
                         feat_channels=feat_channels, feat_strides=feat_strides, num_levels=num_levels,
                         num_points=num_points, nhead=nhead, num_layers=num_layers, dim_feedforward=dim_feedforward,
                         dropout=dropout, activation=activation, num_denoising=num_denoising,
                         label_noise_ratio=label_noise_ratio, box_noise_scale=box_noise_scale,
                         learn_query_content=learn_query_content, eval_spatial_size=eval_spatial_size,
                         eval_idx=eval_idx, eps=eps, aux_loss=aux_loss, cross_attn_method=cross_attn_method,
                         query_select_method=query_select_method, reg_max=reg_max, reg_scale=reg_scale,
                         layer_scale=layer_scale, mlp_act=mlp_act, level_order=level_order, proto_size=proto_size,
                         orient_in_channels=orient_in_channels, n_orient=n_orient,
                         direction_gating=direction_gating, orient_embed=orient_embed, orient_head=orient_head)
        for i, layer in enumerate(self.decoder.layers):
            layer.cross_attn = WPCrossAttentionM2(
                hidden_dim, nhead, level_idx=self.level_order[i % len(self.level_order)], proto_size=proto_size,
                dropout=dropout, n_orient=n_orient, direction_gating=direction_gating, orient_embed=orient_embed,
                local_in_channels=orient_in_channels, local_grid=local_grid, local_expand=local_expand,
                local_protos=local_protos, local_min_cells=local_min_cells, local_agg=local_agg)

    def forward(self, feats, targets=None):
        assert len(feats) == 4, 'Module 2 needs the stride-4 feature (WPFormerFPN.return_stride4: True)'
        for layer in self.decoder.layers:
            layer.cross_attn.local_feat = feats[3]
        try:
            out = super().forward(feats, targets)
        finally:
            for layer in self.decoder.layers:
                layer.cross_attn.local_feat = None
        return out


# ============================================================================= Control B
# Original D-FINE decoder (multi-scale deformable cross-attention, all 3 levels per layer) + Module 2's LOCAL
# prototypes only (D-FINE has no global prototypes): the query attends its 8 box-aligned local prototypes and the
# result is added to the deformable-attention message through a linear projection (default init, no zero-init).
# Tests whether Module 2 still helps a decoder that already samples locally around the reference box.
class DeformLocalCrossAttention(nn.Module):
    def __init__(self, deform, d_model=256, local_in_channels=64, local_grid=9, local_expand=2.0, local_protos=8,
                 local_min_cells=8.0, local_agg='learned'):
        super().__init__()
        self.deform = deform
        self.d_model = d_model
        _init_local(self, local_in_channels, d_model, local_grid, local_expand, local_protos, local_min_cells, local_agg)
        self.local_out = nn.Linear(d_model, d_model)

    local_windows = WPCrossAttentionM2.local_windows
    local_prototypes = WPCrossAttentionM2.local_prototypes

    def forward(self, query, reference_points, value, spatial_shapes):
        out = self.deform(query, reference_points, value, spatial_shapes)
        if self.use_local and self.local_feat is not None:
            lp = self.local_prototypes(self.local_feat, reference_points).to(query.dtype)    # [bs, Nq, Pl, C]
            att = F.softmax((query.unsqueeze(2) * lp).sum(-1).float() / math.sqrt(self.d_model), dim=-1)
            out = out + self.local_out((att.to(query.dtype).unsqueeze(-1) * lp).sum(2))
        return out


@register()
class DFINETransformerLocal(DFINETransformer):
    """Original D-FINE decoder + Module 2 local prototypes in every layer. Expects [d2, d3, x4_t, d1]."""
    __share__ = ['num_classes', 'eval_spatial_size']

    def __init__(self,
                 num_classes=80, hidden_dim=256, num_queries=300, feat_channels=[64, 64, 64], feat_strides=[8, 16, 32],
                 num_levels=3, num_points=4, nhead=8, num_layers=3, dim_feedforward=1024, dropout=0., activation="relu",
                 num_denoising=100, label_noise_ratio=0.5, box_noise_scale=1.0, learn_query_content=False,
                 eval_spatial_size=None, eval_idx=-1, eps=1e-2, aux_loss=True, cross_attn_method='default',
                 query_select_method='default', reg_max=32, reg_scale=4., layer_scale=1, mlp_act='relu',
                 local_in_channels=64, local_grid=9, local_expand=2.0, local_protos=8, local_min_cells=8.0,
                 local_agg='learned'):
        super().__init__(num_classes=num_classes, hidden_dim=hidden_dim, num_queries=num_queries,
                         feat_channels=feat_channels, feat_strides=feat_strides, num_levels=num_levels,
                         num_points=num_points, nhead=nhead, num_layers=num_layers, dim_feedforward=dim_feedforward,
                         dropout=dropout, activation=activation, num_denoising=num_denoising,
                         label_noise_ratio=label_noise_ratio, box_noise_scale=box_noise_scale,
                         learn_query_content=learn_query_content, eval_spatial_size=eval_spatial_size,
                         eval_idx=eval_idx, eps=eps, aux_loss=aux_loss, cross_attn_method=cross_attn_method,
                         query_select_method=query_select_method, reg_max=reg_max, reg_scale=reg_scale,
                         layer_scale=layer_scale, mlp_act=mlp_act)
        for layer in self.decoder.layers:
            layer.cross_attn = DeformLocalCrossAttention(
                layer.cross_attn, hidden_dim, local_in_channels=local_in_channels, local_grid=local_grid,
                local_expand=local_expand, local_protos=local_protos, local_min_cells=local_min_cells,
                local_agg=local_agg)

    def forward(self, feats, targets=None):
        assert len(feats) == 4, 'needs the stride-4 feature (WPFormerFPN.return_stride4: True)'
        for layer in self.decoder.layers:
            layer.cross_attn.local_feat = feats[3]
        try:
            out = super().forward(feats[:3], targets)
        finally:
            for layer in self.decoder.layers:
                layer.cross_attn.local_feat = None
        return out
