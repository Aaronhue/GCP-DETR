"""Do Module 2's local prototypes already specialise into 'inside the box' vs 'context around the box'?
Run from the repository root on CPU:  python wpdet_tools/m2_proto_layout.py -c CFG -r CKPT --ann ANN --img IMG_DIR [--n 120]

(a) static: the learned position x prototype bias alone (softmax over the 9x9 grid) -> mass on the central 5x5
    (= the reference box itself when the window is exactly 2x the box);
(b) on test images, for the queries that become detections (score >= 0.3): per prototype, the share of its soft
    assignment that falls inside the query's reference box, vs the share of grid samples inside the box (what a
    uniform assignment would give); and how much of the query's local attention comes from outside the box.
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.getcwd())
from engine.core import YAMLConfig  # noqa: E402
import engine.deim.wpformer as wp  # noqa: E402

REC = []


def patched_forward(self, query, reference_points, value, spatial_shapes):
    feat, key, h, w = self.level_map(value, spatial_shapes)
    if self.use_orient_embed and self.orient_prior is not None:
        p = F.adaptive_avg_pool2d(self.orient_prior.to(feat.dtype), (h, w))
        feat = feat + self.orient_proj(p)
        key = feat.flatten(2).transpose(1, 2)
    t = self.conv3x3(feat).flatten(2).transpose(1, 2)
    protos = F.softmax(self.Mheads(t), dim=1).transpose(1, 2) @ key
    sim_g = (query @ protos.transpose(1, 2)) / math.sqrt(self.d_model)
    ref = reference_points[:, :, 0, :] if reference_points.dim() == 4 else reference_points
    fmap = self.local_feat
    h1, w1 = fmap.shape[-2:]
    pts = self.local_windows(ref.float(), h1, w1)                                   # [bs, Nq, G2, 2]
    fm = torch.cat([fmap, self.local_conv(fmap)], 1).float()
    s = F.grid_sample(fm, pts * 2 - 1, mode='bilinear', padding_mode='zeros', align_corners=False).permute(0, 2, 3, 1)
    v, a = s.split(self.local_in_channels, dim=-1)
    wts = F.softmax(self.local_heads(a).float() + self.local_head_bias, dim=2)      # [bs, Nq, G2, Pl]
    lp = self.local_proj(wts.transpose(2, 3) @ (v + self.local_pos)).to(query.dtype)
    sim_l = (query.unsqueeze(2) * lp).sum(-1) / math.sqrt(self.d_model)
    att = F.softmax(torch.cat([sim_g, sim_l], -1).float(), -1)[..., protos.shape[1]:]  # [bs, Nq, Pl]
    inside = ((pts - ref[..., None, :2].float()).abs() <= ref[..., None, 2:].float() / 2).all(-1)   # [bs, Nq, G2]
    inner = (wts * inside[..., None]).sum(2)                                         # [bs, Nq, Pl]
    REC.append((inner.cpu(), inside.float().mean(-1).cpu(), att.cpu()))
    return ORIG(self, query, reference_points, value, spatial_shapes)


ORIG = wp.WPCrossAttentionM2.forward
wp.WPCrossAttentionM2.forward = patched_forward


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-c', required=True); ap.add_argument('-r', required=True)
    ap.add_argument('--ann', required=True); ap.add_argument('--img', required=True)
    ap.add_argument('--n', type=int, default=120); ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cfg = YAMLConfig(a.c)
    model = cfg.model
    st = torch.load(a.r, map_location='cpu', weights_only=False)
    model.load_state_dict(st['ema']['module'] if 'ema' in st else st['model'], strict=False)
    model.eval()
    layers = model.decoder.decoder.layers
    G = int(round(math.sqrt(layers[0].cross_attn.local_offsets.shape[0])))
    rep = {'static': [], 'dynamic': []}

    # ---- (a) static bias
    centre = torch.zeros(G, G, dtype=torch.bool)
    lo, hi = G // 4, G - G // 4                    # 9x9 grid over a 2x window -> rows/cols 2..6 are the box
    centre[lo:hi, lo:hi] = True
    centre = centre.flatten()
    print(f'(a) learned position bias only: mass on the central {hi - lo}x{hi - lo} block '
          f'(uniform = {centre.float().mean():.2f})')
    for i, l in enumerate(layers):
        pw = F.softmax(l.cross_attn.local_head_bias.detach().float(), dim=0)        # [G2, Pl]
        m = (pw * centre[:, None]).sum(0)
        rep['static'].append(m.tolist())
        print(f'  layer {i}: ' + ' '.join(f'{x:.2f}' for x in m.tolist()))

    # ---- (b) dynamic
    size = cfg.yaml_cfg['eval_spatial_size']
    ann = json.load(open(a.ann))
    imgs = ann['images'][:a.n]
    names = {c['id']: c['name'] for c in ann['categories']}
    acc = [dict(inner=[], frac=[], att=[], cls=[]) for _ in layers]
    with torch.no_grad():
        for im in imgs:
            x = Image.open(os.path.join(a.img, im['file_name'])).convert('RGB').resize(tuple(size[::-1]))
            x = torch.from_numpy(np.asarray(x)).permute(2, 0, 1).float()[None] / 255.
            REC.clear()
            out = model(x)
            sc, cl = out['pred_logits'].sigmoid().max(-1)
            keep = sc[0] >= 0.3
            for i, (inner, frac, att) in enumerate(REC[:len(layers)]):
                acc[i]['inner'].append(inner[0][keep]); acc[i]['frac'].append(frac[0][keep])
                acc[i]['att'].append(att[0][keep]); acc[i]['cls'].append(cl[0][keep])
    print(f'\n(b) {a.n} test images, detection queries (score >= 0.3)')
    for i in range(len(layers)):
        inner = torch.cat(acc[i]['inner']); frac = torch.cat(acc[i]['frac'])
        att = torch.cat(acc[i]['att']); cls = torch.cat(acc[i]['cls'])
        share = att / att.sum(-1, keepdim=True).clamp_min(1e-9)                      # within local prototypes
        out_share = (share * (1 - inner)).sum(-1)                                     # local info from outside box
        r = dict(n=len(frac), frac_inside=float(frac.mean()), proto_inner=inner.mean(0).tolist(),
                 proto_share=share.mean(0).tolist(), outside_share=float(out_share.mean()),
                 outside_uniform=float((1 - frac).mean()))
        for cname in ('OP', 'MB'):
            cid = [k for k, v in names.items() if v == cname]
            if cid:
                msk = cls == cid[0]
                if msk.any():
                    r[f'outside_share_{cname}'] = float(out_share[msk].mean())
                    r[f'n_{cname}'] = int(msk.sum())
        rep['dynamic'].append(r)
        print(f'  layer {i} (n={r["n"]}): grid samples inside the box {r["frac_inside"]:.2f}')
        print('    per prototype, assignment mass inside the box: ' + ' '.join(f'{x:.2f}' for x in r['proto_inner']))
        print('    per prototype, share of the query attention:   ' + ' '.join(f'{x:.2f}' for x in r['proto_share']))
        print(f'    local attention coming from OUTSIDE the box: {r["outside_share"]:.2f} '
              f'(uniform assignment would give {r["outside_uniform"]:.2f})'
              + ''.join(f' | {c} dets {r[f"outside_share_{c}"]:.2f} (n={r[f"n_{c}"]})' for c in ('OP', 'MB') if f'n_{c}' in r))
    if a.out:
        json.dump(rep, open(a.out, 'w'), indent=1)
        print('saved', a.out)


if __name__ == '__main__':
    main()
