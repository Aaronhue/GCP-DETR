"""How much of each query's PCA attention goes to the local (gap-context) prototypes vs the 16 global ones.
Run from the repository root:  python wpdet_tools/m2_attn_mass.py -c CFG -r CKPT --ann ANN --img IMG_DIR [--n 64] [--device cpu]
Reports, per decoder layer, the mean softmax mass on local prototypes over all queries and over queries whose
final score >= 0.3 (the queries that become detections)."""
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
    lp = self.local_prototypes(self.local_feat, reference_points).to(query.dtype)
    sim_l = (query.unsqueeze(2) * lp).sum(-1) / math.sqrt(self.d_model)
    att = F.softmax(torch.cat([sim_g, sim_l], -1).float(), -1)
    REC.append(att[..., protos.shape[1]:].sum(-1).detach().cpu())        # [bs, Nq]
    return ORIG(self, query, reference_points, value, spatial_shapes)


ORIG = wp.WPCrossAttentionM2.forward
wp.WPCrossAttentionM2.forward = patched_forward


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-c', required=True); ap.add_argument('-r', required=True)
    ap.add_argument('--ann', required=True); ap.add_argument('--img', required=True)
    ap.add_argument('--n', type=int, default=64); ap.add_argument('--device', default='cpu')
    a = ap.parse_args()
    cfg = YAMLConfig(a.c)
    model = cfg.model
    st = torch.load(a.r, map_location='cpu', weights_only=False)
    model.load_state_dict(st['ema']['module'] if 'ema' in st else st['model'], strict=False)
    model.eval().to(a.device)
    size = cfg.yaml_cfg['eval_spatial_size']
    imgs = json.load(open(a.ann))['images'][:a.n]
    n_layers = len(model.decoder.decoder.layers)
    all_q = [[] for _ in range(n_layers)]
    det_q = [[] for _ in range(n_layers)]
    with torch.no_grad():
        for im in imgs:
            x = Image.open(os.path.join(a.img, im['file_name'])).convert('RGB').resize(tuple(size[::-1]))
            x = torch.from_numpy(np.asarray(x)).permute(2, 0, 1).float()[None] / 255.
            REC.clear()
            out = model(x.to(a.device))
            score = out['pred_logits'].sigmoid().max(-1).values[0].cpu()     # [Nq]
            keep = score >= 0.3
            for i, m in enumerate(REC[:n_layers]):
                all_q[i].append(m[0])
                det_q[i].append(m[0][keep])
    for i in range(n_layers):
        aq, dq = torch.cat(all_q[i]), torch.cat(det_q[i])
        lvl = model.decoder.decoder.layers[i].cross_attn.level_idx
        print(f'layer {i} (level {lvl}, stride {8 * 2 ** lvl}): local mass  all queries {aq.mean():.3f}  '
              f'| detections (score>=0.3, n={len(dq)}) {dq.mean() if len(dq) else float("nan"):.3f}')


if __name__ == '__main__':
    main()
