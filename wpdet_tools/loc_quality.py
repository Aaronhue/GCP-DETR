"""Localization-quality diagnostic: for each GT, the best IoU among same-class predictions with score >= thr.
Splits each class's GTs into  missed (<0.5) / loose (0.5-0.75) / tight (>=0.75)  and reports the GT size
in network-input pixels and in tokens at the decoder levels (WCA works on the Haar LL map = 2x the stride).

usage: python loc_quality.py ann.json dets.json [thr=0.3] [input_size=512] [classes=OP,MB]
"""
import json
import sys
from collections import defaultdict

import numpy as np


def iou_xywh(a, b):
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ix = max(0.0, min(ax1 + aw, bx1 + bw) - max(ax1, bx1))
    iy = max(0.0, min(ay1 + ah, by1 + bh) - max(ay1, by1))
    inter = ix * iy
    u = aw * ah + bw * bh - inter
    return inter / u if u > 0 else 0.0


def main():
    ann_p, det_p = sys.argv[1], sys.argv[2]
    thr = float(sys.argv[3]) if len(sys.argv) > 3 else 0.3
    size = int(sys.argv[4]) if len(sys.argv) > 4 else 512
    want = sys.argv[5].split(',') if len(sys.argv) > 5 else None
    ann = json.load(open(ann_p))
    dets = json.load(open(det_p))
    names = {c['id']: c['name'] for c in ann['categories']}
    imgs = {im['id']: im for im in ann['images']}
    pred = defaultdict(list)
    for d in dets:
        if d['score'] >= thr:
            pred[(d['image_id'], d['category_id'])].append(d['bbox'])
    stats = defaultdict(list)
    sizes = defaultdict(list)
    for a in ann['annotations']:
        best = max((iou_xywh(a['bbox'], p) for p in pred[(a['image_id'], a['category_id'])]), default=0.0)
        stats[a['category_id']].append(best)
        im = imgs[a['image_id']]
        s = size / max(im['width'], im['height'])
        sizes[a['category_id']].append(np.sqrt(a['bbox'][2] * a['bbox'][3]) * s)
    print(f'score >= {thr}; GT size = sqrt(w*h) in {size}-px input; tokens = size / stride')
    print(f"{'cls':5s} {'n':>5s} {'miss<.5':>8s} {'.5-.75':>7s} {'>=.75':>6s} {'meanIoU(TP)':>11s} "
          f"{'px':>5s} {'tok@8':>6s} {'tok@16':>6s} {'tok@32':>6s}")
    for cid in sorted(stats):
        if want and names[cid] not in want:
            continue
        v = np.array(stats[cid])
        tp = v[v >= 0.5]
        px = float(np.median(sizes[cid]))
        print(f"{names[cid]:5s} {len(v):5d} {np.mean(v < 0.5):8.3f} {np.mean((v >= 0.5) & (v < 0.75)):7.3f} "
              f"{np.mean(v >= 0.75):6.3f} {tp.mean() if len(tp) else 0:11.3f} {px:5.1f} {px/8:6.1f} {px/16:6.1f} {px/32:6.1f}")


if __name__ == '__main__':
    main()
