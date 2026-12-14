"""Paired image-level bootstrap of the COCO AP difference between two detectors on the same test images.

COCO bbox protocol (area 'all', maxDets 100, IoU .50:.05:.95, 101-point interpolation) re-implemented in numpy so
that images can be resampled: per (image, class) greedy matching is done ONCE, then every bootstrap replicate
re-weights images by their multiplicity in the resample (identical to concatenating repeated images, up to ties).
Both models use the SAME resampled image sets (paired). The point estimates are checked against the full test set.

This measures evaluation-set sampling uncertainty only, NOT training (seed) variance.

usage: python bootstrap_ap.py --ann test.json --a dets_A.json --b dets_B.json [--names A B] [--n 1000] [--classes OP MB]
"""
import argparse
import json
from collections import defaultdict

import numpy as np

IOU_THRS = np.linspace(0.5, 0.95, 10)
REC_THRS = np.linspace(0.0, 1.0, 101)
MAX_DET = 100


def iou_matrix(d, g):
    x1 = np.maximum(d[:, None, 0], g[None, :, 0]); y1 = np.maximum(d[:, None, 1], g[None, :, 1])
    x2 = np.minimum(d[:, None, 0] + d[:, None, 2], g[None, :, 0] + g[None, :, 2])
    y2 = np.minimum(d[:, None, 1] + d[:, None, 3], g[None, :, 1] + g[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    union = (d[:, 2] * d[:, 3])[:, None] + (g[:, 2] * g[:, 3])[None, :] - inter
    return inter / np.maximum(union, 1e-12)


def match_model(gt_by, img_ids, cat_ids, dets_path):
    """Per class: arrays over all dets of that class (sorted once by score): img index, tp flags [T, D];
    plus number of GTs per image. Matching = pycocotools evaluateImg (no crowd, no area filter)."""
    dt_by = defaultdict(list)
    for d in json.load(open(dets_path)):
        dt_by[(d['image_id'], d['category_id'])].append((d['score'], d['bbox']))
    img_index = {iid: i for i, iid in enumerate(img_ids)}
    out = {}
    for c in cat_ids:
        scores, imgs, tps = [], [], []
        ngt = np.zeros(len(img_ids))
        for iid in img_ids:
            g = gt_by.get((iid, c), [])
            ngt[img_index[iid]] = len(g)
            dl = dt_by.get((iid, c), [])
            if not dl:
                continue
            dl = sorted(dl, key=lambda x: -x[0])[:MAX_DET]          # pycocotools: stable sort by -score, cut
            s = np.array([x[0] for x in dl]); db = np.array([x[1] for x in dl], float)
            tp = np.zeros((len(IOU_THRS), len(dl)), bool)
            if g:
                gb = np.array(g, float)
                ious = iou_matrix(db, gb)
                cand = np.where(ious.max(1) >= IOU_THRS[0])[0]
                for t, thr in enumerate(IOU_THRS):
                    used = np.zeros(len(g), bool)
                    for di in cand:
                        best, best_iou = -1, min(thr, 1 - 1e-10)
                        for gi in range(len(g)):
                            if used[gi] or ious[di, gi] < best_iou:
                                continue
                            best_iou, best = ious[di, gi], gi
                        if best >= 0:
                            used[best] = True
                            tp[t, di] = True
            scores.append(s); imgs.append(np.full(len(dl), img_index[iid])); tps.append(tp)
        s = np.concatenate(scores); im = np.concatenate(imgs); tp = np.concatenate(tps, 1)
        order = np.argsort(-s, kind='mergesort')
        out[c] = dict(img=im[order], tp=tp[:, order], ngt=ngt)
    return out


def class_ap(m, w):
    """AP (mean over IoU thresholds) and AP50 for one class, images weighted by w (multiplicity)."""
    npig = float((m['ngt'] * w).sum())
    if npig == 0:
        return np.nan, np.nan
    wd = w[m['img']]
    keep = wd > 0
    tp = m['tp'][:, keep]; wd = wd[keep]
    tps = np.cumsum(tp * wd, 1); fps = np.cumsum(~tp * wd, 1)
    aps = []
    for t in range(tp.shape[0]):
        rc = tps[t] / npig
        pr = tps[t] / np.maximum(tps[t] + fps[t], np.spacing(1))
        pr = np.maximum.accumulate(pr[::-1])[::-1]
        idx = np.searchsorted(rc, REC_THRS, side='left')
        q = np.where(idx < len(pr), pr[np.minimum(idx, len(pr) - 1)], 0.0)
        aps.append(q.mean())
    return float(np.mean(aps)), float(aps[0])


def all_aps(M, w, cat_ids):
    r = {c: class_ap(M[c], w) for c in cat_ids}
    ap = np.nanmean([v[0] for v in r.values()]); ap50 = np.nanmean([v[1] for v in r.values()])
    return ap, ap50, {c: v[0] for c, v in r.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ann', required=True); p.add_argument('--a', required=True); p.add_argument('--b', required=True)
    p.add_argument('--names', nargs=2, default=['A', 'B'])
    p.add_argument('--n', type=int, default=1000); p.add_argument('--seed', type=int, default=0)
    p.add_argument('--classes', nargs='*', default=['OP', 'MB'])
    p.add_argument('--out', default=None)
    a = p.parse_args()

    ann = json.load(open(a.ann))
    img_ids = [im['id'] for im in ann['images']]
    cat_ids = sorted(c['id'] for c in ann['categories'])
    names = {c['id']: c['name'] for c in ann['categories']}
    gt_by = defaultdict(list)
    for g in ann['annotations']:
        gt_by[(g['image_id'], g['category_id'])].append(g['bbox'])
    MA = match_model(gt_by, img_ids, cat_ids, a.a)
    MB = match_model(gt_by, img_ids, cat_ids, a.b)

    ones = np.ones(len(img_ids))
    pa, pb = all_aps(MA, ones, cat_ids), all_aps(MB, ones, cat_ids)
    print(f'point estimates (full test set): {a.names[0]} AP {pa[0]*100:.2f} AP50 {pa[1]*100:.2f} | '
          f'{a.names[1]} AP {pb[0]*100:.2f} AP50 {pb[1]*100:.2f}')
    focus = [c for c in cat_ids if names[c] in a.classes]

    rng = np.random.default_rng(a.seed)
    keys = ['AP', 'AP50'] + [f'AP_{names[c]}' for c in focus]
    diffs = {k: [] for k in keys}
    for _ in range(a.n):
        w = np.bincount(rng.integers(0, len(img_ids), len(img_ids)), minlength=len(img_ids)).astype(float)
        ra, rb = all_aps(MA, w, cat_ids), all_aps(MB, w, cat_ids)
        diffs['AP'].append(rb[0] - ra[0]); diffs['AP50'].append(rb[1] - ra[1])
        for c in focus:
            diffs[f'AP_{names[c]}'].append(rb[2][c] - ra[2][c])

    pt = {'AP': pb[0] - pa[0], 'AP50': pb[1] - pa[1]}
    pt.update({f'AP_{names[c]}': pb[2][c] - pa[2][c] for c in focus})
    res = {}
    print(f'paired bootstrap, {a.n} image-level resamples of {len(img_ids)} test images ({a.names[1]} - {a.names[0]}):')
    for k in keys:
        d = np.array(diffs[k]) * 100
        lo, hi = np.percentile(d, [2.5, 97.5])
        res[k] = dict(point=pt[k] * 100, ci95=[float(lo), float(hi)], p_le_0=float((d <= 0).mean()))
        print(f'  {k:8s} {pt[k]*100:+6.2f}   95% CI [{lo:+.2f}, {hi:+.2f}]   share of resamples <= 0: {(d <= 0).mean():.3f}')
    if a.out:
        json.dump(dict(names=a.names, n=a.n, point_a=[pa[0], pa[1]], point_b=[pb[0], pb[1]], diff=res),
                  open(a.out, 'w'), indent=1)
        print('saved', a.out)


if __name__ == '__main__':
    main()
