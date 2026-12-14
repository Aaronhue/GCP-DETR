"""Case-level comparison of two detectors (A = reference, e.g. baseline; B = new model) around one focus class.

Per GT (same rule as confusion.py): outcome = class of the top-scoring detection with IoU >= 0.5 and score >= thr,
or 'miss'. Background FP of the focus class = focus-class detection (score >= thr) with IoU < 0.5 to every GT;
it counts as "the same FP" in the other model if that model has a focus-class detection with IoU >= 0.5 to it.

Case types (counts in both directions, so the NET change is visible, not only the good examples):
  focus_fixed   : focus GT, A wrong (miss / other class) -> B right      focus_broken  : A right -> B wrong
  conf_fixed    : other-class GT predicted as focus by A -> B not focus   conf_new      : the reverse
  bgfp_fixed    : A background focus FP absent in B                      bgfp_new      : B background focus FP absent in A
Writes summary.json and one gallery per case type (each row: crop with A's boxes | same crop with B's boxes;
GT green, focus-class detections red, other detections yellow).

usage (from anywhere):
  python case_compare.py --ann test.json --img IMG_DIR --a dets_A.json --b dets_B.json --names baseline M2 \
      --focus OP [--partner MB] [--thr 0.5] [--n 12] --out OUT_DIR
"""
import argparse
import json
import os
from collections import defaultdict

import cv2
import numpy as np


def iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw, ih = max(0, min(ax2, bx2) - max(a[0], b[0])), max(0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    return inter / max(a[2] * a[3] + b[2] * b[3] - inter, 1e-9)


def load_dets(path, thr):
    out = defaultdict(list)
    for d in json.load(open(path)):
        if d['score'] >= thr:
            out[d['image_id']].append(d)
    return out


def gt_outcome(g, dets):
    hits = [d for d in dets if iou(d['bbox'], g['bbox']) >= 0.5]
    if not hits:
        return 'miss', None
    top = max(hits, key=lambda d: d['score'])
    return top['category_id'], top


def bg_fps(dets, gts, focus):
    return [d for d in dets if d['category_id'] == focus and all(iou(d['bbox'], g['bbox']) < 0.5 for g in gts)]


def crop_panel(img, box, gts, dets, focus, names, ctx=4.0, min_px=80, size=240, title=''):
    H, W = img.shape[:2]
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    s = max(max(w, h) * ctx, min_px)
    x0, y0 = int(max(0, min(cx - s / 2, W - s))), int(max(0, min(cy - s / 2, H - s)))
    x1, y1 = int(min(W, x0 + s)), int(min(H, y0 + s))
    crop = img[y0:y1, x0:x1]
    k = size / max(crop.shape[:2])
    crop = cv2.resize(crop, (int(round(crop.shape[1] * k)), int(round(crop.shape[0] * k))), interpolation=cv2.INTER_NEAREST)
    canvas = np.zeros((size + 22, size, 3), np.uint8)
    canvas[22:22 + crop.shape[0], :crop.shape[1]] = crop

    def draw(b, color, label, thick, below=False):
        bx, by, bw, bh = b
        p1 = (int((bx - x0) * k), int((by - y0) * k) + 22)
        p2 = (int((bx + bw - x0) * k), int((by + bh - y0) * k) + 22)
        cv2.rectangle(canvas, p1, p2, color, thick)
        if label:
            ty = min(p2[1] + 13, canvas.shape[0] - 3) if below else max(p1[1] - 3, 34)
            cv2.putText(canvas, label, (p1[0] + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)

    for g in gts:   # GT label under the box, detection labels above it
        draw(g['bbox'], (0, 220, 0), names[g['category_id']], 2, below=True)
    for d in sorted(dets, key=lambda d: d['score']):
        col = (40, 40, 255) if d['category_id'] == focus else (0, 220, 255)
        draw(d['bbox'], col, f"{names[d['category_id']]} {d['score']:.2f}", 1)
    cv2.putText(canvas, title, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ann', required=True)
    ap.add_argument('--img', required=True)
    ap.add_argument('--a', required=True)
    ap.add_argument('--b', required=True)
    ap.add_argument('--names', nargs=2, default=['A', 'B'])
    ap.add_argument('--focus', default='OP')
    ap.add_argument('--partner', default='MB', help='class whose confusion with the focus class is reported separately')
    ap.add_argument('--thr', type=float, default=0.5)
    ap.add_argument('--n', type=int, default=12)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    ann = json.load(open(args.ann))
    names = {c['id']: c['name'] for c in ann['categories']}
    nid = {v: k for k, v in names.items()}
    focus, partner = nid[args.focus], nid.get(args.partner)
    imgs = {i['id']: i for i in ann['images']}
    gts = defaultdict(list)
    for g in ann['annotations']:
        gts[g['image_id']].append(g)
    A, B = load_dets(args.a, args.thr), load_dets(args.b, args.thr)

    cases = defaultdict(list)   # type -> list of (priority, image_id, box)
    for iid in imgs:
        g, da, db = gts.get(iid, []), A.get(iid, []), B.get(iid, [])
        for gg in g:
            oa, ta = gt_outcome(gg, da)
            ob, tb = gt_outcome(gg, db)
            if gg['category_id'] == focus:
                if oa != focus and ob == focus:
                    cases['focus_fixed'].append((tb['score'], iid, gg['bbox'], str(names.get(oa, oa))))
                elif oa == focus and ob != focus:
                    cases['focus_broken'].append((ta['score'], iid, gg['bbox'], str(names.get(ob, ob))))
            else:
                tag = names[gg['category_id']]
                if oa == focus and ob != focus:
                    cases['conf_fixed'].append((ta['score'], iid, gg['bbox'], tag))
                elif oa != focus and ob == focus:
                    cases['conf_new'].append((tb['score'], iid, gg['bbox'], tag))
        fa, fb = bg_fps(da, g, focus), bg_fps(db, g, focus)
        for d in fa:
            if not any(x['category_id'] == focus and iou(x['bbox'], d['bbox']) >= 0.5 for x in db):
                cases['bgfp_fixed'].append((d['score'], iid, d['bbox'], 'bg'))
        for d in fb:
            if not any(x['category_id'] == focus and iou(x['bbox'], d['bbox']) >= 0.5 for x in da):
                cases['bgfp_new'].append((d['score'], iid, d['bbox'], 'bg'))

    os.makedirs(args.out, exist_ok=True)
    summary = {'thr': args.thr, 'focus': args.focus, 'A': args.names[0], 'B': args.names[1], 'a': args.a, 'b': args.b}
    pairs = [('focus_fixed', 'focus_broken'), ('conf_fixed', 'conf_new'), ('bgfp_fixed', 'bgfp_new')]
    print(f'score >= {args.thr}, focus {args.focus}; A = {args.names[0]}, B = {args.names[1]}')
    for good, bad in pairs:
        ng, nb = len(cases[good]), len(cases[bad])
        summary[good], summary[bad] = ng, nb
        line = f'  {good:12s} {ng:4d}   {bad:12s} {nb:4d}   net {ng - nb:+d}'
        if good == 'conf_fixed' and partner is not None:
            pg = sum(c[3] == args.partner for c in cases[good])
            pb = sum(c[3] == args.partner for c in cases[bad])
            summary[f'{good}_{args.partner}'], summary[f'{bad}_{args.partner}'] = pg, pb
            line += f'   (of which {args.partner}: {pg} vs {pb})'
        print(line)
    json.dump(summary, open(os.path.join(args.out, 'summary.json'), 'w'), indent=1)

    for t, lst in cases.items():
        lst = sorted(lst, key=lambda c: -c[0])[:args.n]
        rows = []
        for score, iid, box, note in lst:
            im = cv2.imread(os.path.join(args.img, imgs[iid]['file_name']))
            if im is None:
                continue
            g = gts.get(iid, [])
            pa = crop_panel(im, box, g, A.get(iid, []), focus, names, title=f"{args.names[0]}  {imgs[iid]['file_name']}")
            pb = crop_panel(im, box, g, B.get(iid, []), focus, names, title=f'{args.names[1]}  [{note}]')
            rows.append(np.concatenate([pa, np.full((pa.shape[0], 6, 3), 255, np.uint8), pb], 1))
        if not rows:
            continue
        cols = 2 if len(rows) > 4 else 1
        while len(rows) % cols:
            rows.append(np.zeros_like(rows[0]))
        grid = [np.concatenate(rows[i::cols], 0) for i in range(cols)]
        sep = np.full((grid[0].shape[0], 14, 3), 255, np.uint8)
        out = grid[0] if cols == 1 else np.concatenate([grid[0], sep, grid[1]], 1)
        cv2.imwrite(os.path.join(args.out, f'{t}.png'), out)
    print('saved to', args.out)


if __name__ == '__main__':
    main()
