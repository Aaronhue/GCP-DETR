"""Where do open-circuit (OP) errors happen? (run from the repository root)

For a detection json produced by eval_test.py, at a score threshold:
  * FP OP boxes that hit no GT defect: does the box sit on a NORMAL gap (non-copper, flanked by copper)?
  * FN OP GTs: what was the best OP score near them (low-confidence vs. completely missed)?
Writes summary numbers and a crop gallery (FP top row, FN bottom row) for qualitative inspection.

Usage: python wpdet_tools/analyze_open_errors.py --ann data/dspcbsd/test.json \
         --img "datasets/DsPCBSD+/Data_YOLO/images/val" --dets outputs/dspcbsd_baseline/test_eval_dets.json \
         --focus-id 3 --binarize otsu2 --out outputs/dspcbsd_baseline/open_errors
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.getcwd())
from engine.deim.orient import copper_mask  # noqa: E402


def iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw, ih = max(0, min(ax2, bx2) - max(a[0], b[0])), max(0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    return inter / max(a[2] * a[3] + b[2] * b[3] - inter, 1e-9)


def gap_stats(mask, box, close_k=7):
    """Fraction of the box that is non-copper, and fraction that is a 'narrow gap' (closing(copper) - copper)."""
    x, y, w, h = [int(round(v)) for v in box]
    x2, y2 = min(x + max(w, 1), mask.shape[1]), min(y + max(h, 1), mask.shape[0])
    x, y = max(x, 0), max(y, 0)
    if x2 <= x or y2 <= y:
        return 0.0, 0.0, 0.0
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((close_k, close_k), np.uint8))
    narrow = (closed > 0) & (mask == 0)
    sub_m, sub_n = mask[y:y2, x:x2], narrow[y:y2, x:x2]
    return float((sub_m == 0).mean()), float(sub_n.mean()), float(sub_m.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ann', required=True); ap.add_argument('--img', required=True); ap.add_argument('--dets', required=True)
    ap.add_argument('--focus-id', type=int, required=True); ap.add_argument('--binarize', default='otsu2')
    ap.add_argument('--thr', type=float, default=0.5); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    coco = json.load(open(a.ann)); dets = json.load(open(a.dets))
    imgs = {i['id']: i for i in coco['images']}
    gts, dts = {}, {}
    for g in coco['annotations']:
        gts.setdefault(g['image_id'], []).append(g)
    for d in dets:
        dts.setdefault(d['image_id'], []).append(d)

    fp_rows, fn_rows = [], []
    fp_crops, fn_crops = [], []
    for iid, im in imgs.items():
        g = gts.get(iid, []); d = dts.get(iid, [])
        g_op = [x for x in g if x['category_id'] == a.focus_id]
        d_op = sorted([x for x in d if x['category_id'] == a.focus_id and x['score'] >= a.thr], key=lambda x: -x['score'])
        if not g_op and not d_op:
            continue
        bgr = cv2.imread(os.path.join(a.img, im['file_name']))
        mask = copper_mask(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), a.binarize)
        used = set()
        for dd in d_op:
            best = max(((iou(dd['bbox'], gg['bbox']), k) for k, gg in enumerate(g_op) if k not in used), default=(0, -1))
            if best[0] >= 0.5:
                used.add(best[1]); continue
            other = max((iou(dd['bbox'], gg['bbox']) for gg in g if gg['category_id'] != a.focus_id), default=0)
            nonc, narrow, cu = gap_stats(mask, dd['bbox'])
            fp_rows.append({'image': im['file_name'], 'score': dd['score'], 'on_other_defect': other >= 0.5,
                            'iou_other': other, 'noncopper_frac': nonc, 'narrow_gap_frac': narrow, 'copper_frac': cu})
            if other < 0.5 and len(fp_crops) < 12:
                fp_crops.append((bgr, dd['bbox'], f"FP {dd['score']:.2f}"))
        for k, gg in enumerate(g_op):
            if k in used:
                continue
            near = [x['score'] for x in d if x['category_id'] == a.focus_id and iou(x['bbox'], gg['bbox']) >= 0.5]
            nonc, narrow, cu = gap_stats(mask, gg['bbox'])
            fn_rows.append({'image': im['file_name'], 'best_op_score_iou50': max(near) if near else 0.0,
                            'noncopper_frac': nonc, 'narrow_gap_frac': narrow, 'box_wh': gg['bbox'][2:]})
            if len(fn_crops) < 12:
                fn_crops.append((bgr, gg['bbox'], f"FN best {max(near) if near else 0:.2f}"))

    def summarize(rows, key):
        v = np.array([r[key] for r in rows]) if rows else np.zeros(0)
        return {'n': len(rows), f'{key}_mean': float(v.mean()) if len(v) else None}

    bg_fp = [r for r in fp_rows if not r['on_other_defect']]
    s = {'thr': a.thr,
         'fp_total': len(fp_rows), 'fp_on_other_defect': len(fp_rows) - len(bg_fp), 'fp_background': len(bg_fp),
         'fp_background_on_narrow_gap(>=10% of box)': sum(r['narrow_gap_frac'] >= 0.10 for r in bg_fp),
         'fp_background_mostly_copper(>=80%)': sum(r['copper_frac'] >= 0.8 for r in bg_fp),
         'fp_background_mean_noncopper': summarize(bg_fp, 'noncopper_frac'),
         'fn_total': len(fn_rows),
         'fn_low_score(0<best<thr)': sum(0 < r['best_op_score_iou50'] < a.thr for r in fn_rows),
         'fn_no_prediction': sum(r['best_op_score_iou50'] == 0 for r in fn_rows),
         'fn_median_box_wh': np.median([r['box_wh'] for r in fn_rows], axis=0).tolist() if fn_rows else None}
    json.dump({'summary': s, 'fp': fp_rows, 'fn': fn_rows}, open(os.path.join(a.out, 'open_errors.json'), 'w'), indent=1)
    print(json.dumps(s, indent=1))

    def gallery(crops, path):
        tiles = []
        for bgr, (x, y, w, h), txt in crops:
            H, W = bgr.shape[:2]
            pad = int(max(w, h) * 1.5) + 8
            x1, y1, x2, y2 = max(int(x) - pad, 0), max(int(y) - pad, 0), min(int(x + w) + pad, W), min(int(y + h) + pad, H)
            c = bgr[y1:y2, x1:x2].copy()
            cv2.rectangle(c, (int(x) - x1, int(y) - y1), (int(x + w) - x1, int(y + h) - y1), (0, 0, 255), 1)
            c = cv2.resize(c, (160, 160), interpolation=cv2.INTER_NEAREST)
            cv2.putText(c, txt, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
            tiles.append(c)
        while len(tiles) % 6:
            tiles.append(np.zeros((160, 160, 3), np.uint8))
        if tiles:
            cv2.imwrite(path, np.concatenate([np.concatenate(tiles[i:i + 6], 1) for i in range(0, len(tiles), 6)], 0))

    gallery(fp_crops, os.path.join(a.out, 'fp_background.png'))
    gallery(fn_crops, os.path.join(a.out, 'fn.png'))


if __name__ == '__main__':
    main()
