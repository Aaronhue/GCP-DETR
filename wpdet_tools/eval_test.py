"""Evaluate a WPFormer-Det checkpoint on a held-out split: COCO metrics, per-class AP, and an error
breakdown for one focus class (default: the open-circuit class).

Usage (run from the repository root):
  python wpdet_tools/eval_test.py -c configs/wpdet/wpdet_dspcbsd.yml -r outputs/dspcbsd_baseline/best_stg2.pth \
      --ann data/dspcbsd/test.json --img "datasets/DsPCBSD+/Data_YOLO/images/val" \
      --focus OP --out outputs/dspcbsd_baseline/test_eval.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())

from engine.core import YAMLConfig  # noqa: E402
from faster_coco_eval import COCO, COCOeval_faster  # noqa: E402


def box_iou(a, b):
    """a: [N,4] xywh, b: [M,4] xywh -> [N,M]"""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx2, by2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return inter / np.maximum(union, 1e-9)


def focus_breakdown(gt, dets, focus_id, score_thr, iou_thr=0.5):
    """Greedy per-image analysis for one class at a fixed operating point."""
    by_img_gt, by_img_dt = {}, {}
    for a in gt.dataset['annotations']:
        by_img_gt.setdefault(a['image_id'], []).append(a)
    for d in dets:
        if d['score'] >= score_thr:
            by_img_dt.setdefault(d['image_id'], []).append(d)
    s = dict(gt_total=0, tp=0, fn_missed=0, fn_wrong_class=0, fp_total=0, fp_on_other_class_gt=0, fp_background=0)
    for img_id in gt.getImgIds():
        g = by_img_gt.get(img_id, [])
        d = sorted(by_img_dt.get(img_id, []), key=lambda x: -x['score'])
        g_focus = [x for x in g if x['category_id'] == focus_id]
        d_focus = [x for x in d if x['category_id'] == focus_id]
        s['gt_total'] += len(g_focus)
        iou_ff = box_iou([x['bbox'] for x in d_focus], [x['bbox'] for x in g_focus])
        used = set()
        for i in range(len(d_focus)):
            cands = [k for k in np.argsort(-iou_ff[i]) if iou_ff[i, k] >= iou_thr and k not in used] if len(g_focus) else []
            if cands:
                used.add(cands[0]); s['tp'] += 1
            else:
                s['fp_total'] += 1
                g_other = [x for x in g if x['category_id'] != focus_id]
                io = box_iou([d_focus[i]['bbox']], [x['bbox'] for x in g_other])
                if io.size and io.max() >= iou_thr:
                    s['fp_on_other_class_gt'] += 1
                else:
                    s['fp_background'] += 1
        # missed focus GTs: did another class claim them?
        d_other = [x for x in d if x['category_id'] != focus_id]
        for k, gf in enumerate(g_focus):
            if k in used:
                continue
            io = box_iou([gf['bbox']], [x['bbox'] for x in d_other])
            if io.size and io.max() >= iou_thr:
                s['fn_wrong_class'] += 1
            else:
                s['fn_missed'] += 1
    s['precision'] = s['tp'] / max(s['tp'] + s['fp_total'], 1)
    s['recall'] = s['tp'] / max(s['gt_total'], 1)
    return s


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-c', '--config', required=True)
    ap.add_argument('-r', '--resume', required=True)
    ap.add_argument('--ann', required=True)
    ap.add_argument('--img', required=True)
    ap.add_argument('--focus', default='OP')
    ap.add_argument('--score-thr', type=float, nargs='+', default=[0.3, 0.5])
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    cfg = YAMLConfig(args.config, PVTv2={'pretrained_path': None},
                     val_dataloader={'dataset': {'ann_file': args.ann, 'img_folder': args.img}})
    model, post, dl = cfg.model, cfg.postprocessor, cfg.val_dataloader
    state = torch.load(args.resume, map_location='cpu', weights_only=False)
    sd = state['ema']['module'] if 'ema' in state else state['model']
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f'loaded {args.resume} ({"ema" if "ema" in state else "model"}), missing={len(missing)} unexpected={len(unexpected)}')
    device = torch.device('cuda')
    model = model.to(device).eval()   # same mode as DEIM's own evaluate() (no deploy conversion)
    post = post.to(device).eval()

    dets = []
    for samples, targets in dl:
        samples = samples.to(device)
        sizes = torch.stack([t['orig_size'] for t in targets]).to(device)
        with torch.autocast('cuda', dtype=torch.float16):
            outputs = model(samples)
        results = post(outputs, sizes)
        for t, r in zip(targets, results):
            iid = int(t['image_id'])
            for b, s, l in zip(r['boxes'].float().cpu().numpy(), r['scores'].float().cpu().numpy(), r['labels'].cpu().numpy()):
                x1, y1, x2, y2 = b.tolist()
                dets.append({'image_id': iid, 'category_id': int(l), 'bbox': [x1, y1, x2 - x1, y2 - y1], 'score': float(s)})

    gt = COCO(args.ann)
    dt = gt.loadRes(dets) if dets else COCO()
    ev = COCOeval_faster(gt, dt, 'bbox')
    ev.evaluate(); ev.accumulate(); ev.summarize()
    names = {c['id']: c['name'] for c in gt.dataset['categories']}
    prec = ev.eval['precision']  # [T, R, K, A, M]
    rec = ev.eval['recall']      # [T, K, A, M]
    per_class = {}
    for ki, cid in enumerate(ev.params.catIds):
        p = prec[:, :, ki, 0, -1]
        ap_all = float(np.mean(p[p > -1])) if (p > -1).any() else float('nan')
        p50, p75 = prec[0, :, ki, 0, -1], prec[5, :, ki, 0, -1]
        r = rec[:, ki, 0, -1]
        per_class[names[cid]] = {
            'AP': ap_all, 'AP50': float(np.mean(p50[p50 > -1])) if (p50 > -1).any() else float('nan'),
            'AP75': float(np.mean(p75[p75 > -1])) if (p75 > -1).any() else float('nan'),
            'AR100': float(np.mean(r[r > -1])) if (r > -1).any() else float('nan'),
            'n_gt': len(gt.getAnnIds(catIds=[cid])),
        }
    stat_names = ['AP', 'AP50', 'AP75', 'AP_S', 'AP_M', 'AP_L', 'AR1', 'AR10', 'AR100', 'AR_S', 'AR_M', 'AR_L']
    summary = {'checkpoint': args.resume, 'ann': args.ann, 'overall': dict(zip(stat_names, map(float, ev.stats[:12]))),
               'per_class': per_class}
    focus_id = [cid for cid, n in names.items() if n.lower() == args.focus.lower()]
    if focus_id:
        summary['focus_class'] = args.focus
        summary['focus_breakdown'] = {f'score>={t}': focus_breakdown(gt, dets, focus_id[0], t) for t in args.score_thr}

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(summary, open(args.out, 'w'), indent=2)
    json.dump(dets, open(os.path.splitext(args.out)[0] + '_dets.json', 'w'))
    print('\nper-class (AP / AP50 / AP75):')
    for n, v in per_class.items():
        print(f'  {n:16s} {v["AP"]*100:5.1f} / {v["AP50"]*100:5.1f} / {v["AP75"]*100:5.1f}   (n_gt={v["n_gt"]})')
    if focus_id:
        for k, v in summary['focus_breakdown'].items():
            print(f'  [{args.focus} {k}] P={v["precision"]:.3f} R={v["recall"]:.3f} TP={v["tp"]} '
                  f'FP={v["fp_total"]} (bg {v["fp_background"]}, other-class {v["fp_on_other_class_gt"]}) '
                  f'FN missed={v["fn_missed"]} wrong-class={v["fn_wrong_class"]}')
    print('saved', args.out)


if __name__ == '__main__':
    main()
