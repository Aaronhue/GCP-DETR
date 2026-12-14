"""Size-shortcut check for the OP / MB confusion.

Question: does a model separate open circuits (OP) from mouse bites (MB) only because MB boxes are smaller?
1. Size statistics of OP and MB GTs (sqrt(w*h) in ORIGINAL image pixels), and the accuracy of the trivial
   rule "small (area < 32^2) -> MB, else -> OP" on OP+MB GTs (how strong the size cue is).
2. Per size bin (quartiles of the OP+MB test sizes): for every OP / MB GT, the class of the top-scoring
   detection with IoU >= 0.5 and score >= thr (same rule as confusion.py), for each model.
   Reported per bin: MB->OP rate, OP->MB rate, correct rates.

usage: python size_confusion.py --ann test.json [--train train.json minival.json] --dets name=dets.json ... [--thr 0.3 0.5]
"""
import argparse
import json
from collections import defaultdict

import numpy as np


def iou_one_to_many(b, B):
    x1 = np.maximum(b[0], B[:, 0]); y1 = np.maximum(b[1], B[:, 1])
    x2 = np.minimum(b[0] + b[2], B[:, 0] + B[:, 2]); y2 = np.minimum(b[1] + b[3], B[:, 1] + B[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return inter / np.maximum(b[2] * b[3] + B[:, 2] * B[:, 3] - inter, 1e-9)


def outcomes(gts, dets_by_img, thr):
    """GT id -> predicted class id of the top-scoring det with IoU>=0.5 & score>=thr, or -1 (miss)."""
    out = {}
    for g in gts:
        d = dets_by_img.get(g['image_id'])
        if d is None:
            out[g['id']] = -1
            continue
        boxes, scores, cls = d
        m = scores >= thr
        if not m.any():
            out[g['id']] = -1
            continue
        iou = iou_one_to_many(np.asarray(g['bbox'], float), boxes[m])
        hit = iou >= 0.5
        out[g['id']] = int(cls[m][hit][np.argmax(scores[m][hit])]) if hit.any() else -1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ann', required=True)
    ap.add_argument('--train', nargs='*', default=[])
    ap.add_argument('--dets', nargs='+', required=True, help='name=path')
    ap.add_argument('--thr', type=float, nargs='+', default=[0.3, 0.5])
    ap.add_argument('--a', default='OP'); ap.add_argument('--b', default='MB')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    ann = json.load(open(args.ann))
    nid = {c['name']: c['id'] for c in ann['categories']}
    A, B = nid[args.a], nid[args.b]
    report = {}

    # ---- 1. size statistics (test, and train if given)
    def stats(anns, tag):
        rows = {}
        for name, cid in ((args.a, A), (args.b, B)):
            s = np.array([np.sqrt(g['bbox'][2] * g['bbox'][3]) for g in anns if g['category_id'] == cid])
            rows[name] = dict(n=len(s), median=float(np.median(s)), q25=float(np.percentile(s, 25)),
                              q75=float(np.percentile(s, 75)), small_frac=float((s < 32).mean()))
        sub = [g for g in anns if g['category_id'] in (A, B)]
        pred_b = np.array([g['bbox'][2] * g['bbox'][3] < 32 ** 2 for g in sub])
        is_b = np.array([g['category_id'] == B for g in sub])
        rows['rule_small_to_' + args.b + '_acc'] = float((pred_b == is_b).mean())
        print(f'[{tag}] ' + ' | '.join(f"{k}: n={v['n']} median {v['median']:.1f}px IQR {v['q25']:.1f}-{v['q75']:.1f} "
                                        f"small(<32^2) {v['small_frac']:.1%}" for k, v in rows.items() if isinstance(v, dict))
              + f" | rule 'small->{args.b}, else {args.a}' accuracy {rows['rule_small_to_' + args.b + '_acc']:.1%}")
        return rows

    report['size_test'] = stats(ann['annotations'], 'test')
    if args.train:
        tr = [g for f in args.train for g in json.load(open(f))['annotations']]
        report['size_train'] = stats(tr, 'train+minival')

    # ---- 2. confusion by size bin
    gts = [g for g in ann['annotations'] if g['category_id'] in (A, B)]
    size = np.array([np.sqrt(g['bbox'][2] * g['bbox'][3]) for g in gts])
    edges = np.percentile(size, [0, 25, 50, 75, 100])
    edges[-1] += 1e-6
    bin_of = np.clip(np.searchsorted(edges, size, side='right') - 1, 0, 3)
    labels = [f'{edges[i]:.0f}-{edges[i + 1]:.0f}px' for i in range(4)]
    print('size bins (sqrt(w*h), original px, quartiles of OP+MB):', labels)

    models = {}
    for spec in args.dets:
        name, path = spec.split('=', 1)
        by = defaultdict(list)
        for d in json.load(open(path)):
            by[d['image_id']].append((d['bbox'], d['score'], d['category_id']))
        models[name] = {k: (np.array([x[0] for x in v], float), np.array([x[1] for x in v]),
                            np.array([x[2] for x in v])) for k, v in by.items()}

    report['bins'] = labels
    report['confusion'] = {}
    for thr in args.thr:
        print(f'\nscore >= {thr}   (per bin: n_{args.a}/n_{args.b} ; {args.b}->{args.a} rate ; {args.a}->{args.b} rate ; '
              f'{args.a} correct ; {args.b} correct)')
        for name, dets in models.items():
            oc = outcomes(gts, dets, thr)
            rows = []
            for b in range(4):
                idx = np.where(bin_of == b)[0]
                ga = [gts[i] for i in idx if gts[i]['category_id'] == A]
                gb = [gts[i] for i in idx if gts[i]['category_id'] == B]
                r = dict(n_a=len(ga), n_b=len(gb),
                         b_to_a=sum(oc[g['id']] == A for g in gb), a_to_b=sum(oc[g['id']] == B for g in ga),
                         a_ok=sum(oc[g['id']] == A for g in ga), b_ok=sum(oc[g['id']] == B for g in gb))
                rows.append(r)
            report['confusion'][f'{name}@{thr}'] = rows
            tot = {k: sum(r[k] for r in rows) for k in rows[0]}
            print(f'  {name:10s} ' + ' || '.join(
                f"{labels[i]} {r['n_a']}/{r['n_b']}: {r['b_to_a'] / max(r['n_b'], 1):5.1%} ; {r['a_to_b'] / max(r['n_a'], 1):5.1%} ; "
                f"{r['a_ok'] / max(r['n_a'], 1):5.1%} ; {r['b_ok'] / max(r['n_b'], 1):5.1%}" for i, r in enumerate(rows))
                + f"  || all: {args.b}->{args.a} {tot['b_to_a']}, {args.a}->{args.b} {tot['a_to_b']}")
    if args.out:
        json.dump(report, open(args.out, 'w'), indent=1)
        print('saved', args.out)


if __name__ == '__main__':
    main()
