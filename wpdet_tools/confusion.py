"""Per-GT confusion: for each GT box, the class of the highest-scoring detection with IoU>=0.5 and score>=thr
('miss' if none). Also counts FP per predicted class that hit no GT of any class. Usage: confusion.py ann dets [thr]"""
import json, sys
import numpy as np

def iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw, ih = max(0, min(ax2, bx2) - max(a[0], b[0])), max(0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    return inter / max(a[2] * a[3] + b[2] * b[3] - inter, 1e-9)

ann, dets = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
thr = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
names = [c['name'] for c in sorted(ann['categories'], key=lambda c: c['id'])]
K = len(names)
gts, dts = {}, {}
for g in ann['annotations']: gts.setdefault(g['image_id'], []).append(g)
for d in dets:
    if d['score'] >= thr: dts.setdefault(d['image_id'], []).append(d)
M = np.zeros((K, K + 1), int)      # rows gt class, cols predicted class (+miss)
bgfp = np.zeros(K, int)
for iid in {i['id'] for i in ann['images']}:
    g, d = gts.get(iid, []), dts.get(iid, [])
    for gg in g:
        hits = [x for x in d if iou(x['bbox'], gg['bbox']) >= 0.5]
        M[gg['category_id'], max(hits, key=lambda x: x['score'])['category_id'] if hits else K] += 1
    for x in d:
        if all(iou(x['bbox'], gg['bbox']) < 0.5 for gg in g): bgfp[x['category_id']] += 1
print(f'thr={thr}  rows=GT, cols=top-scoring pred (IoU>=.5)')
print('      ' + ' '.join(f'{n:>5}' for n in names + ['miss']))
for i in range(K): print(f'{names[i]:>5} ' + ' '.join(f'{v:5d}' for v in M[i]))
print('bgFP  ' + ' '.join(f'{v:5d}' for v in bgfp))
