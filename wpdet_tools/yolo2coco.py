"""Convert YOLO-format splits to COCO JSON for DEIM (category ids are 0-based, remap_mscoco_category=False).

Usage:
  python yolo2coco.py dspcbsd   # DsPCBSD+: train -> train(90%) + minival(10%), official val -> test
  python yolo2coco.py pdd       # pcb-defect-dataset_clean_splitA: train / val / test as given
"""
import json
import os
import random
import sys

from PIL import Image

OUT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')

DATASETS = {
    'dspcbsd': {
        'root': r'datasets/DsPCBSD+/Data_YOLO',
        'names': ['SH', 'SP', 'SC', 'OP', 'MB', 'HB', 'CS', 'CFO', 'BMFO'],
        # output split -> (source split folder, selector)
        'splits': {'train': ('train', 'keep'), 'minival': ('train', 'hold'), 'test': ('val', 'all')},
        'holdout_ratio': 0.10,
    },
    'pdd': {
        'root': r'datasets/pcb-defect-dataset_clean_splitA',
        'names': ['mouse_bite', 'spur', 'missing_hole', 'short', 'open_circuit', 'spurious_copper'],
        'splits': {'train': ('train', 'all'), 'val': ('val', 'all'), 'test': ('test', 'all')},
        'holdout_ratio': 0.0,
    },
}

SEED = 42


def list_images(root, split):
    d = os.path.join(root, 'images', split)
    return sorted(f for f in os.listdir(d) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')))


def convert(name):
    cfg = DATASETS[name]
    root, names = cfg['root'], cfg['names']
    out_dir = os.path.abspath(os.path.join(OUT_ROOT, name))
    os.makedirs(out_dir, exist_ok=True)

    # deterministic holdout for model selection (only used when a split is 'keep' / 'hold')
    holdout = {}
    for out_split, (src, sel) in cfg['splits'].items():
        if sel in ('keep', 'hold') and src not in holdout:
            files = list_images(root, src)
            rng = random.Random(SEED)
            shuffled = files[:]
            rng.shuffle(shuffled)
            n_hold = int(round(len(files) * cfg['holdout_ratio']))
            holdout[src] = set(shuffled[:n_hold])

    summary = {}
    for out_split, (src, sel) in cfg['splits'].items():
        files = list_images(root, src)
        if sel == 'keep':
            files = [f for f in files if f not in holdout[src]]
        elif sel == 'hold':
            files = [f for f in files if f in holdout[src]]

        images, annotations = [], []
        ann_id = 0
        skipped = 0
        per_class = [0] * len(names)
        for img_id, f in enumerate(files):
            with Image.open(os.path.join(root, 'images', src, f)) as im:
                W, H = im.size
            images.append({'id': img_id, 'file_name': f, 'width': W, 'height': H})
            lbl = os.path.join(root, 'labels', src, os.path.splitext(f)[0] + '.txt')
            if not os.path.exists(lbl):
                continue
            for line in open(lbl):
                t = line.split()
                if len(t) < 5:
                    continue
                c = int(t[0])
                cx, cy, w, h = (float(v) for v in t[1:5])
                x1 = max(0.0, (cx - w / 2) * W)
                y1 = max(0.0, (cy - h / 2) * H)
                x2 = min(float(W), (cx + w / 2) * W)
                y2 = min(float(H), (cy + h / 2) * H)
                bw, bh = x2 - x1, y2 - y1
                if bw < 1 or bh < 1:
                    skipped += 1
                    continue
                annotations.append({'id': ann_id, 'image_id': img_id, 'category_id': c,
                                    'bbox': [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
                                    'area': round(bw * bh, 2), 'iscrowd': 0})
                per_class[c] += 1
                ann_id += 1

        coco = {'images': images, 'annotations': annotations,
                'categories': [{'id': i, 'name': n} for i, n in enumerate(names)]}
        out_json = os.path.join(out_dir, f'{out_split}.json')
        with open(out_json, 'w') as fp:
            json.dump(coco, fp)
        summary[out_split] = {'images': len(images), 'boxes': len(annotations), 'skipped(<1px)': skipped,
                              'img_folder': os.path.join(root, 'images', src).replace('\\', '/'),
                              'per_class': dict(zip(names, per_class))}
        print(out_split, summary[out_split])

    with open(os.path.join(out_dir, 'summary.json'), 'w') as fp:
        json.dump(summary, fp, indent=2)


if __name__ == '__main__':
    for n in (sys.argv[1:] or DATASETS.keys()):
        print('=====', n)
        convert(n)
