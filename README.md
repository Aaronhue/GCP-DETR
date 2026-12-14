# GCP-DETR

Code for the final project report **"GCP-DETR: A Wavelet-Prototype Detection Transformer with Box-Aligned Gap Context for Defect Inspection in PCB Images"** (Fall 2026, Intelligent Manufacturing Systems).

In AOI images of printed circuit boards, an open circuit looks much like a mouse bite or the designed spacing between traces. Whether a gap severs a trace can only be judged from the copper on both sides of it. This repository contains:

- **WPFormer-Det**: WPFormer (PVTv2-B2 backbone, FPN, wavelet (WCA) and prototype (PCA) cross-attention) converted into a box detector inside the DEIM / D-FINE framework.
- **GCPA (Gap-Context Prototype Attention)**: for every query, a 9×9 grid of stride-4 features is sampled over the query's reference box enlarged twice (λ = 2), so that both ends of a candidate gap fall inside the window. The samples are pooled into 8 local prototypes with a content- and position-aware soft assignment, and the local prototypes compete with the 16 image-level prototypes in a single attention. GCPA adds 0.085 M parameters and no auxiliary loss.
- **GCP-DETR** = WPFormer-Det + GCPA.

## Results

Every configuration was trained once (seed 0). Checkpoints are selected on a validation split, never on the test set.

**DsPCBSD+ test set** (official validation split, 2,051 images; input 512×512, 36 epochs, batch 4)

| Model | Params | AP | AP50 | AP75 | Open-circuit AP | Mouse-bite AP |
|---|---|---|---|---|---|---|
| WPFormer-Det | 31.8 M | 36.6 | 66.0 | 35.1 | 37.0 | 28.0 |
| GCP-DETR | 31.9 M | 41.7 | 71.7 | 41.3 | 43.2 | 31.9 |

**PCB-Defect tile test set** (291 tiles; input 640×640, 20 epochs, batch 4)

| Model | AP | AP50 | AP75 | Open-circuit AP |
|---|---|---|---|---|
| WPFormer-Det | 50.7 | 99.0 | 40.4 | 47.9 |
| GCP-DETR | 51.5 | 98.5 | 43.8 | 47.0 |

On the PCB-Defect tiles, AP50 is saturated; GCPA keeps overall AP and tightens boxes, but does not improve open circuits. See the report for the ablations, error analysis, and limitations.

## Code layout

| Path | Content |
|---|---|
| `engine/deim/wpformer.py` | WPFormer-Det (`WPFormerFPN`, `WPCrossAttention`, `WPFormerDFINETransformer`) and GCPA (`WPCrossAttentionM2`, `WPFormerDFINETransformerM2`); the orientation-prior variant (`*M1`) |
| `engine/deim/orient.py` | Trace-orientation targets for the orientation-prior variant (computed from the image and the GT boxes; no template image is used) |
| `engine/backbone/pvtv2.py` | PVTv2 backbone (from WPFormer / PVT) |
| `configs/wpdet/` | All configurations used in the report (see below) |
| `wpdet_tools/` | Data conversion, test-set evaluation, paired bootstrap, inference-time ablations, error analysis |

Everything else is the DEIM code base, unchanged except for the module registrations in `engine/backbone/__init__.py` and `engine/deim/__init__.py`.

In the configuration and code names, "Module 2" / `m2` is GCPA and "Module 1" / `m1` is the orientation-prior variant.

| Config (`configs/wpdet/`) | Model in the report |
|---|---|
| `wpdet_dspcbsd.yml`, `wpdet_pdd.yml` | WPFormer-Det (baseline) |
| `wpdet_dspcbsd_m2only.yml`, `wpdet_pdd_m2only.yml` | **GCP-DETR** (WPFormer-Det + GCPA) |
| `wpdet_dspcbsd_m2only_e1.yml` | GCPA ablation: window = reference box (λ = 1) |
| `wpdet_dspcbsd_m1.yml`, `wpdet_dspcbsd_m1v2.yml`, `wpdet_pdd_m1v2.yml` | + orientation priors (v1, v2); `wpdet_pdd_m1.yml` is the base of the pdd v2 config |
| `wpdet_dspcbsd_m2.yml`, `wpdet_pdd_m2.yml` | + orientation priors v2 + GCPA |
| `wpdet_*_deim_dfine_s.yml`, `wpdet_*_dfine_s.yml`, `wpdet_*_rtdetrv2_r18.yml` | DEIM-D-FINE-S, D-FINE-S, RT-DETRv2-R18 trained with the same data, input size, schedule and batch size |

`dspcbsd` = DsPCBSD+, `pdd` = PCB-Defect tiles.

## Installation

Tested with Python 3.10, PyTorch 2.5.1 and CUDA 12.1 on one RTX 4070 SUPER (12 GB) under Windows 11.

```bash
conda create -n gcpdetr python=3.10
conda activate gcpdetr
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install opencv-python pillow   # used by the analysis scripts
```

## Data

The datasets are not redistributed here. Obtain them from their original sources:

- **DsPCBSD+**: S. Lv *et al.*, "A dataset for deep learning based detection of printed circuit board surface defect," *Scientific Data*, 2024 (YOLO format, `Data_YOLO`).
- **PCB-Defect tiles**: 600×600 tiles of PKU-Market-PCB (W. Huang and P. Wei, arXiv:1901.08204), in YOLO format, with every PKU source image in exactly one of train / val / test (`pcb-defect-dataset_clean_splitA`).

Expected layout (relative to the repository root):

```
datasets/
  DsPCBSD+/Data_YOLO/{images,labels}/{train,val}
  pcb-defect-dataset_clean_splitA/{images,labels}/{train,val,test}
```

Convert to COCO JSON (written to `data/`):

```bash
python wpdet_tools/yolo2coco.py dspcbsd   # train -> train (90%) + minival (10%, seed 42); official val -> test
python wpdet_tools/yolo2coco.py pdd       # train / val / test as given
```

## Pretrained weights

Put the ImageNet-pretrained backbones in `weights/`:

- `pvt_v2_b2.pth`: PVTv2-B2, from the [PVT](https://github.com/whai362/PVT) or [WPFormer](https://github.com/fengyan-cv/WPFormer) repository.
- `PPHGNetV2_B0_stage1.pth` (D-FINE-S, DEIM-D-FINE-S) and `ResNet18_vd_pretrained_from_paddle.pth` (RT-DETRv2-R18): the download links are in `engine/backbone/hgnetv2.py` and `engine/backbone/presnet.py`.

## Training

Run from the repository root:

```bash
python train.py -c configs/wpdet/wpdet_dspcbsd_m2only.yml --use-amp --seed 0   # GCP-DETR on DsPCBSD+
python train.py -c configs/wpdet/wpdet_dspcbsd.yml --use-amp --seed 0          # WPFormer-Det baseline
```

Outputs go to `outputs/<config name>/`; the checkpoint selected on the validation split is `best_stg2.pth` (or `best_stg1.pth`).

## Evaluation

```bash
# COCO metrics, per-class AP and an open-circuit error breakdown on the test set
python wpdet_tools/eval_test.py -c configs/wpdet/wpdet_dspcbsd_m2only.yml -r outputs/dspcbsd_m2only/best_stg2.pth \
    --ann data/dspcbsd/test.json --img datasets/DsPCBSD+/Data_YOLO/images/val \
    --focus OP --out outputs/dspcbsd_m2only/test_eval.json

# Paired image-level bootstrap of the AP difference between two models
python wpdet_tools/bootstrap_ap.py --ann data/dspcbsd/test.json \
    --a outputs/dspcbsd_baseline/test_eval_dets.json --b outputs/dspcbsd_m2only/test_eval_dets.json \
    --names baseline GCP-DETR

# Inference-time ablation: switch off the local (default) or the global prototypes (WPDET_M2_ABL=global)
python wpdet_tools/eval_no_local.py -c configs/wpdet/wpdet_dspcbsd_m2only.yml -r outputs/dspcbsd_m2only/best_stg2.pth \
    --ann data/dspcbsd/test.json --img datasets/DsPCBSD+/Data_YOLO/images/val --focus OP --out outputs/dspcbsd_m2only/test_no_local.json
```

For the PCB-Defect tiles use `data/pdd/test.json`, `datasets/pcb-defect-dataset_clean_splitA/images/test` and `--focus open_circuit`.

## Acknowledgements and license

This code is built on [DEIM](https://github.com/ShihuaHuang95/DEIM) and [D-FINE](https://github.com/Peterande/D-FINE) (Apache License 2.0; see `LICENSE`). The WPFormer-Det components in `engine/deim/wpformer.py` and the backbone in `engine/backbone/pvtv2.py` are adapted from [WPFormer](https://github.com/fengyan-cv/WPFormer) (F. Yan *et al.*, CVPR 2025) and [PVT](https://github.com/whai362/PVT); the file headers state what was taken and what was changed. The new code in this repository is released under the Apache License 2.0; adapted third-party code remains subject to the terms of its original authors.
