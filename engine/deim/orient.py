"""
Module 1 supervision: trace-orientation targets computed from the (augmented) test image itself + the GT boxes.
No template / golden image is used.

Per image (after all DEIM augmentations, inside the collate function, i.e. in dataloader workers):
  1. copper mask: Otsu on Lab-L (2-class for bare copper, e.g. DsPCBSD+; 3-class "everything above the
     darkest class" for green solder-mask boards, e.g. PKU) at half resolution (stride 2);
  2. trace direction from the structure tensor of the copper mask (direction = perpendicular to the dominant
     gradient), 18 undirected bins of 10 deg; low-coherence copper (pads, junctions, plane interiors) -> ignore;
  3. open-circuit boxes: the trace direction around the box is estimated (doubled-angle mean) and the copper mask
     is closed with a line element along that direction, so the GAP inside an open box gets the trace's direction
     (Batra et al., CVPR 2019: orientation targets continue through breaks). If no clear direction -> ignore;
  4. labels at stride 4: 0..17 = direction bin, 18 = background (no copper), 255 = ignore.
Images produced by MixUp are fully ignored (blended images cannot be binarised reliably).
"""
import math

import cv2
import numpy as np
import torch

from ..core import register
from ..data.dataloader import BatchImageCollateFunction

N_BINS = 18
BG = N_BINS          # 18
IGNORE = 255


def _otsu2(x):
    t, _ = cv2.threshold(x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return t


def _otsu3_low(x):
    """Lower threshold of a 3-class Otsu on a uint8 image (vectorised)."""
    hist = np.bincount(x.ravel(), minlength=256).astype(np.float64)
    p = hist / max(hist.sum(), 1)
    i = np.arange(256, dtype=np.float64)
    P, S = np.cumsum(p), np.cumsum(p * i)
    mu = S[-1]
    t1, t2 = np.meshgrid(np.arange(256), np.arange(256), indexing='ij')
    valid = t2 > t1
    w0, m0 = P[t1], S[t1]
    w1, m1 = P[t2] - P[t1], S[t2] - S[t1]
    w2, m2 = 1 - P[t2], mu - S[t2]
    with np.errstate(divide='ignore', invalid='ignore'):
        v = m0 ** 2 / w0 + m1 ** 2 / w1 + m2 ** 2 / w2
    v[~valid | (w0 <= 0) | (w1 <= 0) | (w2 <= 0)] = -1
    k = int(np.argmax(v))
    return k // 256


def copper_mask(img_u8_rgb, method='otsu2'):
    L = cv2.cvtColor(img_u8_rgb, cv2.COLOR_RGB2LAB)[..., 0]
    L = cv2.GaussianBlur(L, (3, 3), 0)
    if L.max() - L.min() < 10:
        return np.zeros(L.shape, np.uint8)
    t = _otsu2(L) if method == 'otsu2' else _otsu3_low(L)
    m = (L > t).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))


def structure_tensor(mask, sigma_g=1.0, sigma_rho=2.0):
    m = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma_g)
    gx = cv2.Sobel(m, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(m, cv2.CV_32F, 0, 1, ksize=3)
    j11 = cv2.GaussianBlur(gx * gx, (0, 0), sigma_rho)
    j22 = cv2.GaussianBlur(gy * gy, (0, 0), sigma_rho)
    j12 = cv2.GaussianBlur(gx * gy, (0, 0), sigma_rho)
    phi = 0.5 * np.arctan2(2 * j12, j11 - j22)                    # dominant gradient (normal) angle
    theta = np.mod(np.degrees(phi) + 90.0, 180.0)                 # trace direction, [0, 180)
    energy = j11 + j22
    coh = np.sqrt((j11 - j22) ** 2 + 4 * j12 ** 2) / (energy + 1e-6)
    return theta, coh, energy


def line_kernel(length, theta_deg):
    length = max(3, int(length) | 1)
    k = np.zeros((length, length), np.uint8)
    c = length // 2
    dx, dy = math.cos(math.radians(theta_deg)) * c, math.sin(math.radians(theta_deg)) * c
    cv2.line(k, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1, 1)
    return k


def orient_target(img_chw, boxes_cxcywh, labels, open_label, method='otsu2', out_stride=4, work_stride=2,
                  coh_thr=0.6, return_debug=False, ignore_defects=False, bridge_open=True):
    """img_chw: float tensor/array in [0,1], (3,H,W). boxes: normalised cxcywh. Returns uint8 [H/out, W/out].
    ignore_defects: set every non-open defect box to IGNORE. The target is meant to describe the NORMAL copper
    layout; inside e.g. a conductor foreign object the binarised mask has a hole whose rim would otherwise be
    labelled as an ordinary copper edge (v1 did this and CFO AP collapsed).
    bridge_open: label the gap inside open boxes with the trace direction (v1/v2). False = keep the OBSERVED layout
    (gap = background), as needed by the gap-continuity operator of v3, which must see the gap to reason about it."""
    img = img_chw.detach().cpu().numpy() if torch.is_tensor(img_chw) else np.asarray(img_chw)
    _, H, W = img.shape
    hw, ww = H // work_stride, W // work_stride
    rgb = (np.clip(img.transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8)
    rgb = cv2.resize(rgb, (ww, hw), interpolation=cv2.INTER_AREA)
    mask = copper_mask(rgb, method)
    theta, coh, energy = structure_tensor(mask)
    e_thr = 0.05 * float(np.percentile(energy[mask > 0], 90)) if mask.any() else 1.0
    bins = np.minimum((theta / (180.0 / N_BINS)).astype(np.int64), N_BINS - 1)

    lab = np.full((hw, ww), BG, np.uint8)
    cu = mask > 0
    good = cu & (coh > coh_thr) & (energy > e_thr)
    lab[cu] = IGNORE
    lab[good] = bins[good].astype(np.uint8)

    bridged = np.zeros((hw, ww), bool)
    if boxes_cxcywh is not None and len(boxes_cxcywh):
        bx = boxes_cxcywh.detach().cpu().numpy() if torch.is_tensor(boxes_cxcywh) else np.asarray(boxes_cxcywh)
        lb = labels.detach().cpu().numpy() if torch.is_tensor(labels) else np.asarray(labels)
        if ignore_defects:                              # before the open boxes, so bridging wins on overlaps
            for (cx, cy, bw, bh), l in zip(bx, lb):
                if int(l) == int(open_label):
                    continue
                x1, x2 = max(int(np.floor((cx - bw / 2) * ww)), 0), min(int(np.ceil((cx + bw / 2) * ww)), ww)
                y1, y2 = max(int(np.floor((cy - bh / 2) * hw)), 0), min(int(np.ceil((cy + bh / 2) * hw)), hw)
                if x2 > x1 and y2 > y1:
                    lab[y1:y2, x1:x2] = IGNORE
        for (cx, cy, bw, bh), l in zip(bx, lb):
            if int(l) != int(open_label) or not bridge_open:
                continue
            x1, x2 = int(np.floor((cx - bw / 2) * ww)), int(np.ceil((cx + bw / 2) * ww))
            y1, y2 = int(np.floor((cy - bh / 2) * hw)), int(np.ceil((cy + bh / 2) * hw))
            x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, ww), min(y2, hw)
            if x2 <= x1 or y2 <= y1:
                continue
            m = max(x2 - x1, y2 - y1)
            rx1, ry1, rx2, ry2 = max(x1 - m, 0), max(y1 - m, 0), min(x2 + m, ww), min(y2 + m, hw)
            sel = good[ry1:ry2, rx1:rx2]
            box_bg = ~cu[y1:y2, x1:x2]
            if sel.sum() < 8:
                lab[y1:y2, x1:x2][box_bg] = IGNORE
                continue
            ang = np.radians(theta[ry1:ry2, rx1:rx2][sel] * 2.0)
            w = coh[ry1:ry2, rx1:rx2][sel]
            vx, vy = (w * np.cos(ang)).sum() / w.sum(), (w * np.sin(ang)).sum() / w.sum()
            if math.hypot(vx, vy) < 0.5:
                lab[y1:y2, x1:x2][box_bg] = IGNORE
                continue
            dom = (math.degrees(math.atan2(vy, vx)) / 2.0) % 180.0
            k = line_kernel(1.2 * m + 3, dom)
            closed = cv2.morphologyEx(mask[ry1:ry2, rx1:rx2], cv2.MORPH_CLOSE, k)
            new = (closed > 0) & (mask[ry1:ry2, rx1:rx2] == 0)
            inbox = np.zeros_like(new)
            inbox[y1 - ry1:y2 - ry1, x1 - rx1:x2 - rx1] = True
            new &= inbox
            b = min(int(dom / (180.0 / N_BINS)), N_BINS - 1)
            sub = lab[ry1:ry2, rx1:rx2]
            sub[new] = b
            bridged[ry1:ry2, rx1:rx2] |= new
            if not new.any():                           # could not close the gap: do not call it background
                lab[y1:y2, x1:x2][box_bg] = IGNORE

    # stride work_stride -> out_stride, priority: oriented > ignore > background
    f = out_stride // work_stride
    ho, wo = hw // f, ww // f
    blk = lab[:ho * f, :wo * f].reshape(ho, f, wo, f).transpose(0, 2, 1, 3).reshape(ho, wo, f * f)
    oriented = np.where(blk < N_BINS, blk.astype(np.int16), -1).max(-1)
    out = np.where(oriented >= 0, oriented, np.where((blk == IGNORE).any(-1), IGNORE, BG)).astype(np.uint8)
    if return_debug:
        return out, {'mask': mask, 'lab_work': lab, 'bridged': bridged, 'theta': theta, 'coh': coh}
    return out


@register()
class OrientCollateFunction(BatchImageCollateFunction):
    """BatchImageCollateFunction + per-image orientation targets in targets[i]['orient'] (uint8, stride out_stride)."""

    def __init__(self, stop_epoch=None, ema_restart_decay=0.9999, base_size=640, base_size_repeat=None,
                 mixup_prob=0.0, mixup_epochs=[0, 0], open_label=3, binarize='otsu2', out_stride=4,
                 ignore_defects=False, bridge_open=True) -> None:
        super().__init__(stop_epoch=stop_epoch, ema_restart_decay=ema_restart_decay, base_size=base_size,
                         base_size_repeat=base_size_repeat, mixup_prob=mixup_prob, mixup_epochs=mixup_epochs)
        assert base_size_repeat is None, 'orientation targets assume no multi-scale resize in the collate'
        self.open_label, self.binarize, self.out_stride = open_label, binarize, out_stride
        self.ignore_defects, self.bridge_open = ignore_defects, bridge_open

    def __call__(self, items):
        images, targets = super().__call__(items)
        H, W = images.shape[-2:]
        for img, t in zip(images, targets):
            if 'mixup' in t:
                o = np.full((H // self.out_stride, W // self.out_stride), IGNORE, np.uint8)
            else:
                o = orient_target(img, t['boxes'], t['labels'], self.open_label, self.binarize, self.out_stride,
                                  ignore_defects=self.ignore_defects, bridge_open=self.bridge_open)
            t['orient'] = torch.from_numpy(o)
        return images, targets
