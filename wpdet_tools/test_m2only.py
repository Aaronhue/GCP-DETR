"""CPU checks for the "baseline + Module 2 only" ablation config. Run from the repository root:
    python wpdet_tools/test_m2only.py
1. config: baseline criterion / collate, no orientation head, baseline WCA (mscw1, no mscw_dir / orient_proj)
2. parameter count = baseline + FPN d1 branch + Module 2 local parameters, nothing else
3. train step: DEIM loss + backward, every Module-2 parameter and the FPN d1 branch get gradient, no orient output
4. equivalence: baseline weights loaded, local prototypes switched off -> predictions identical to the baseline model
5. local prototypes on -> predictions change (the path is used)
"""
import os
import sys

import torch

sys.path.insert(0, os.getcwd())
from engine.core import YAMLConfig  # noqa: E402
from engine.deim.wpformer import WPCrossAttentionM2  # noqa: E402

torch.manual_seed(0)

cfg = YAMLConfig('configs/wpdet/wpdet_dspcbsd_m2only.yml')
base_cfg = YAMLConfig('configs/wpdet/wpdet_dspcbsd.yml')
model, crit = cfg.model, cfg.criterion
base = base_cfg.model

# ---------------------------------------------------------------- 1. config
print('criterion', type(crit).__name__, '| collate', cfg.yaml_cfg['train_dataloader']['collate_fn']['type'])
assert type(crit).__name__ == 'DEIMCriterion', type(crit)
assert cfg.yaml_cfg['train_dataloader']['collate_fn']['type'] == 'BatchImageCollateFunction'
assert model.decoder.orient_head is None
names = [n for n, _ in model.named_parameters()]
assert not any('orient' in n or 'mscw_dir' in n for n in names), [n for n in names if 'orient' in n or 'mscw_dir' in n]
for layer in model.decoder.decoder.layers:
    ca = layer.cross_attn
    assert isinstance(ca, WPCrossAttentionM2) and hasattr(ca, 'mscw1') and not ca.direction_gating and not ca.use_orient_embed
print('1. config OK')

# ---------------------------------------------------------------- 2. parameters
bnames = dict(base.named_parameters())
mnames = dict(model.named_parameters())
extra = sorted(set(mnames) - set(bnames))
missing = sorted(set(bnames) - set(mnames))
assert not missing, missing
for n in set(bnames) & set(mnames):
    assert bnames[n].shape == mnames[n].shape, n
bad = [n for n in extra if not ('cross_attn.local_' in n or 'outconv1' in n or 'Translayer1_1' in n or 'latlayer1' in n)]
assert not bad, bad
n_m2 = sum(mnames[n].numel() for n in extra if 'cross_attn.local_' in n)
n_d1 = sum(mnames[n].numel() for n in extra if 'cross_attn.local_' not in n)
n_base = sum(p.numel() for p in base.parameters())
print(f'2. params: baseline {n_base / 1e6:.3f} M + Module 2 {n_m2 / 1e6:.3f} M + FPN d1 {n_d1 / 1e6:.3f} M '
      f'= {sum(p.numel() for p in model.parameters()) / 1e6:.3f} M')

# ---------------------------------------------------------------- 3. train step
model.train()
crit.train()
x = torch.rand(2, 3, 512, 512)
targets = [
    {'boxes': torch.tensor([[0.5, 0.5, 0.1, 0.12], [0.2, 0.3, 0.05, 0.08]]), 'labels': torch.tensor([3, 4])},
    {'boxes': torch.tensor([[0.6, 0.4, 0.2, 0.1]]), 'labels': torch.tensor([3])},
]
out = model(x, targets=targets)
assert 'orient_logits' not in out
losses = crit(out, targets, epoch=0, step=0, global_step=0, epoch_step=1)
assert not any('orient' in k for k in losses)
loss = sum(losses.values())
loss.backward()
no_grad = [n for n in extra if mnames[n].grad is None or mnames[n].grad.abs().sum() == 0]
assert not no_grad, f'no grad: {no_grad}'
print(f'3. train step OK: loss {float(loss):.3f}, {len(losses)} terms, all {len(extra)} new tensors get gradient')

# ---------------------------------------------------------------- 4/5. eval: equivalence with the baseline
base.eval()
model.eval()
sd = base.state_dict()
res = model.load_state_dict(sd, strict=False)
assert not res.unexpected_keys, res.unexpected_keys
assert all('cross_attn.local_' in k or 'outconv1' in k or 'Translayer1_1' in k or 'latlayer1' in k
           for k in res.missing_keys), res.missing_keys
xe = torch.rand(1, 3, 512, 512)
with torch.no_grad():
    ob = base(xe)
    for layer in model.decoder.decoder.layers:
        layer.cross_attn.use_local = False
    o_off = model(xe)
    for layer in model.decoder.decoder.layers:
        layer.cross_attn.use_local = True
    o_on = model(xe)
d_off = max((ob[k] - o_off[k]).abs().max().item() for k in ('pred_logits', 'pred_boxes'))
d_on = max((ob[k] - o_on[k]).abs().max().item() for k in ('pred_logits', 'pred_boxes'))
print(f'4. local off vs baseline: max |diff| = {d_off:.2e}')
assert d_off < 1e-4, d_off
print(f'5. local on  vs baseline: max |diff| = {d_on:.2e}')
assert d_on > 1e-3, d_on
print('ALL OK')
