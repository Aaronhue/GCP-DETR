"""CPU check of one comparison config (run from the repository root, one config per process):
    python wpdet_tools/test_comparisons.py configs/wpdet/wpdet_dspcbsd_deim_dfine_s.yml
Prints the resolved recipe (model parts, criterion losses, augmentation ops / stop epochs, multi-scale, epochs,
batch, optimizer groups, eval size, data paths), loads the pretrained backbone, runs one train step and one eval pass.
The train step uses one batch from the REAL train dataloader and the val dataloader is built too (added 12/14: the first
RT-DETRv2 run failed at dataloader build, which a hand-made batch did not catch).
"""
import os
import sys

import torch

sys.path.insert(0, os.getcwd())
from engine.core import YAMLConfig  # noqa: E402

torch.manual_seed(0)
torch.set_num_threads(4)
cfg = YAMLConfig(sys.argv[1])
y = cfg.yaml_cfg
m = y['DEIM']
td, vd = y['train_dataloader'], y['val_dataloader']
crit_name = y['criterion']
print(f"output_dir   {cfg.output_dir}")
print(f"model        backbone {m['backbone']} | encoder {m['encoder']} | decoder {m['decoder']}")
print(f"criterion    {crit_name} losses {y[crit_name]['losses']} weights {y[crit_name]['weight_dict']}")
print(f"data         classes {y['num_classes']} remap {y['remap_mscoco_category']} | train {td['dataset']['ann_file']} "
      f"| val {vd['dataset']['ann_file']} | eval size {y['eval_spatial_size']}")
ops = [o['type'] for o in td['dataset']['transforms']['ops']]
print(f"augment      {ops}")
print(f"             policy epoch {td['dataset']['transforms']['policy']['epoch']} | mixup "
      f"{td['collate_fn'].get('mixup_prob', 0)} {td['collate_fn'].get('mixup_epochs')} | collate stop "
      f"{td['collate_fn'].get('stop_epoch')} | multi-scale base_size_repeat {td['collate_fn'].get('base_size_repeat')}")
print(f"schedule     epochs {y['epoches']} | batch {td['total_batch_size']} | lrsheduler {y.get('lrsheduler')} "
      f"flat {y.get('flat_epoch')} no_aug {y.get('no_aug_epoch')} warmup {y.get('warmup_iter')}")
model, crit = cfg.model, cfg.criterion
opt = cfg.optimizer
print('optimizer    ' + ' | '.join(f"group{i}: {len(g['params'])} tensors lr {g['lr']:.1e} wd {g['weight_decay']}"
                                    for i, g in enumerate(opt.param_groups)))
print(f"params       total {sum(p.numel() for p in model.parameters()) / 1e6:.3f} M "
      f"(backbone {sum(p.numel() for p in model.backbone.parameters()) / 1e6:.3f} M)")
if hasattr(model.decoder, 'orient_head'):
    print(f"orient head  {model.decoder.orient_head is not None}")

td['num_workers'] = 0; vd['num_workers'] = 0
loader = cfg.train_dataloader
x, tg = next(iter(loader))
vloader = cfg.val_dataloader
print(f"dataloaders  train {len(loader.dataset)} images, batch {tuple(x.shape)}, labels {[t['labels'].tolist() for t in tg]} "
      f"| collate scales {loader.collate_fn.scales} stop {loader.collate_fn.stop_epoch} | val {len(vloader.dataset)} images")
model.train(); crit.train()
out = model(x, targets=tg)
losses = crit(out, tg, epoch=0, step=0, global_step=0, epoch_step=1)
loss = sum(losses.values())
loss.backward()
nog = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
print(f"train step   loss {float(loss):.3f}, {len(losses)} terms, params without grad: {len(nog)} {nog[:4]}")
model.eval()
with torch.no_grad():
    o = model(torch.rand(1, 3, *y['eval_spatial_size']))
print(f"eval         logits {tuple(o['pred_logits'].shape)} boxes {tuple(o['pred_boxes'].shape)}")
print('OK')
