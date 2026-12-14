"""Inference-time ablation for Module 2: queries see only the 16 global prototypes (local gap-context prototypes
switched off; everything else, including the trained weights, unchanged). Same CLI as eval_test.py.
Set WPDET_M2_ABL=global to do the opposite (local prototypes only)."""
import os, runpy, sys
sys.path.insert(0, os.getcwd())
import engine.deim.wpformer as wp  # noqa: E402
_mode = os.environ.get('WPDET_M2_ABL', 'local')
_init = wp.WPCrossAttentionM2.__init__


def _patched(self, *a, **k):
    _init(self, *a, **k)
    if _mode == 'local':
        self.use_local = False
    elif _mode == 'global':
        self.use_global = False


wp.WPCrossAttentionM2.__init__ = _patched
print(f'[eval_no_local] Module-2 ablation mode: {_mode}')
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'eval_test.py'), run_name='__main__')
