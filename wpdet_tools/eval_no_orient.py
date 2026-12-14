"""Inference-time ablation for Module 1: replace the orientation head output by uniform logits (no orientation
information reaches the decoder; the learned bias / mean embedding stays). Same CLI as eval_test.py."""
import os, runpy, sys
import torch
sys.path.insert(0, os.getcwd())
import engine.deim.wpformer as wp  # noqa: E402
_orig = wp.OrientHead.forward
wp.OrientHead.forward = lambda self, x: torch.zeros_like(_orig(self, x))
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'eval_test.py'), run_name='__main__')
