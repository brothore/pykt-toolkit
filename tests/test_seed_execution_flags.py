"""Seeding must not silently turn production CUDA into synchronous debugging."""
import random

import numpy as np
import pytest
import torch

from pykt.utils import set_seed


@pytest.mark.parametrize('blocking', [None, '0', '1'])
def test_seed_preserves_execution_environment(monkeypatch, blocking):
    if blocking is None:
        monkeypatch.delenv('CUDA_LAUNCH_BLOCKING', raising=False)
    else:
        monkeypatch.setenv('CUDA_LAUNCH_BLOCKING', blocking)
    monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    set_seed(31)
    first = (random.random(), np.random.rand(), torch.rand(3))
    set_seed(31)
    second = (random.random(), np.random.rand(), torch.rand(3))
    import os
    assert os.environ.get('CUDA_LAUNCH_BLOCKING') == blocking
    assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
    assert first[:2] == second[:2]
    assert torch.equal(first[2], second[2])


def test_seed_supplies_default_cublas_config(monkeypatch):
    monkeypatch.delenv('CUBLAS_WORKSPACE_CONFIG', raising=False)
    set_seed(0)
    import os
    assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':16:8'
