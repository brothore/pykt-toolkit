"""One bounded async-vs-blocking QIKT training worker.

The launcher owns the environment (notably CUDA_LAUNCH_BLOCKING) and the
release barrier.  This worker only performs the fixed training workload and
writes a deterministic digest of the final ``model.state_dict()`` *after* the
timed interval has ended.  It never saves scientific model weights.
"""
import argparse
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import time

import numpy as np
import torch
from torch.utils.data import default_collate

from evaluate_validation import load_run, load_saved_model
from prediction_progress import atomic_json

STATE_DIGEST_FORMAT = 'state_dict_sha256_v1:sorted-keys,dtype,shape,raw-cpu-bytes'


def state_dict_sha256(model):
    """Hash a state dict without pickle/timestamps (deterministic across runs)."""
    digest = hashlib.sha256()
    state = model.state_dict()
    for key in sorted(state):
        tensor = state[key].detach().to('cpu').contiguous()
        digest.update(key.encode('utf-8'))
        digest.update(b'\0')
        digest.update(str(tensor.dtype).encode('ascii'))
        digest.update(b'\0')
        digest.update(str(tuple(tensor.shape)).encode('ascii'))
        digest.update(b'\0')
        try:
            payload = tensor.numpy().tobytes()
        except TypeError:  # e.g. bfloat16 has no numpy dtype
            payload = tensor.view(torch.uint8).numpy().tobytes()
        digest.update(payload)
    return digest.hexdigest()


def observed_flags():
    deterministic = getattr(torch, 'are_deterministic_algorithms_enabled', lambda: None)
    return {
        'CUDA_LAUNCH_BLOCKING': os.environ.get('CUDA_LAUNCH_BLOCKING'),
        'CUBLAS_WORKSPACE_CONFIG': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
        'cudnn_deterministic': bool(torch.backends.cudnn.deterministic),
        'cudnn_benchmark': bool(torch.backends.cudnn.benchmark),
        'deterministic_algorithms': bool(deterministic()),
        'torch_version': torch.__version__,
        'cuda_version': torch.version.cuda,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec', type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    out = args.spec.parent
    started = time.perf_counter()
    stopping = False

    def request_stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    # Fail loudly if the launcher did not provide the exact requested flags.
    # This check runs before the first CUDA initialisation.
    requested_flags = spec['runtime_flags']
    observed_env = {key: os.environ.get(key) for key in requested_flags}
    if observed_env != requested_flags:
        raise RuntimeError(f'launcher flag mismatch: requested={requested_flags} observed={observed_env}')

    torch.set_num_threads(spec['threads'])
    from pykt.utils import set_seed
    seed_used = 42 + spec['worker']
    set_seed(seed_used)
    np.random.seed(42)
    torch.cuda.reset_peak_memory_stats()

    config, paths = load_run(spec['checkpoint_dir'])
    model = load_saved_model(config, paths, device='cuda')
    initial_digest_started = time.perf_counter()
    initial_digest = state_dict_sha256(model)
    initial_digest_seconds = time.perf_counter() - initial_digest_started

    cfg = config['data_config']
    from pykt.datasets.que_data_loader import KTQueDataset
    dataset = KTQueDataset(
        str(paths['fragment_path']), cfg['input_type'],
        set(cfg['folds']) - {paths['fold']}, cfg['num_c'], cfg['max_concepts'],
        mode='train', aug_probs={})
    indices = np.random.default_rng(42).permutation(len(dataset))
    if len(indices) < spec['global_batches'] * spec['batch_size']:
        raise ValueError('Insufficient unique training batches')
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    native = importlib.import_module('pykt.models.train_model')

    batch_size = spec['batch_size']

    def batch(number):
        selected = indices[number * batch_size:(number + 1) * batch_size]
        data = [dataset[int(i)] for i in selected]
        return default_collate(data)

    finite = torch.ones((), dtype=torch.bool, device='cuda')

    def step(data):
        nonlocal finite
        model.model.train()
        loss = native.model_forward(model, data)
        # Keep the finite check on the device: a per-batch .cpu()/item() sync
        # would hide exactly the async-vs-blocking effect under audit.
        finite = finite & torch.isfinite(loss.detach()).all()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        return loss

    numbers = spec['batches']
    if not numbers:
        raise ValueError('Worker received no batches')
    warm = batch(numbers[0])
    for _ in range(spec['warmup']):
        if stopping:
            raise SystemExit(130)
        step(warm)
    torch.cuda.synchronize()
    ready = time.perf_counter()
    atomic_json(out / 'ready.json', {
        'pid': os.getpid(),
        'ready_seconds': ready - started,
        'initial_state_sha256': initial_digest,
        'state_digest_format': STATE_DIGEST_FORMAT,
        'runtime_flags': observed_flags(),
    })

    release = Path(spec['release'])
    while not release.exists():
        if stopping:
            raise SystemExit(130)
        time.sleep(0.01)

    timed_start = time.perf_counter()
    tokens = 0
    count = 0
    last_loss = None
    for number in numbers:
        if stopping:
            break
        data = batch(number)
        tokens += int(data['smasks'].sum())
        last_loss = step(data)
        count += 1
    torch.cuda.synchronize()
    ended = time.perf_counter()

    # Everything below is excluded from the timed interval.
    all_losses_finite = bool(finite.item())
    last_loss_value = None if last_loss is None else float(last_loss.detach().cpu())
    if last_loss_value is not None and not math.isfinite(last_loss_value):
        last_loss_value = None
    digest_started = time.perf_counter()
    final_digest = state_dict_sha256(model)
    digest_seconds = time.perf_counter() - digest_started

    runtime_flags = observed_flags()
    result = {
        'status': 'stopped' if stopping else 'completed',
        'cell': spec['cell'],
        'blocking': spec['blocking'],
        'concurrency': spec['concurrency'],
        'worker': spec['worker'],
        'pid': os.getpid(),
        'seed_used': seed_used,
        'data_seed': 42,
        'checkpoint_path': str(paths['checkpoint_path']),
        'config_path': str(paths['config_path']),
        'fragment_path': str(paths['fragment_path']),
        'raw_path': str(paths['raw_path']),
        'fold': paths['fold'],
        'config_seed': paths['seed'],
        'device_name': torch.cuda.get_device_name(torch.cuda.current_device()),
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'batches_requested': len(numbers),
        'steps': count,
        'scored_positions': tokens,
        'timed_start': timed_start,
        'timed_end': ended,
        'timed_seconds': ended - timed_start,
        'startup_warmup_seconds': ready - started,
        'initial_state_sha256': initial_digest,
        'initial_digest_seconds': initial_digest_seconds,
        'final_state_sha256': final_digest,
        'state_digest_format': STATE_DIGEST_FORMAT,
        'digest_started_after_timed_end': digest_started >= ended,
        'digest_seconds': digest_seconds,
        'all_losses_finite': all_losses_finite,
        'last_loss': last_loss_value,
        'runtime_flags': runtime_flags,
        'requested_flags': requested_flags,
        'flags_match_requested': all(runtime_flags.get(k) == v for k, v in requested_flags.items()),
        'allocator_peak_allocated_mib': torch.cuda.max_memory_allocated() / 1024 ** 2,
        'allocator_peak_reserved_mib': torch.cuda.max_memory_reserved() / 1024 ** 2,
        'host_max_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        'cpu_user_seconds': resource.getrusage(resource.RUSAGE_SELF).ru_utime,
    }
    atomic_json(out / 'result.json', result)
    if stopping:
        raise SystemExit(130)


if __name__ == '__main__':
    main()
