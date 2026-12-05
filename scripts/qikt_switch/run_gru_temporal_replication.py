"""Resumable matched-seed time-module replication and conditional follow-up."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from compare_validation import compare
from container_memory_budget import container_budget
from cooperative_process import run_cooperative
from gru_data_v2_evaluation import canonicalize
from gru_pair_trial import raw_guard
from prediction_progress import atomic_json, digest
from sequence_balance_metrics import assess_balance


def run(root, arm, plan):
    out = root / arm
    out.mkdir(exist_ok=True)
    if (out / 'balance.json').exists() or (out / 'completed.json').exists():
        return
    for path, expected in plan['sha256'].items():
        if digest(Path(path)) != expected:
            raise ValueError(f'Input or source changed: {path}')
    base = root / 'replica_baseline'
    if arm == 'replica_input':
        decision = json.loads((root / 'replica_joint/balance.json').read_text())
        if decision['passed']:
            atomic_json(out / 'skipped.json', dict(reason='Joint model passed replication'))
            return

    memory = container_budget()
    free = int(subprocess.check_output(
        ['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
        text=True, timeout=10).strip())
    atomic_json(out / 'admission.json', dict(memory=memory, gpu_free_mib=free))
    if free < 10240 or memory['conservative_available_gib'] < 9:
        raise RuntimeError('Insufficient GPU or container reserve')

    command = plan['commands'][arm]
    save_dir = out / 'saved_model'
    configs = list(save_dir.rglob('config.json'))
    if len(configs) > 1:
        raise ValueError('Ambiguous model checkpoint')
    progress = configs[0].parent / 'training_progress.json' if configs else None
    if not (progress and progress.exists() and json.loads(progress.read_text()).get('finished')):
        env = dict(os.environ, QIKT_SWITCH_RESUMABLE='1', QIKT_SWITCH_TRAIN_RESUME='1')
        with (out / 'training.log').open('a') as log:
            run_cooperative(command, cwd=plan['cwd'], env=env, stdout=log, stderr=log, check=True)
    config, = save_dir.rglob('config.json')
    checkpoint = config.parent
    stats = json.loads((checkpoint / 'training_progress.json').read_text())
    if not stats['finished']:
        raise RuntimeError('Training incomplete')
    raw = out / 'validation_raw'
    with (out / 'evaluation.log').open('a') as log:
        run_cooperative([sys.executable, str(Path(__file__).with_name('evaluate_window.py').resolve()),
                         '--checkpoint-dir', str(checkpoint), '--output-dir', str(raw),
                         '--source', 'validation', '--device', 'cuda', '--batch-size', '32',
                         '--checkpoint-batches', '64', '--resume'], stdout=log, stderr=log, check=True)
    result = canonicalize(raw / 'window_predictions.tsv', out / 'validation_window',
                          plan['evaluation_root'], stats['completed_epochs'], stats['best_epoch'], seed=3407)
    if arm == 'replica_baseline':
        atomic_json(out / 'completed.json', dict(result=result, checkpoint_sha256=digest(checkpoint / 'attn_model.ckpt')))
        return
    deadline = time.monotonic() + 3600
    while not (base / 'completed.json').exists():
        if time.monotonic() >= deadline:
            raise TimeoutError('Matched baseline evaluation did not finish within one hour')
        time.sleep(5)
    b, c = [pd.read_csv(p / 'validation_window/window_predictions.tsv', sep='\t',
                        dtype={'questions': str, 'concepts': str}) for p in (base, out)]
    comparison, paired = compare(b, c, 500, metric_key='windowauclate_mean')
    balance = assess_balance(paired, comparison['pooled_delta'])
    changes = balance['deltas']
    groups = {}
    for name, ids in plan['groups'].items():
        delta = paired.loc[ids, 'delta_auc'].to_numpy()
        rng = np.random.default_rng(3407)
        draws = rng.choice(delta, (2000, len(delta)), replace=True).mean(axis=1)
        groups[name] = dict(n=len(ids), delta=float(delta.mean()), ci95=np.quantile(draws, [.025, .975]).tolist())
    weak = groups['fixed_weak20']
    guard = raw_guard(raw / 'window_predictions.tsv', Path(plan['evaluation_root']))
    # raw_guard above also checks label/key identity against the original B0.
    raw_base = pd.read_csv(base / 'validation_raw/window_predictions.tsv', sep='\t',
                           dtype={'questions': str, 'concepts': str})
    raw_current = pd.read_csv(raw / 'window_predictions.tsv', sep='\t',
                              dtype={'questions': str, 'concepts': str})
    raw_comparison, raw_pair = compare(raw_base, raw_current, 1)
    raw_weak = float(raw_pair.loc[plan['groups']['fixed_weak20'], 'delta_auc'].mean())
    passed = (all(balance['checks'].values()) and changes['own_bottom20_mean'] > 0
              and changes['fixed_baseline_bottom20_mean'] > 0 and weak['delta'] >= .005
              and weak['ci95'][0] > 0 and raw_comparison['pooled_delta'] >= 0 and raw_weak > 0)
    paired.to_csv(out / 'paired_orirow.csv')
    atomic_json(out / 'balance.json', dict(balance=balance, comparison=comparison, groups=groups,
                result=result, passed=bool(passed), original_target_guard=guard, matched_raw_weak_delta=raw_weak,
                matched_raw_pooled_delta=raw_comparison['pooled_delta']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('arm', choices=['replica_baseline','replica_joint','replica_input'])
    args = parser.parse_args()
    root = args.root.resolve()
    plan = json.loads((root / 'plan.json').read_text())
    with (root / (args.arm + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(root, args.arm, plan)
