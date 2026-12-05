"""Run one resumable DKT/AKT screening arm, or summarize the bounded batch."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd

from container_memory_budget import container_budget
from prediction_progress import atomic_json, digest

MODES = ('baseline', 'local_history', 'past_timing')
MODELS = ('dkt', 'akt')


def run_arm(root, name):
    from evaluate_akt_mechanism import evaluate
    from train_akt_mechanism import train

    out = root / name
    out.mkdir(exist_ok=True)
    with (out / 'run.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = json.loads((root / f'{name}.json').read_text())
        model = config['params']['model_name']
        baseline = None if config['mechanism'] == 'baseline' else root / f'{model}_baseline'
        result = out / 'strict_validation/result.json'
        if result.exists():
            return 0
        if baseline and not (baseline / 'strict_validation/result.json').exists():
            raise RuntimeError('Matched baseline did not complete')
        budget = container_budget()
        free = int(subprocess.check_output(
            ['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
            text=True, timeout=10).strip())
        atomic_json(out / 'admission.json', dict(container=budget, gpu_free_mib=free))
        if free < 11264 or budget['conservative_available_gib'] < 9:
            raise RuntimeError('Insufficient headroom for a training process plus reserve')
        exit_code = 1
        try:
            complete = out / 'training_complete.json'
            if not complete.exists():
                exit_code = train(config, out)
                if exit_code:
                    return exit_code
            exit_code = 1
            completed = json.loads(complete.read_text())
            if digest(out / 'best_model.ckpt') != completed['weights_sha256']:
                raise ValueError('Selected checkpoint hash mismatch')
            exit_code = evaluate(out, baseline)
            return exit_code
        finally:
            atomic_json(out / 'stage_exit.json', dict(code=exit_code, updated=time.time()))


def summarize(root):
    inputs = root / 'cohorts.json'
    cohorts = json.loads(inputs.read_text())
    runs = {}
    for model in MODELS:
        for mode in MODES:
            name = f'{model}_{mode}'
            out = root / name / 'strict_validation'
            path = out / 'result.json'
            if not path.exists():
                continue
            result = json.loads(path.read_text())
            scores = pd.read_csv(out / 'sequence_auc.csv').set_index('orirow')
            if not scores.index.is_unique:
                raise ValueError(f'Duplicate sequence ID in {name}')
            runs[name] = (result, scores.auc)
    rows = {}
    for name, (result, scores) in runs.items():
        model = result['model']
        _, base_scores = runs[f'{model}_baseline']
        groups = {}
        for group, ids in cohorts.items():
            delta = (scores.loc[ids] - base_scores.loc[ids]).to_numpy()
            draws = np.random.default_rng(3407).choice(delta, (1000, len(ids)), replace=True)
            groups[group] = dict(mean=float(scores.loc[ids].mean()), delta=float(delta.mean()),
                                 ci95=np.quantile(draws.mean(axis=1), [.025, .975]).tolist(),
                                 improved=int((delta > 1e-12).sum()), declined=int((delta < -1e-12).sum()))
        balance = result.get('balance', {})
        change = balance.get('deltas', {})
        passed = bool(balance and all(balance['checks'].values()) and
                      change['fixed_baseline_bottom20_mean'] > 0 and change['own_bottom20_mean'] > 0 and
                      groups['qikt_weak20']['delta'] > 0)
        rows[name] = dict(result=result, groups=groups, preliminary_candidate=passed)
    atomic_json(root / 'summary.json', dict(expected=6, completed=len(rows),
                cohort_sha256=digest(inputs), rows=rows))
    lines = [
        '# DKT 和 AKT 历史模块筛选结果',
        '',
        f'nips_task34 fold0 开发验证，seed3407，已完成 {len(rows)}/6 项。正式 windowauclate_mean 缺失。',
        '',
        '| 配置 | 实际/选中epoch | 题目AUC | 序列均值 | 标准差 | 极差 | QIKT固定弱20% ΔAUC | 高切换弱17人 ΔAUC | 退化序列 | 初步通过 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---|',
    ]
    for name, row in rows.items():
        result, groups = row['result'], row['groups']
        primary = result['cohorts']['primary_20_5']
        weak, switch = groups['qikt_weak20'], groups['qikt_high_switch_weak17']
        declined = result.get('balance', {}).get('worsened', 0)
        status = '基线' if name.endswith('_baseline') else '是' if row['preliminary_candidate'] else '否'
        lines.append(
            f"| {name} | {result['completed_epochs']}/{result['selected_epoch']} | "
            f"{result['validation_question_auc']:.6f} | {primary['mean']:.6f} | "
            f"{primary['std']:.6f} | {primary['range']:.6f} | {weak['delta']:+.6f} | "
            f"{switch['delta']:+.6f} | {declined} | {status} |"
        )
    lines += ['', '配对区间与各项保护指标见同目录 summary.json。']
    temp = root / 'results.md.tmp'
    temp.write_text('\n'.join(lines) + '\n')
    temp.replace(root / 'results.md')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('arm', choices=[f'{m}_{v}' for m in MODELS for v in MODES] + ['summary'])
    args = parser.parse_args()
    if args.arm == 'summary':
        summarize(args.root)
    else:
        raise SystemExit(run_arm(args.root, args.arm))
