"""Record GPU queue handoffs and preserve the reason when a finite batch drains."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import subprocess
import time

from prediction_progress import atomic_json


def command(argv, env):
    return subprocess.check_output(argv, env=env, text=True, timeout=15).strip()


def queue_states(listing):
    return {int(fields[0]): fields[1] for line in listing.splitlines()
            if len(fields := line.split(maxsplit=2)) >= 2 and fields[0].isdigit()}


def batch_status(jobs, states, pids):
    selected = {name: states.get(job, 'missing') for name, job in jobs.items()}
    active = {'running', 'queued'}
    if any(state in active for state in selected.values()):
        phase = 'gpu_process_present' if pids else 'awaiting_cuda'
    elif pids or any(state in active for state in states.values()):
        phase = 'batch_ended_other_gpu_work'
    else:
        phase = 'batch_drained'
    return phase, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--socket', required=True)
    args = parser.parse_args()
    root = args.root
    jobs = {name: int(job) for name, job in
            (line.split() for line in (root/'gpu_jobs.tsv').read_text().splitlines() if line.strip())}
    if len(jobs) < 2 or len(set(jobs.values())) != len(jobs):
        parser.error('Expected a baseline and at least one distinct GPU successor')
    env = dict(os.environ, TS_SOCKET=args.socket)
    previous = None
    terminal = {'batch_drained', 'batch_ended_other_gpu_work'}
    started = time.monotonic()
    while time.monotonic() - started < 21600:
        now = datetime.now().astimezone().isoformat(timespec='seconds')
        try:
            states = queue_states(command(['tsp', '-l'], env))
            pids = command(['nvidia-smi', '--query-compute-apps=pid',
                            '--format=csv,noheader,nounits'], env).splitlines()
            phase, selected = batch_status(jobs, states, pids)
            event = dict(timestamp=now, phase=phase, jobs=selected, cuda_pids=pids)
            if phase in terminal:
                event['resume_required'] = any(
                    selected[name] == 'missing' or not any((root/name/item).exists() for item in
                    ('completed.json','skipped.json')) for name in jobs)
                event['next_action'] = ('Inspect missing or failed job logs and resume from checkpoints'
                                        if event['resume_required'] else
                                        'Review completed results before registering the next bounded batch')
        except (OSError, subprocess.SubprocessError) as error:
            phase = 'observation_error'
            event = dict(timestamp=now,phase=phase,error=str(error))
        atomic_json(root/'gpu_handoff_latest.json',event)
        signature = {key: value for key,value in event.items() if key != 'timestamp'}
        if signature != previous:
            print(event,flush=True)
            previous = signature
        if phase in terminal:
            atomic_json(root/'gpu_handoff_terminal.json',event)
            return
        time.sleep(15)
    atomic_json(root/'gpu_handoff_timeout.json',dict(jobs=jobs,phase='observer_expired'))


if __name__ == '__main__':
    main()
