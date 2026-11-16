"""Publish the portable skill's full AKT report, preserving the old snapshot."""
import argparse
import fcntl
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--render-only',action='store_true')
    p.add_argument('--report',type=Path);p.add_argument('--review-notes',type=Path);a=p.parse_args()
    repo=Path(__file__).resolve().parents[2];root=a.root.resolve();skill=repo/'skills/sequence-fairness-report/scripts'
    report=a.report or repo/'docs/AKT公平性机制迁移/01_结果汇总.md'
    review=a.review_notes or repo/'docs/AKT公平性机制迁移/04_报告复核结论.md'
    with (root/'.report.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if report.exists():
            snapshot=root/'report_snapshots';snapshot.mkdir(exist_ok=True)
            sha=hashlib.sha256(report.read_bytes()).hexdigest()
            if not (snapshot/(sha+'.md')).exists():shutil.copy2(report,snapshot/(sha+'.md'))
        manifest=root/'report_v2_manifest.json'
        if not a.render_only:subprocess.run([sys.executable,str(skill/'prepare_pykt_campaign.py'),'--root',str(root),'--output',str(manifest)],check=True)
        cmd=[sys.executable,str(skill/'build_report.py'),'--manifest',str(manifest),'--output-dir',str(root/'report_v2'),'--report',str(report)]
        if review.exists():cmd+=['--review-notes',str(review)]
        if a.render_only:cmd.append('--render-only')
        subprocess.run(cmd,check=True)


if __name__=='__main__':main()
