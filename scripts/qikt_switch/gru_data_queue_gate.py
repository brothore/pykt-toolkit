"""Calibrate before allowing campaign GPU tasks; never stop foreign work."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from cooperative_process import run_cooperative
from prediction_progress import atomic_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root
    scripts=Path(__file__).resolve().parent
    run_cooperative([sys.executable,str(scripts/'calibrate_resources.py'),'--protocol',str(root/'calibration_protocol.json'),'--output-dir',str(root/'calibration')],check=True)
    s=json.loads((root/'calibration/summary.json').read_text());slots=min(s['recommendations'][k]['recommended_concurrency'] for k in ['training','inference'])
    # Both tested sizes are within the project's maximum new-channel budget.
    slots=min(2,slots);subprocess.run(['tsp','-S',str(slots)],check=True)
    atomic_json(root/'resource_ready.json',dict(passed=True,slots=slots,evidence=str(root/'calibration/summary.json'),scope='Representative original dual-GRU batch32; not a global optimum for all future expert loads'))


if __name__=='__main__':main()
