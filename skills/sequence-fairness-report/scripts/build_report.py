"""Build a portable, audited sequence fairness report from a manifest."""
import argparse
import os
from pathlib import Path
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--report',type=Path,required=True)
    p.add_argument('--review-notes',type=Path);p.add_argument('--render-only',action='store_true');a=p.parse_args()
    # This tool performs no CUDA work. Set before importing numerical libraries.
    os.environ['CUDA_VISIBLE_DEVICES']=''
    for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ.setdefault(key,'2')
    from fairness_report.pipeline import build
    from fairness_report.render import render
    from fairness_report.inputs import atomic_json,sha256
    if a.render_only:
        import json
        result=json.loads((a.output_dir/'analysis.json').read_text())
        if sha256(a.manifest)!=result['identity']['manifest']:raise ValueError('Manifest changed; rerun analysis before rendering')
        for name,sha in result['identity']['code'].items():
            if name!='render.py' and sha256(Path(__file__).parent/'fairness_report'/name)!=sha:raise ValueError('Calculation code changed; rerun analysis before rendering')
        for path,sha in result['provenance'].items():
            if sha256(path)!=sha:raise ValueError('Input changed; cannot publish stale analysis')
    else:result=build(a.manifest,a.output_dir)
    if result is None:return 130
    publication=render(result,a.report,a.review_notes.read_text() if a.review_notes else None)
    publication['renderer_sha256']=sha256(Path(__file__).parent/'fairness_report/render.py')
    publication['entrypoint_sha256']=sha256(Path(__file__))
    if a.review_notes:publication['review_notes_sha256']=sha256(a.review_notes)
    atomic_json(a.output_dir/'publication.json',publication)
    print(publication,flush=True);return 0


if __name__=='__main__':sys.exit(main())
