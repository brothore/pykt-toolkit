"""CPU, sequence-checkpointed comparison of every native validation window."""
import argparse
import gc
import json
from pathlib import Path
import tempfile
import pandas as pd
import torch
from pykt.datasets.que_data_loader import KTQueDataset
from pykt.preprocess.split_datasets_que import generate_window_sequences
from pykt.preprocess.split_datasets import ALL_KEYS
from pykt.models.qikt_question_evaluation import JointQuestionWindows
from evaluate_window import QuestionWindows
from evaluate_validation import load_run
from prediction_progress import atomic_json,digest


FIELDS=['qseqs','shft_qseqs','cseqs','shft_cseqs','rseqs','shft_rseqs','masks','smasks','tseqs','shft_tseqs']


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root.resolve();out=root/'all_native_windows';out.mkdir(exist_ok=True);plan=json.loads((root/'plan.json').read_text());config,paths=load_run(plan['baseline_checkpoint']);cfg=config['data_config'];torch.set_num_threads(2)
    identity={str(p):digest(p) for p in [Path(__file__),paths['raw_path'],Path('scripts/qikt_switch/evaluate_window.py'),Path('pykt/preprocess/split_datasets_que.py'),Path('pykt/datasets/que_data_loader.py'),Path('pykt/models/qikt_question_evaluation.py')]}
    state_path=out/'progress.json';state=json.loads(state_path.read_text()) if state_path.exists() else dict(identity=identity,next_sequence=0,windows=0,targets=0,status='running')
    if state['identity']!=identity:raise ValueError('Input/source changed during full native audit')
    if (out/'ready.json').exists():return
    raw=pd.read_csv(paths['raw_path']);raw=raw[raw.fold==0].sort_values('uid').reset_index(drop=True)
    try:
        for index in range(state['next_sequence'],len(raw)):
            frame=raw.iloc[index:index+1];uid=int(frame.uid.iloc[0]);expected=QuestionWindows(frame,200,cfg['max_concepts'])
            with tempfile.TemporaryDirectory(dir=out) as directory:
                folder=Path(directory)
                for name in ['skills_difficult_100.csv','questions_difficult_100.csv']:(folder/name).symlink_to(paths['data_dir']/name)
                original=generate_window_sequences(frame,[k for k in raw.columns if k in ALL_KEYS],maxlen=200);csv=folder/'native.csv';original.to_csv(csv,index=False)
                native=KTQueDataset(str(csv),cfg['input_type'],{0},cfg['num_c'],cfg['max_concepts'],mode='test',aug_probs={});wrapped=JointQuestionWindows(native)
                if len(native)!=len(expected):raise ValueError(f'uid={uid}: window counts differ')
                targets=0
                for position in range(len(native)):
                    real,meta=wrapped[position];other,ometa=expected[position]
                    for field in FIELDS:
                        if field in other and (field not in real or not torch.equal(real[field],other[field])):raise ValueError(f'uid={uid} window={position} field={field}: native input differs')
                    mask=other['smasks'].bool()
                    if int(meta['orirow'])!=int(ometa['orirow']) or not torch.equal(meta['qidxs'][mask],ometa['qidx'][mask]):raise ValueError(f'uid={uid} window={position}: absolute target identity differs')
                    targets+=int(mask.sum())
                if targets!=len(str(frame.responses.iloc[0]).split(','))-1:raise ValueError('Native target coverage differs')
                # Commit one verified sequence at a time, then discard only its
                # temporary derived CSV/cache. Original inputs are untouched.
                atomic_json(out/f'uid_{uid}.json',dict(uid=uid,windows=len(native),targets=targets,all_fields_equal=True))
                state.update(next_sequence=index+1,windows=state['windows']+len(native),targets=state['targets']+targets,status='running');atomic_json(state_path,state)
                del native,wrapped,original
            if index%25==0:gc.collect()
        state['status']='completed';atomic_json(state_path,state);atomic_json(out/'ready.json',dict(passed=True,sequences=len(raw),windows=state['windows'],targets=state['targets'],fields=FIELDS,all_window_inputs_and_absolute_targets_equal=True,identity=identity,scope='Full native preprocessing/KTQueDataset vs QuestionWindows, fold0 only, no model/GPU/test inference'))
    except BaseException as error:
        state.update(status='failed',error=repr(error));atomic_json(state_path,state);raise


if __name__=='__main__':main()
