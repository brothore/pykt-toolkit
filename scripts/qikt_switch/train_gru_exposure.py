"""Related-view candidate plus native UID ranking; independent RNG checkpoints."""
import argparse
import copy
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import torch
from torch.utils.data import DataLoader,Subset
from pykt.datasets.que_data_loader import KTQueDataset
from pykt.utils import set_seed
from evaluate_validation import load_run
from gru_data_v2_objective import DenseTargets,install_objective
from gru_combined_objective import GeneratorBundle, install_combined_pairs, epoch_statistics
from gru_exposure_objective import install_exposure,install_selective_pairs
from prediction_progress import atomic_json,digest
from resumable_qikt import train_qikt


def main():
    p=argparse.ArgumentParser();p.add_argument('--spec',type=Path,required=True);p.add_argument('--preflight-only',action='store_true');p.add_argument('--device',choices=['cpu','cuda'],default='cuda');a=p.parse_args();spec=json.loads(a.spec.read_text());out=Path(spec['output']);out.mkdir(parents=True,exist_ok=True)
    if a.device!='cuda' and not a.preflight_only:raise ValueError('CPU supports acceptance only')
    with (out/'.training.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);torch.set_num_threads(2);set_seed(42)
        config,paths=load_run(spec['baseline_checkpoint']);config=copy.deepcopy(config);cfg=config['data_config'];cfg['dpath']=str(paths['data_dir']);config['data_related_pairs']=spec;config['params'].update(fold=0,seed=42,save_dir=str(out));atomic_json(out/'config.json',config)
        make=lambda folds:KTQueDataset(str(paths['fragment_path']),cfg['input_type'],folds,cfg['num_c'],cfg['max_concepts'],mode='train' if 0 not in folds else 'test',aug_probs={})
        native=make({1,2,3,4});valid=make({0});shared=Path(spec['shared']);teacher=torch.load(shared/'teacher.pt',map_location='cpu',weights_only=True)
        train=DataLoader(DenseTargets(native,teacher,torch.zeros_like(teacher)),batch_size=32,num_workers=0);val=DataLoader(valid,batch_size=32,num_workers=0);generator=torch.Generator().manual_seed(6242);aux_generator=torch.Generator().manual_seed(4242);train.sampler.generator=GeneratorBundle(aux_generator,generator)
        extra=KTQueDataset(spec['view_file'],cfg['input_type'],{1,2,3,4},cfg['num_c'],cfg['max_concepts'],mode='train',aug_probs={})
        factory=importlib.import_module('pykt.models.init_model');factory.device=a.device;settings=copy.deepcopy(config['model_config']);lr=settings.pop('learning_rate');settings['version']='gru';model=factory.init_model('qikt_mamba',settings,cfg,'attn')
        if sum(isinstance(m,torch.nn.GRU) for m in model.modules())!=2:raise ValueError('Expected two independent GRUs')
        selected_uids=None
        if spec['pair_scope']=='weak_oof' or spec['aux_scope']=='weak_oof':
            weak_path=Path(spec['weak_uids']);weak=json.loads(weak_path.read_text())
            if weak.get('fold0_used') is not False:raise ValueError('Training-only OOF provenance required')
            for source,sha in weak['inputs'].items():
                if digest(Path(source))!=sha:raise ValueError('OOF source modified')
            selected_uids=set(map(int,weak['weak_uids']));train_uids=set(map(int,native.dori['uid']));valid_uids=set(map(int,valid.dori['uid']))
            if not selected_uids or not selected_uids.issubset(train_uids) or selected_uids & valid_uids:raise ValueError('OOF UID training/validation isolation failed')
            atomic_json(out/'target_uid_audit.json',dict(selected=len(selected_uids),training=len(train_uids),validation_overlap=0,weak_sha256=digest(weak_path),training_only=True))
        if spec['aux_scope']=='weak_oof':
            indices=[i for i,uid in enumerate(extra.dori['uid']) if int(uid) in selected_uids]
            if not indices:raise ValueError('No selected real-history views')
            extra=Subset(extra,indices)
        install_exposure(model,extra,aux_generator,spec['aux_every'],spec['aux_strength'],spec['anchor'])
        install_selective_pairs(model,spec['strength'],generator,selected_uids if spec['pair_scope']=='weak_oof' else None,spec['keep'])
        def save_stats(epoch):
            s=epoch_statistics(model);s.update(epoch=epoch,aux_every=spec['aux_every'],aux_scope=spec['aux_scope'],pair_scope=spec['pair_scope'],pair_coefficient=spec['strength'],pair_rng_sha256=hashlib.sha256(generator.get_state().numpy().tobytes()).hexdigest(),aux_rng_sha256=hashlib.sha256(aux_generator.get_state().numpy().tobytes()).hexdigest(),all_native_targets_preserved=True)
            atomic_json(out/f'pair_epoch_{epoch:03d}.json',s)
        current=[0]
        def prepare_epoch(model,loader,epoch,folder):
            if current[0]:save_stats(current[0])
            current[0]=epoch;model._combined_stats=None;model._v2_epoch=epoch;model._v2_step=(epoch-1)*len(loader)
            atomic_json(out/f'exposure_epoch_{epoch:03d}.json',dict(epoch=epoch,native_updates=len(loader),auxiliary_updates=sum(((epoch-1)*len(loader)+i)%spec['aux_every']==0 for i in range(1,len(loader)+1)),auxiliary_pool=len(extra),aux_scope=spec['aux_scope'],pair_scope=spec['pair_scope'],all_native_targets_preserved=True))
        model._sequence_objective=SimpleNamespace(prepare_epoch=prepare_epoch)
        dependencies=[Path(__file__),Path(__file__).with_name('gru_exposure_objective.py'),Path(__file__).with_name('gru_uid_pair_objective.py'),Path(__file__).with_name('gru_combined_objective.py'),Path('/root/pykt-toolkit/pykt/utils/utils.py'),Path(spec['view_file']),Path(spec['view_audit']),Path(__file__).with_name('gru_data_v2_objective.py'),a.spec.resolve(),paths['fragment_path'],shared/'teacher.pt',shared/'ready.json']
        if selected_uids is not None:dependencies.append(Path(spec['weak_uids']))
        model.resume_source_dependencies=[str(p) for p in dependencies];atomic_json(out/'identity.json',dict(spec=spec,pid=os.getpid(),source_sha256={str(p):digest(p) for p in dependencies},runtime_flags={k:os.environ.get(k) for k in ['CUDA_LAUNCH_BLOCKING','CUBLAS_WORKSPACE_CONFIG']},native_order_unchanged=True,pair_rng='loader.sampler.generator bundle; independently seeded aux4242/pair6242',resume_granularity='Completed epoch'))
        opt=torch.optim.Adam(model.parameters(),lr=float(lr));os.environ.pop('QIKT_V2_PROTOCOL',None);os.environ['QIKT_SWITCH_TRAIN_RESUME']='1'
        if a.preflight_only:
            model._v2_step=spec['aux_every']-2
            for i,batch in enumerate(train):
                model.model.train();opt.zero_grad();_,loss=model.train_one_step(batch);loss.backward()
                if not torch.isfinite(loss) or any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):raise ValueError('Nonfinite pair objective/gradients')
                opt.step()
                if i==1:break
            atomic_json(out/'preflight.json',dict(passed=True,scientific_training=False,mode=spec['mode'],pair_stats=epoch_statistics(model),extra_branch_exercised=True));return
        try:train_qikt(model,train,val,200,opt,str(out),save_model=True,data_config=cfg,fold=0)
        finally:
            if current[0]:save_stats(current[0])
        state=torch.load(out/'training_resume.ckpt',map_location='cpu',weights_only=False);stats=dict(completed_epochs=state['completed_epochs'],selected_epoch=state['best_epoch'],actual_epoch=state['best_epoch']);atomic_json(out/'training_stats.json',stats);atomic_json(out/'training_complete.json',dict(completed=True,**stats,weights_sha256=digest(out/'attn_model.ckpt')))


if __name__=='__main__':main()
