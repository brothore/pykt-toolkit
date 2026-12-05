"""Read-only gradient audit on training batches; never updates/saves weights."""
import argparse
import json
from pathlib import Path
import signal
import statistics
import subprocess
import torch
from torch.nn import functional as F
from torch.utils.data import default_collate
from pykt.datasets.que_data_loader import KTQueDataset
from pykt.utils import set_seed
from evaluate_validation import load_run,load_saved_model
from gru_uid_pair_objective import native_fusion_logit,uid_pair_loss
from prediction_progress import atomic_json,digest


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    active=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
    if active:raise RuntimeError('Defer read-only GPU audit while another CUDA process is active')
    stopping=False
    def stop(*_):
        nonlocal stopping
        stopping=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    spec=json.loads((a.run/'spec.json').read_text());config,paths=load_run(a.run);torch.set_num_threads(2);set_seed(42);model=load_saved_model(config,paths,device='cuda');model.version='gru';cfg=config['data_config']
    make=lambda path:KTQueDataset(str(path),cfg['input_type'],{1,2,3,4},cfg['num_c'],cfg['max_concepts'],mode='train',aug_probs={})
    native=make(paths['fragment_path']);extra=make(spec['view_file']);teacher=torch.load(Path(spec['shared'])/'teacher.pt',map_location='cpu',weights_only=True);parameters=[p for p in model.parameters() if p.requires_grad]
    numbers=[round(i*(len(native)//32-1)/11) for i in range(12)];identity=dict(checkpoint_sha256=digest(paths['checkpoint_path']),teacher_sha256=digest(Path(spec['shared'])/'teacher.pt'),fragment_sha256=digest(paths['fragment_path']),view_sha256=digest(Path(spec['view_file'])),source_sha256=digest(Path(__file__)),numbers=numbers)
    ip=a.output/'identity.json'
    if ip.exists() and json.loads(ip.read_text())!=identity:raise ValueError('Audit inputs changed')
    atomic_json(ip,identity);progress=a.output/'progress.json';rows=json.loads(progress.read_text())['rows'] if progress.exists() else []
    capture=[];predict=model.predict_one_step
    def captured(data,return_details=False,**kwargs):
        outputs,processed=predict(data,return_details=True,**kwargs);capture[:]=[outputs]
        return (outputs,processed) if return_details else outputs['y']
    model.predict_one_step=captured
    def vector(loss):
        gradients=torch.autograd.grad(loss,parameters,retain_graph=True,allow_unused=True)
        return torch.cat([(g.detach() if g is not None else torch.zeros_like(p)).reshape(-1).float() for p,g in zip(parameters,gradients)])
    def cosine(x,y):return float((torch.dot(x,y)/(x.norm()*y.norm()).clamp_min(1e-20)).cpu())
    for number in numbers[len(rows):]:
        if stopping:break
        set_seed(42+number);model.model.train();indices=list(range(number*32,(number+1)*32));batch=default_collate([native[i] for i in indices]);prediction,base=model.train_one_step(batch);outputs=capture[0];mask=batch['smasks'].to('cuda').bool();q=teacher[indices].to('cuda')[mask].double().clamp(1e-7,1-1e-7);p=prediction[mask].double().clamp(1e-7,1-1e-7)
        kl=.02*(F.binary_cross_entropy(p,q)-F.binary_cross_entropy(q,q));pair,_=uid_pair_loss(native_fusion_logit(model,outputs),batch['shft_rseqs'],batch['smasks'],batch['uid'],'fragment',torch.Generator().manual_seed(6242+number),64)
        gb=vector(base);gp=vector(.1*pair);gk=vector(kl)
        generator=torch.Generator().manual_seed(4242+number);sample=torch.randint(len(extra),(32,),generator=generator).tolist();_,aux=model.train_one_step(default_collate([extra[i] for i in sample]));ga=vector(.1*aux)
        bnorm=float(gb.norm().cpu());row=dict(batch=number,base_loss=float(base.detach().cpu()),weighted_pair_loss=float((.1*pair).detach().cpu()),weighted_KL_loss=float(kl.detach().cpu()),weighted_aux_on_active_step=float((.1*aux).detach().cpu()),base_gradient_norm=bnorm,pair_gradient_ratio=float(gp.norm().cpu())/bnorm,KL_gradient_ratio=float(gk.norm().cpu())/bnorm,aux_active_gradient_ratio=float(ga.norm().cpu())/bnorm,pair_base_cosine=cosine(gp,gb),KL_base_cosine=cosine(gk,gb),aux_base_cosine=cosine(ga,gb));rows.append(row);atomic_json(progress,dict(rows=rows,status='running',scientific_training=False))
        del capture[:];del gb,gp,gk,ga,outputs,prediction,base,pair,kl,aux
    keys=[k for k in rows[0] if k!='batch'] if rows else []
    summary=dict(status='stopped' if stopping else 'completed',rows=rows,medians={k:statistics.median(r[k] for r in rows) for k in keys},scientific_training=False,optimizer_steps=0,scope='Training folds1-4; saved RF_r2 selected epoch24, train-mode dropout,12 original batches. Gradient diagnostics are local to this checkpoint, not the full training trajectory; auxiliary active-step gradients are not averaged every10 updates.')
    atomic_json(a.output/'summary.json',summary)
    if stopping:raise SystemExit(130)


if __name__=='__main__':main()
