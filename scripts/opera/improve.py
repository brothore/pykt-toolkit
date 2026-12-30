from kt_bridge import *
from kt_batch import batch
OUT=R/'c25'
ARMS=['plain-all','contrast']
if __name__=='__main__':
    task=sys.argv[1]
    if task=='batch':
        batch('train',ARMS,root=OUT,script='improve.py')
    elif task=='fit':
        for k in sys.argv[2:]:
            for m in os.environ['KT_MODELS'].split(','):
                run(k,m,variant='both',root=OUT)
    elif task=='eval':
        evaluate([OUT/'runs/42'/m/k for m in NAMES for k in ARMS])
    elif task=='check':
        import torch
        from kt_material import get
        from mech_model import Mechanism
        from model import Questions
        for k in ARMS:
            get(k)
            for m in NAMES:
                net=Mechanism(Questions(I,folder(k),'full',64,False),m,64,.2,'concat','both').eval()
                q=torch.arange(10)[None];r=q%2
                with torch.no_grad():
                    a=net(q,r)
                    r[:,4:]=1-r[:,4:]
                    torch.testing.assert_close(a[:,:4],net(q,r)[:,:4],atol=1e-6,rtol=0)
                assert not (OUT/'runs/42'/m/k).exists()
        print('OK')
    else:raise ValueError(task)
