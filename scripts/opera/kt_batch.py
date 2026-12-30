"""Reserve one GPU for three bounded training processes, verified by job.py."""
from kt_bridge import *
import subprocess,signal

def batch(group,arms,*,root=C,script='kt_bridge.py'):
    dest=root/group
    dest.mkdir(exist_ok=True)
    stop=[]
    signal.signal(signal.SIGTERM,lambda *_:stop.append(True))
    procs={}
    try:
        for idx,(models,work) in enumerate([(NAMES[:-1],arms),(NAMES[-1:],arms[::2]),(NAMES[-1:],arms[1::2])]):
            if not work:continue
            env=dict(os.environ,KT_MODELS=','.join(models),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
            with (dest/f'fit{idx}.log').open('a') as f:
                p=subprocess.Popen([sys.executable,'-u',script,'fit',*work],env=env,stdout=f,stderr=subprocess.STDOUT)
                procs[idx]=p
                print('lane',idx,p.pid,models,work,time.time(),flush=True)
        while procs:
            if stop:raise SystemExit(75)
            for idx,p in list(procs.items()):
                if p.poll() is not None:
                    if p.returncode: raise RuntimeError((idx,p.pid,p.returncode))
                    del procs[idx]
            time.sleep(1)
    finally:
        for p in procs.values():
            if p.poll() is None:p.terminate()
        for p in procs.values():p.wait()
if __name__=='__main__':batch(sys.argv[1],sys.argv[2:])
