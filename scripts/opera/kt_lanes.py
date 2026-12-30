"""Two bounded model lanes. GPU training and the unchanged CPU window exit."""
from kt_bridge import *
import subprocess,signal

def main(tag,arms):
    log=C/tag
    log.mkdir(exist_ok=True)
    stop=[]
    signal.signal(signal.SIGTERM,lambda *_:stop.append(1))
    # Limit CPU saturation during the serial recurrent branch.
    active=[]
    try:
        for i,models in enumerate([NAMES[:-1],NAMES[-1:]]):
            env=dict(os.environ,KT_MODELS=','.join(models),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
            with (log/f'fit{i}.log').open('a') as f:
                p=subprocess.Popen([sys.executable,'-u','kt_bridge.py','fit',*arms],env=env,stdout=f,stderr=subprocess.STDOUT)
            active.append(p);print('train',p.pid,models,arms,time.time(),flush=True)
        while active:
            if stop:raise SystemExit(75)
            for p in list(active):
                if p.poll() is not None:
                    if p.returncode:raise RuntimeError((p.pid,p.returncode))
                    active.remove(p)
            time.sleep(1)
    finally:
        for p in active:
            if p.poll() is None:p.terminate()
        for p in active:p.wait()
if __name__=='__main__':main(sys.argv[1],sys.argv[2:])
