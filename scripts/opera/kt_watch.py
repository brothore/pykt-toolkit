"""Local, read-only ledger. Stop at the first failed or skipped dependency."""
import sys,subprocess,time
from kt_bridge import C,save
def tick():
    listing=subprocess.check_output(['tsp','-l'],text=True)
    ids=[int(k) for k in sys.argv[1:]]
    jobs={int(a[0]):a for a in (z.split() for z in listing.splitlines()) if a and a[0].isdigit() and int(a[0]) in ids}
    assert set(jobs)==set(ids)
    bad=[i for i,a in jobs.items() if a[1]=='skipped' or a[1]=='finished' and a[3]!='0']
    run=[i for i,a in jobs.items() if a[1]=='running']
    pending=[i for i,a in jobs.items() if a[1]=='queued']
    r=dict(ts=time.time(),bad=bad,running=run,remaining=len(pending),trains=len(list(C.glob('runs/*/*/*/all_results.json'))),
           verified=len(list(C.glob('runs/*/*/*/verified.json'))))
    save(C/'ledger.json',r)
    print(r,flush=True)
    if bad: raise SystemExit(1)
    return bool(run or pending)
if __name__=='__main__':
    while tick(): time.sleep(25)
