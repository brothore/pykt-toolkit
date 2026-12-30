import pandas as pd
from improve import *
B=R/'c26';L=R/'c27'
A='windowauclate_mean'
x,y,z=[pd.read_csv(p/'results.csv') for p in [OUT,B,L]]
assert [len(x),len(y),len(z)]==[160,30,30]
assert all((d.span==1).all() for d in (x,y,z))
assert len(pd.read_csv(B/'members.csv'))==150
def show(a,cols):
    print(a.groupby(cols)[[A,'macro','std','first5','delta_'+A]].mean().round(6).to_string())
show(z,['kt','arm'])
print(z.query("arm!='base'")[['model','kt','arm',A,'delta_'+A,'vs_g9_'+A,'vs_g9_macro','vs_g9_std']].round(5).to_string(index=False))
