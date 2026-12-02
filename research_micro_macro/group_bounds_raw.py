import argparse
from pathlib import Path
import pandas as pd
import numpy as np

def groups(d,lo,hi):
    wage=d.j10.where(d.j10>0)
    return {'all':np.ones(len(d),bool),'age_under35':(d.age<35).to_numpy(),'age35_49':d.age.between(35,49).to_numpy(),'age50plus':(d.age>=50).to_numpy(),'male':(d.h5==1).to_numpy(),'female':(d.h5==2).to_numpy(),'education_no_degree':(d.educ<21).to_numpy(),'education_degree':(d.educ>=21).to_numpy(),'wage_low':(wage<=lo).to_numpy(),'wage_middle':((wage>lo)&(wage<=hi)).to_numpy(),'wage_high':(wage>hi).to_numpy(),'wage_missing':d.j10.isna().to_numpy(),'wage_zero':(d.j10==0).to_numpy()}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--private',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    panel=pd.read_csv(a.data);lookup={(r.idind,r.year):r for r in panel.itertuples()};records=[]
    for start in (2015,2017,2019):
        d=pd.read_csv(Path(a.private)/f'cohort_{start}.csv.gz');lo,hi=d.j10.where(d.j10>0).quantile([1/3,2/3]);masks=groups(d,lo,hi)
        for horizon in range(1,6):
            status=np.ones(len(d),int)
            for i,person in enumerate(d.idind):
                for year in range(start+1,start+horizon+1):
                    r=lookup.get((person,year))
                    if r is None or str(r.age_anomaly).upper()=='TRUE' or r.state=='unknown':status[i]=-1;break
                    if r.state=='no_job':status[i]=0;break
            for label,mask in masks.items():
                n=int(mask.sum())
                if n:records.append(dict(start_year=start,horizon=horizon,group=label,n=n,observed_lower=float((status[mask]==1).mean()),observed_upper=float((status[mask]!=0).mean()),unknown_fraction=float((status[mask]==-1).mean())))
    pd.DataFrame(records).to_csv(Path(a.out)/'raw_group_bounds.csv',index=False)
