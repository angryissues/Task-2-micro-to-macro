"""Require every requested refit before publishing aggregate intervals."""
import argparse
from pathlib import Path
import pandas as pd
p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--reps',type=int,default=100);a=p.parse_args();out=Path(a.out)
files=[out/f'refit_{i:03d}.csv' for i in range(a.reps)]
missing=[f.name for f in files if not f.exists()]
if missing:raise SystemExit(f'Incomplete: {len(missing)} refits missing; no final intervals written')
frames=[]
for i,f in enumerate(files):
    r=pd.read_csv(f);assert r.rep.eq(i).all();assert r.horizon.notna().any();frames.append(r)
d=pd.concat(frames,ignore_index=True);paths=d[d.horizon.notna()].copy()
assert not paths.duplicated(['rep','start_year','model','group','horizon']).any()
summary=paths.groupby(['start_year','model','group','horizon']).agg(reps=('rep','nunique'),median_delta=('trajectory_delta','median'),lower=('trajectory_delta',lambda x:x.quantile(.025)),upper=('trajectory_delta',lambda x:x.quantile(.975)),negative_fraction=('trajectory_delta',lambda x:(x<0).mean())).reset_index()
assert summary.reps.eq(a.reps).all()
summary.to_csv(out/'trajectory_refit_summary.csv',index=False)
d.to_csv(out/'refit_all.csv',index=False)
print(summary[(summary['group']=='all')&(summary.horizon==5)].to_string(index=False))
