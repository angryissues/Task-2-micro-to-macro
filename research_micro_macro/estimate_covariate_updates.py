"""Illustrative median updates estimated strictly before each cohort start."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);a=p.parse_args()
d=pd.read_csv(a.data).sort_values(['idind','year']);g=d.groupby('idind')
d['next_wage']=g.j10.shift(-1);d['next_hours']=g.j8.shift(-1)
d['target_year']=d.year+1
d['destination']=d.next_state.replace({'parental_leave':'leave','paid_leave':'leave','unpaid_leave':'leave'})
d['dw']=np.log1p(d.next_wage.clip(lower=0))-np.log1p(d.j10.clip(lower=0));d['dh']=d.next_hours-d.j8
def truth(s):return s.astype(str).str.upper().eq('TRUE')
valid=truth(d.adjacent)&~truth(d.age_anomaly)&~truth(d.next_age_anomaly)&d.age.between(18,100)&d.state.isin(['working','parental_leave','paid_leave','unpaid_leave'])
rows=[]
for start in (2015,2017,2019):
    past=d[valid&(d.target_year<=start-2)]
    for state in ('working','leave'):
        sample=past[past.destination==state]
        assert len(sample)>30
        rows.append(dict(start_year=start,destination=state,n_wage=int(sample.dw.notna().sum()),n_hours=int(sample.dh.notna().sum()),log_wage_delta=float(sample.dw.median()),hours_delta=float(sample.dh.median()),last_target_year=int(sample.target_year.max())))
out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(rows).to_csv(out,index=False);print(pd.DataFrame(rows).to_string(index=False))
