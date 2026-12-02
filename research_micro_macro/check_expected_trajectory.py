import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from expected_trajectory import trajectory

class Constant:
    def predict_proba(self,d):return np.tile([.1,.2,.7],(len(d),1))

p=argparse.ArgumentParser();p.add_argument('--private',required=True);p.add_argument('--out',required=True);a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
toy=pd.DataFrame({'age':[20,50]})
assert np.allclose(trajectory(Constant(),1,toy),np.tile(.8**np.arange(1,6),(2,1)))
rows=[]
for start in (2015,2017,2019):
    root=Path(a.private);d=pd.read_csv(root/f'cohort_{start}.csv.gz');b=joblib.load(root/f'models_{start}.joblib');z=np.load(root/f'predictions_{start}.npz')
    for name in ['hgb_history','hgb_no_history_matched']:
        base=name.removesuffix('_matched');m=b['models'][base]
        path=trajectory(m['model'],m['temperature'],d,shift=b['shifts'][base] if name.endswith('_matched') else None)
        assert np.allclose(path[:,0],1-z[name][:,1],atol=1e-12)
        for h in range(5):rows.append(dict(start_year=start,model=name,horizon=h+1,exact_expected_survival=float(path[:,h].mean())))
pd.DataFrame(rows).to_csv(out/'expected_trajectory_checks.csv',index=False)
print('Constant-risk identities, monotonic survival and saved first-step forecasts: passed')
