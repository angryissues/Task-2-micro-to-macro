"""Paired first-exit rollout; frozen baseline covariates, no future records."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from group_bounds_raw import groups

p=argparse.ArgumentParser();p.add_argument('--private',required=True);p.add_argument('--out',required=True)
p.add_argument('--bounds');p.add_argument('--update-rules');p.add_argument('--core-only',action='store_true')
a=p.parse_args();private=Path(a.private);out=Path(a.out)
out.mkdir(parents=True,exist_ok=True)
bound_path=out/'raw_trajectory_support.csv'
if not bound_path.exists():bound_path=out.parent/'raw_trajectory_support.csv'
bounds=pd.read_csv(a.bounds or out/'raw_group_bounds.csv');records=[]
bound_lookup={(r.start_year,r.horizon,r.group):r for r in bounds.itertuples()}
updates=pd.read_csv(a.update_rules) if a.update_rules else None
names=['hgb_history','hgb_no_history','hgb_no_history_matched','logistic_history','logistic_history_matched','train_frequency','train_frequency_matched','collapse_0.0','collapse_0.5','collapse_1.0','shuffle','bias_age','bias_sex','bias_education','bias_wage']
if a.core_only:names=['hgb_history','hgb_no_history_matched','collapse_0.0','collapse_1.0','logistic_history_matched']
def scaled(q,t):
    q=np.clip(q,1e-12,1)**(1/t);return q/q.sum(axis=1,keepdims=True)
for start in (2015,2017,2019):
    origin=pd.read_csv(private/f'cohort_{start}.csv.gz');bundle=joblib.load(private/f'models_{start}.joblib');n=len(origin)
    saved=np.load(private/f'predictions_{start}.npz')
    lo,hi=bundle['wage_cutoffs'];positive=origin.j10.where(origin.j10>0)
    masks=groups(origin,lo,hi)
    axes={'age':np.where(origin.age<35,1,np.where(origin.age>=50,-1,0)),'sex':np.where(origin.h5==2,1,np.where(origin.h5==1,-1,0)),'education':np.where(origin.educ<21,1,np.where(origin.educ>=21,-1,0)),'wage':np.where(positive<=lo,1,np.where(positive>hi,-1,0))}
    for rep in range(40):
        U=np.random.default_rng(1000+rep).random((5,n))
        for name in names:
            d=origin.copy();alive=np.ones(n,bool);rng_shuffle=np.random.default_rng(100000+rep)
            for step in range(1,6):
                idx=np.flatnonzero(alive)
                if len(idx):
                    current=d.iloc[idx].copy()
                    base=name.removesuffix('_matched')
                    model_name=base if base in bundle['models'] else 'hgb_history'
                    m=bundle['models'][model_name]
                    q=scaled(m['model'].predict_proba(current),m['temperature'])
                    if name.startswith('train_frequency'):q=np.tile(bundle['frequency'],(len(idx),1))
                    if name.startswith('collapse'):
                        lam=float(name.split('_')[1]);q=bundle['reference_mean']+lam*(q-bundle['reference_mean'])
                    if name=='shuffle':q=q[rng_shuffle.permutation(len(idx))]
                    if name.startswith('bias_'):
                        axis=axes[name[5:]][idx];q[:,1]*=np.where(axis==1,1.5,np.where(axis==-1,1/1.5,1));q/=q.sum(axis=1,keepdims=True)
                    shift_key=base if name.endswith('_matched') else name
                    if (name.endswith('_matched') or name.startswith('bias_')) and shift_key in bundle['shifts']:
                        q=np.clip(q,1e-12,1)*np.exp(bundle['shifts'][shift_key]);q/=q.sum(axis=1,keepdims=True)
                    assert np.isfinite(q).all() and np.allclose(q.sum(axis=1),1)
                    if step==1 and name!='shuffle':
                        assert np.allclose(q,saved[name],atol=1e-12),name
                    yi=(U[step-1,idx,None]>q.cumsum(axis=1)).sum(axis=1).clip(max=2)
                    states=bundle['classes'][yi]
                    alive[idx[states=='no_job']]=False
                    # Future history comes only from simulated states.
                    d.loc[idx,'previous_state']=current.current_status.to_numpy()
                    d.loc[idx,'history_available']=True
                    d.loc[idx,'current_status']=states
                    d.loc[idx,'age']=current.age.to_numpy()+1
                    if updates is not None:
                        for state in ('working','leave'):
                            rule=updates[(updates.start_year==start)&(updates.destination==state)].iloc[0]
                            assert rule.last_target_year<=start-2
                            selected=idx[states==state]
                            # Preserve unknown covariates; never insert future respondent values.
                            d.loc[selected,'log_wage']=(d.loc[selected,'log_wage']+rule.log_wage_delta).clip(lower=0)
                            d.loc[selected,'j10']=np.expm1(d.loc[selected,'log_wage'])
                            d.loc[selected,'j8']=(d.loc[selected,'j8']+rule.hours_delta).clip(lower=0,upper=744)
                for label,mask in masks.items():
                    if not mask.any():continue
                    b=bound_lookup[(start,step,label)]
                    survival=float(alive[mask].mean())
                    records.append(dict(start_year=start,rep=rep,model=name,horizon=step,group=label,n=int(mask.sum()),survival=survival,observed_lower=b.observed_lower,observed_upper=b.observed_upper,distance_to_bounds=max(b.observed_lower-survival,0,survival-b.observed_upper)))
        if rep%10==0:print(f'start={start} repetition={rep}',flush=True)
r=pd.DataFrame(records)
ref=r[r.model=='hgb_history'].set_index(['start_year','rep','horizon','group']).survival
r['paired_drift']=[v-ref.loc[(s,k,h,g)] for s,k,h,g,v in zip(r.start_year,r.rep,r.horizon,r.group,r.survival)]
assert r.loc[r.model=='collapse_1.0','paired_drift'].abs().max()<1e-12
r.to_csv(out/'raw_rollout_repetitions.csv',index=False)
summary=r.groupby(['start_year','model','horizon','group']).agg(survival=('survival','mean'),mc_lower=('survival',lambda x:x.quantile(.025)),mc_upper=('survival',lambda x:x.quantile(.975)),paired_drift=('paired_drift','mean'),observed_lower=('observed_lower','first'),observed_upper=('observed_upper','first'),outside_fraction=('distance_to_bounds',lambda x:(x>0).mean())).reset_index()
summary['distance_of_mean_to_bounds']=np.maximum.reduce([summary.observed_lower-summary.survival,np.zeros(len(summary)),summary.survival-summary.observed_upper])
summary.to_csv(out/'raw_rollout_summary.csv',index=False)
print(summary[(summary.group=='all')&(summary.horizon==5)&summary.model.isin(['hgb_history','hgb_no_history_matched','collapse_0.0','shuffle'])].to_string(index=False))
