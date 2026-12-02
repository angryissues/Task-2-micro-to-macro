"""Bounds for first annual no-job, retaining evidence after missing waves."""
import argparse
import itertools
from pathlib import Path
import numpy as np
import pandas as pd
from group_bounds_raw import groups

def classify(states):
    """1=known no event, 0=known event by horizon, -1=unresolved."""
    if 'no_job' in states:return 0
    if None in states:return -1
    return 1

def verify_small_paths():
    for length in range(1,6):
        for states in itertools.product(('working','no_job',None),repeat=length):
            unknown=[i for i,s in enumerate(states) if s is None]
            possibilities=[]
            for fill in itertools.product(('working','no_job'),repeat=len(unknown)):
                completed=list(states)
                for i,s in zip(unknown,fill):completed[i]=s
                possibilities.append(int('no_job' not in completed))
            status=classify(states)
            lo=int(status==1);hi=int(status!=0)
            assert (lo,hi)==(min(possibilities),max(possibilities))
    assert classify([None,'no_job'])==0
    assert classify([None,'working'])==-1

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--private',required=True);p.add_argument('--previous',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    verify_small_paths()
    panel=pd.read_csv(a.data);lookup={(r.idind,r.year):r for r in panel.itertuples()};records=[]
    for start in (2015,2017,2019):
        d=pd.read_csv(Path(a.private)/f'cohort_{start}.csv.gz');lo,hi=d.j10.where(d.j10>0).quantile([1/3,2/3]);masks=groups(d,lo,hi)
        statuses=[]
        for person in d.idind:
            path=[]
            for year in range(start+1,start+6):
                r=lookup.get((person,year))
                path.append(None if r is None or str(r.age_anomaly).upper()=='TRUE' or r.state=='unknown' else r.state)
            statuses.append([classify(path[:h]) for h in range(1,6)])
        statuses=np.array(statuses)
        for horizon in range(1,6):
            status=statuses[:,horizon-1]
            for label,mask in masks.items():
                n=int(mask.sum())
                if n:records.append(dict(start_year=start,horizon=horizon,group=label,n=n,observed_lower=float((status[mask]==1).mean()),observed_upper=float((status[mask]!=0).mean()),unknown_fraction=float((status[mask]==-1).mean())))
    result=pd.DataFrame(records);old=pd.read_csv(Path(a.previous)/'raw_group_bounds.csv')
    comp=result.merge(old,on=['start_year','horizon','group','n'],suffixes=('_new','_old'),validate='one_to_one')
    assert len(comp)==len(old)==len(result)
    assert np.allclose(comp.observed_lower_new,comp.observed_lower_old)
    assert (comp.observed_upper_new<=comp.observed_upper_old+1e-12).all()
    result.to_csv(out/'raw_group_bounds.csv',index=False);comp.to_csv(out/'bounds_refinement_comparison.csv',index=False)
    # Keep model trajectories fixed. Only the observed bounds are replaced.
    sim=pd.read_csv(Path(a.previous)/'raw_rollout_summary.csv').drop(columns=['observed_lower','observed_upper','outside_fraction','distance_of_mean_to_bounds'])
    sim=sim.merge(result,on=['start_year','horizon','group'],validate='many_to_one')
    sim['distance_of_mean_to_bounds']=np.maximum.reduce([sim.observed_lower-sim.survival,np.zeros(len(sim)),sim.survival-sim.observed_upper])
    sim.to_csv(out/'raw_rollout_summary.csv',index=False)
    reps=pd.read_csv(Path(a.previous)/'raw_rollout_repetitions.csv').drop(columns=['observed_lower','observed_upper','distance_to_bounds'])
    reps=reps.merge(result.drop(columns='n'),on=['start_year','horizon','group'],validate='many_to_one')
    reps['distance_to_bounds']=np.maximum.reduce([reps.observed_lower-reps.survival,np.zeros(len(reps)),reps.survival-reps.observed_upper])
    reps.to_csv(out/'raw_rollout_repetitions.csv',index=False)
    outside=reps.groupby(['start_year','model','horizon','group']).distance_to_bounds.agg(lambda x:(x>0).mean()).rename('outside_fraction').reset_index()
    sim=sim.merge(outside,on=['start_year','model','horizon','group'],validate='one_to_one');sim.to_csv(out/'raw_rollout_summary.csv',index=False)
    print(comp[(comp['group']=='all')&comp.horizon.isin([1,3,5])][['start_year','horizon','observed_lower_new','observed_upper_old','observed_upper_new','unknown_fraction_new']].to_string(index=False))
if __name__=='__main__':main()
