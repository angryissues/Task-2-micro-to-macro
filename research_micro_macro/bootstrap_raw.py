"""Person-cluster bootstrap with refitting; fixed protocol temporal splits."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from expected_trajectory import trajectory
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss

p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--reps',type=int,default=100);p.add_argument('--start',type=int,default=0);p.add_argument('--end',type=int);p.add_argument('--multiyear',action='store_true')
a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
d=pd.read_csv(a.data).sort_values(['idind','year'])
def truth(s):return s.astype(str).str.upper().eq('TRUE')
d['history_available']=truth(d.history_available)
d['previous_state']=d.previous_state.where(d.history_available,'missing').replace({'parental_leave':'leave','paid_leave':'leave','unpaid_leave':'leave'})
for old,new in [('state','current_status'),('next_state','next_status')]:d[new]=d[old].replace({'parental_leave':'leave','paid_leave':'leave','unpaid_leave':'leave'})
d['log_wage']=np.log1p(d.j10.clip(lower=0));d['target_year']=d.year+1
ok=truth(d.adjacent)&~truth(d.age_anomaly)&~truth(d.next_age_anomaly)&d.age.between(18,100)&d.current_status.isin(['working','leave'])&d.next_status.isin(['leave','no_job','working'])
classes=np.array(['leave','no_job','working']);ids=d.idind.unique()
splits={s:(d[ok&(d.target_year<=s-2)],d[ok&d.target_year.isin([s-1,s])],d[truth(d.eligible_origin)&(d.year==s)]) for s in (2015,2017,2019)}
def build(history):
    cats=['h5','educ','current_status']+(['previous_state','history_available'] if history else [])
    prep=ColumnTransformer([('num',make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler()),['age','log_wage','j8']),('cat',make_pipeline(SimpleImputer(strategy='most_frequent'),OneHotEncoder(handle_unknown='ignore',sparse_output=False)),cats)])
    return make_pipeline(prep,HistGradientBoostingClassifier(max_iter=100,learning_rate=.05,l2_regularization=1,random_state=42))
def scale(q,t):
    q=np.clip(q,1e-12,1)**(1/t);return q/q.sum(axis=1,keepdims=True)
def match(raw,target,return_shift=False):
    raw=np.clip(raw,1e-12,1);b=np.zeros(3)
    for _ in range(400):
        q=raw*np.exp(b);q/=q.sum(axis=1,keepdims=True);b+=np.log(target/q.mean(axis=0))
    q=raw*np.exp(b);q/=q.sum(axis=1,keepdims=True)
    assert np.max(abs(q.mean(axis=0)-target))<1e-8
    return (q,b) if return_shift else q
for rep in range(a.start,min(a.end or a.reps,a.reps)):
    dest=out/f'refit_{rep:03d}.csv'
    if dest.exists():continue
    counts=pd.Series(np.random.default_rng(7000+rep).choice(ids,len(ids),replace=True)).value_counts()
    def resample(frame):
        multiplicity=frame.idind.map(counts).fillna(0).astype(int).to_numpy()
        return frame.iloc[np.repeat(np.arange(len(frame)),multiplicity)].copy()
    records=[]
    for start,(tr0,cal0,test0) in splits.items():
        tr,cal,test=map(resample,(tr0,cal0,test0));qmap={};models={}
        assert set(tr.next_status)==set(classes)
        for name,history in [('history',True),('no_history',False)]:
            m=build(history);m.fit(tr,tr.next_status);cp=m.predict_proba(cal)
            t=min(np.linspace(.5,3,51),key=lambda t:log_loss(cal.next_status,scale(cp,t),labels=classes))
            qmap[name]=scale(m.predict_proba(test),t)
            models[name]=(m,t)
        ref=qmap['history'];qmap['no_history_matched'],shift=match(qmap['no_history'],ref.mean(axis=0),return_shift=True)
        qmap['collapse']=np.tile(ref.mean(axis=0),(len(test),1))
        known=truth(test.adjacent)&~truth(test.next_age_anomaly)&test.next_status.isin(classes)
        y=(test.loc[known,'next_status'].to_numpy()[:,None]==classes).astype(float)
        base=((ref[known]-y)**2).sum(axis=1)
        for name,q in qmap.items():
            loss=((q[known]-y)**2).sum(axis=1)
            records.append(dict(rep=rep,start_year=start,model=name,n_train=len(tr),n_calibration=len(cal),n_cohort=len(test),n_known=int(known.sum()),brier=float(loss.mean()),delta=float((loss-base).mean()),predicted_no_job=float(q[:,1].mean())))
        if a.multiyear:
            paths={'history':trajectory(*models['history'],test),'no_history_matched':trajectory(*models['no_history'],test,shift=shift),'collapse':np.tile((1-ref[:,1].mean())**np.arange(1,6),(len(test),1))}
            baseline=paths['history']
            masks={'all':np.ones(len(test),bool),'age_under35':(test.age<35).to_numpy(),'age50plus':(test.age>=50).to_numpy(),'male':(test.h5==1).to_numpy(),'female':(test.h5==2).to_numpy(),'degree':(test.educ>=21).to_numpy(),'no_degree':(test.educ<21).to_numpy()}
            for name,path in paths.items():
                for group,mask in masks.items():
                    if not mask.any():continue
                    for h in range(5):records.append(dict(rep=rep,start_year=start,model=name,group=group,horizon=h+1,n_cohort=int(mask.sum()),survival=float(path[mask,h].mean()),trajectory_delta=float((path[mask,h]-baseline[mask,h]).mean())))
    pd.DataFrame(records).to_csv(dest,index=False)
    print(f'completed_refit={rep+1}/{a.reps}',flush=True)
if a.end is not None:
    raise SystemExit(0)
files=[out/f'refit_{i:03d}.csv' for i in range(a.reps)]
assert all(f.exists() for f in files)
r=pd.concat([pd.read_csv(f) for f in files]);r.to_csv(out/'refit_all.csv',index=False)
s=r.groupby(['start_year','model']).agg(reps=('rep','nunique'),median_delta=('delta','median'),lower=('delta',lambda x:x.quantile(.025)),upper=('delta',lambda x:x.quantile(.975)),positive_fraction=('delta',lambda x:(x>0).mean())).reset_index()
s.to_csv(out/'refit_summary.csv',index=False);print(s.to_string(index=False))
if a.multiyear:
    r[r.horizon.notna()].groupby(['start_year','model','group','horizon']).agg(reps=('rep','nunique'),median=('trajectory_delta','median'),lower=('trajectory_delta',lambda x:x.quantile(.025)),upper=('trajectory_delta',lambda x:x.quantile(.975))).reset_index().to_csv(out/'trajectory_refit_summary.csv',index=False)
