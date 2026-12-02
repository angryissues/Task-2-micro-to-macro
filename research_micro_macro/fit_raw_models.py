"""Protocol-v1 models on audited source panel; respondent outputs private."""
import argparse
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

p=argparse.ArgumentParser()
p.add_argument('--data',required=True);p.add_argument('--private',required=True);p.add_argument('--out',required=True)
p.add_argument('--keep-age-anomalies',action='store_true')
p.add_argument('--starts', nargs='+', type=int, default=[2015, 2017, 2019])
a=p.parse_args();private=Path(a.private);out=Path(a.out)
private.mkdir(parents=True,exist_ok=True);out.mkdir(parents=True,exist_ok=True)
d=pd.read_csv(a.data).sort_values(['idind','year'])
def truth(x): return x.astype(str).str.upper().eq('TRUE')
d['age_anomaly']=truth(d.age_anomaly);d['eligible_origin']=truth(d.eligible_origin)
d['history_available']=truth(d.history_available)
d['previous_state']=d.previous_state.where(d.history_available,'missing')
d['previous_state']=d.previous_state.replace({'parental_leave':'leave','paid_leave':'leave','unpaid_leave':'leave'})
d['next_status']=d.next_state.replace({'parental_leave':'leave','paid_leave':'leave','unpaid_leave':'leave'})
d['current_status']=d.state.replace({'parental_leave':'leave','paid_leave':'leave','unpaid_leave':'leave'})
d['target_year']=d.year+1
d['log_wage']=np.log1p(d.j10.clip(lower=0))
classes=np.array(['leave','no_job','working'])
trainable=truth(d.adjacent)&~d.age_anomaly&~truth(d.next_age_anomaly)&d.age.between(18,100)&d.current_status.isin(['working','leave'])&d.next_status.isin(classes)
numeric=['age','log_wage','j8'];categorical=['h5','educ','current_status']
if a.keep_age_anomalies:
    trainable=truth(d.adjacent)&d.age.between(18,100)&d.current_status.isin(['working','leave'])&d.next_status.isin(classes)
    d['eligible_origin']=d.state.eq('working')&d.age.between(18,100)
    numeric=numeric+['age_anomaly']
def build(kind,history,extra=False):
    cats=categorical+(['previous_state','history_available'] if history else [])
    nums=numeric+(['tenure_approx'] if extra else [])
    if extra: cats=cats+['previous_observed_transition']
    preprocessing=ColumnTransformer([('numbers',make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler()),nums),('categories',make_pipeline(SimpleImputer(strategy='most_frequent'),OneHotEncoder(handle_unknown='ignore',sparse_output=False)),cats)])
    estimator=LogisticRegression(C=1,max_iter=2000) if kind=='logistic' else HistGradientBoostingClassifier(max_iter=100,learning_rate=.05,l2_regularization=1,random_state=42)
    return make_pipeline(preprocessing,estimator)
def scale(q,t):
    q=np.clip(q,1e-12,1)**(1/t);return q/q.sum(axis=1,keepdims=True)
def match(q,target):
    raw=np.clip(q,1e-12,1);b=np.zeros(3)
    for _ in range(400):
        q=raw*np.exp(b);q/=q.sum(axis=1,keepdims=True);b+=np.log(target/q.mean(axis=0))
    q=raw*np.exp(b);q/=q.sum(axis=1,keepdims=True)
    assert np.max(np.abs(q.mean(axis=0)-target))<1e-8
    return q,b
records=[];fits=[];checks=[]
for start in a.starts:
    tr=d[trainable&(d.target_year<=start-2)].copy();cal=d[trainable&d.target_year.isin([start-1,start])].copy()
    test=d[d.eligible_origin&(d.year==start)].copy()
    assert test.idind.is_unique and tr.target_year.max()<cal.target_year.min() and cal.target_year.max()<=start
    qmap={};bundle={}
    for name,kind,history in [('hgb_history','hgb',True),('hgb_no_history','hgb',False),('logistic_history','logistic',True)]:
        m=build(kind,history);m.fit(tr,tr.next_status);assert np.array_equal(m.classes_,classes)
        temp=1.
        if kind=='hgb':
            cp=m.predict_proba(cal)
            temp=min(np.linspace(.5,3,51),key=lambda t:log_loss(cal.next_status,scale(cp,t),labels=classes))
        qmap[name]=scale(m.predict_proba(test),temp)
        bundle[name]={'model':m,'temperature':float(temp)}
        fits.append(dict(start=start,model=name,n_train=len(tr),n_calibration=len(cal),n_cohort=len(test),temperature=float(temp)))
    freq=tr.next_status.value_counts(normalize=True).reindex(classes).to_numpy()
    qmap['train_frequency']=np.tile(freq,(len(test),1))
    ref=qmap['hgb_history'];target=ref.mean(axis=0);shifts={}
    rich=build('hgb',True,extra=True);rich.fit(tr,tr.next_status)
    cp=rich.predict_proba(cal)
    temp=min(np.linspace(.5,3,51),key=lambda t:log_loss(cal.next_status,scale(cp,t),labels=classes))
    qmap['hgb_rich_history']=scale(rich.predict_proba(test),temp)
    bundle['hgb_rich_history']={'model':rich,'temperature':float(temp),'one_step_only':True}
    fits.append(dict(start=start,model='hgb_rich_history',n_train=len(tr),n_calibration=len(cal),n_cohort=len(test),temperature=float(temp)))
    for name in ['hgb_no_history','logistic_history','train_frequency']:
        qmap[name+'_matched'],shifts[name]=match(qmap[name],target)
    for lam in [0.,.5,1.]: qmap[f'collapse_{lam}']=target+lam*(ref-target)
    for seed in range(100):qmap[f'shuffle_{seed}']=ref[np.random.default_rng(seed).permutation(len(test))]
    valid=test.j10.where(test.j10>0);lo,hi=valid.quantile([1/3,2/3])
    group_axes={'age':np.where(test.age<35,1,np.where(test.age>=50,-1,0)), 'sex':np.where(test.h5==2,1,np.where(test.h5==1,-1,0)), 'education':np.where(test.educ<21,1,np.where(test.educ>=21,-1,0)), 'wage':np.where(valid<=lo,1,np.where(valid>hi,-1,0))}
    for name,axis in group_axes.items():
        q=ref.copy();q[:,1]*=np.where(axis==1,1.5,np.where(axis==-1,1/1.5,1));q/=q.sum(axis=1,keepdims=True)
        qmap['bias_'+name],shifts['bias_'+name]=match(q,target)
    known=test.next_status.isin(classes)&truth(test.adjacent)&~truth(test.next_age_anomaly)
    if a.keep_age_anomalies:known=test.next_status.isin(classes)&truth(test.adjacent)
    y=(test.loc[known,'next_status'].to_numpy()[:,None]==classes).astype(float)
    for name,q in qmap.items():
        assert np.isfinite(q).all() and np.allclose(q.sum(axis=1),1) and (q>=0).all()
        matched=name.endswith('_matched') or name.startswith(('collapse','shuffle','bias'))
        deviation=float(np.max(np.abs(q.mean(axis=0)-target)))
        if matched:assert deviation<1e-8
        records.append(dict(start_year=start,model=name,n_cohort=len(test),n_known=int(known.sum()),brier=float(((q[known]-y)**2).sum(axis=1).mean()),log_loss=float(log_loss(test.loc[known,'next_status'],q[known],labels=classes)),mean_leave=float(q[:,0].mean()),mean_no_job=float(q[:,1].mean()),mean_working=float(q[:,2].mean()),max_mean_deviation=deviation))
    assert np.array_equal(qmap['collapse_1.0'],ref) or np.allclose(qmap['collapse_1.0'],ref,atol=1e-15)
    checks.append(dict(start_year=start,variants=len(qmap),valid_probabilities=True,matched_means=True,unique_people=True))
    # Model-specific shifts are frozen for subsequent rollout.
    joblib.dump(dict(models=bundle,frequency=freq,shifts=shifts,reference_mean=target,wage_cutoffs=[lo,hi],classes=classes),private/f'models_{start}.joblib')
    np.savez_compressed(private/f'predictions_{start}.npz',idind=test.idind.to_numpy(),**qmap)
    test.to_csv(private/f'cohort_{start}.csv.gz',index=False)
pd.DataFrame(records).to_csv(out/'raw_model_metrics.csv',index=False)
pd.DataFrame(fits).to_csv(out/'raw_model_fits.csv',index=False)
(out/'raw_model_checks.json').write_text(json.dumps(checks,indent=2))
(out/'raw_model_manifest.json').write_text(json.dumps(dict(data_sha256=hashlib.sha256(Path(a.data).read_bytes()).hexdigest(),protocol_sha256=hashlib.sha256((Path(__file__).parent/'EXPERIMENT_PROTOCOL.md').read_bytes()).hexdigest(),status='exploratory; metrics conditional on observed outcomes; not population estimates'),indent=2))
print(pd.DataFrame(records).query('model in ["hgb_history","hgb_no_history","logistic_history","train_frequency","collapse_0.0"]' ).to_string(index=False))
