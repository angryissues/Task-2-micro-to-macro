"""Fixed-model conditional evaluation, group coverage, paired bootstrap."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,log_loss

p=argparse.ArgumentParser();p.add_argument('--private',required=True);p.add_argument('--out',required=True)
a=p.parse_args();private=Path(a.private);out=Path(a.out)
classes=np.array(['leave','no_job','working']);records=[];group_rows=[];intervals=[]
main=['hgb_history','hgb_no_history','hgb_no_history_matched','hgb_rich_history','logistic_history','logistic_history_matched','train_frequency','train_frequency_matched','collapse_0.0','collapse_0.5','bias_age','bias_sex','bias_education','bias_wage']
def truth(s):return s.astype(str).str.upper().eq('TRUE').to_numpy()
for start in (2015,2017,2019):
    d=pd.read_csv(private/f'cohort_{start}.csv.gz');z=np.load(private/f'predictions_{start}.npz')
    assert np.array_equal(d.idind.to_numpy(),z['idind']) and d.idind.is_unique
    known=d.next_status.isin(classes).to_numpy()&truth(d.adjacent)&~truth(d.next_age_anomaly)
    y=(d.loc[known,'next_status'].to_numpy()[:,None]==classes).astype(float)
    ref=z['hgb_history'];ref_loss=((ref[known]-y)**2).sum(axis=1)
    positive=d.j10.where(d.j10>0);lo,hi=positive.quantile([1/3,2/3])
    groups={'all':np.ones(len(d),bool),'age_under35':(d.age<35).to_numpy(),'age35_49':d.age.between(35,49).to_numpy(),'age50plus':(d.age>=50).to_numpy(),'male':(d.h5==1).to_numpy(),'female':(d.h5==2).to_numpy(),'education_no_degree':(d.educ<21).to_numpy(),'education_degree':(d.educ>=21).to_numpy(),'education_missing':d.educ.isna().to_numpy(),'wage_low':(positive<=lo).to_numpy(),'wage_middle':((positive>lo)&(positive<=hi)).to_numpy(),'wage_high':(positive>hi).to_numpy(),'wage_zero':(d.j10==0).to_numpy(),'wage_missing':d.j10.isna().to_numpy()}
    for name in main:
        q=z[name];loss=((q[known]-y)**2).sum(axis=1)
        for group,mask in groups.items():
            n=int(mask.sum());observed=mask&known;k=int(observed.sum())
            if not n:continue
            local=mask[known]
            row=dict(start_year=start,model=name,group=group,n=n,n_known=k,unknown_fraction=1-k/n)
            if k:
                yy=y[local];qq=q[observed];delta=loss[local]-ref_loss[local]
                gaps=qq[:,1]-yy[:,1]
                # Unique people within year => person bootstrap equals row bootstrap.
                rng=np.random.default_rng(2026);boot=np.array([(delta[idx].mean(),gaps[idx].mean()) for idx in (rng.integers(0,k,k) for _ in range(1000))])
                row.update(brier=float(loss[local].mean()),log_loss=float(log_loss(d.loc[observed,'next_status'],qq,labels=classes)),brier_delta=float(delta.mean()),delta_lower=float(np.quantile(boot[:,0],.025)),delta_upper=float(np.quantile(boot[:,0],.975)),gap_no_job=float(gaps.mean()),gap_lower=float(np.quantile(boot[:,1],.025)),gap_upper=float(np.quantile(boot[:,1],.975)),auc_no_job=float(roc_auc_score(yy[:,1],qq[:,1])) if len(np.unique(yy[:,1]))==2 else np.nan,predicted_no_job_all=float(q[mask,1].mean()),observed_no_job_known=float(yy[:,1].mean()))
                # Brier loss lies in [0,2]; unknown losses left unconstrained.
                row['full_brier_lower']=float(loss[local].sum()/n)
                row['full_brier_upper']=float((loss[local].sum()+2*(n-k))/n)
                for column,cls in enumerate(classes):
                    row['mean_gap_'+cls]=float((qq[:,column]-yy[:,column]).mean())
            group_rows.append(row)
            if group=='all':records.append(row)
    for seed in range(100):
        q=z[f'shuffle_{seed}'];delta=((q[known]-y)**2).sum(axis=1)-ref_loss
        intervals.append(dict(start_year=start,seed=seed,brier_delta=float(delta.mean())))
pd.DataFrame(records).to_csv(out/'raw_one_step_evaluation.csv',index=False)
pd.DataFrame(group_rows).to_csv(out/'raw_group_evaluation.csv',index=False)
pd.DataFrame(intervals).to_csv(out/'raw_shuffle_evaluation.csv',index=False)
e=pd.DataFrame(records)
print(e[e.model.isin(['hgb_history','hgb_no_history_matched','hgb_rich_history','collapse_0.0'])][['start_year','model','n_known','brier','auc_no_job','brier_delta','delta_lower','delta_upper']].to_string(index=False))
