"""Exploratory temporal pilot conditional on unverified A2 definitions."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import log_loss, roc_auc_score

p = argparse.ArgumentParser()
p.add_argument('--data', required=True)
p.add_argument('--out', required=True)
a = p.parse_args()
d = pd.read_csv(a.data).sort_values(['panel_id', 'year'])
g = d.groupby('panel_id')
adjacent = d.year.sub(g.year.shift()).eq(1)
# Only a transition ending at the current observation may enter the predictor.
d['observed_previous_transition'] = g.target.shift().map({'same_job': 0., 'different_job': 1., 'no_job': 2.}).where(adjacent)
base = ['age', 'sex', 'education', 'region', 'settlement', 'marital', 'occupation', 'wage', 'hours']
history = ['observed_previous_transition']
classes = np.array(['different_job', 'no_job', 'same_job'])
records = []
comparisons = []
group_records = []
shuffle_records = []
group_intervals = []
splits = []
for start in (2015, 2017, 2019):
    train = d[d.target_year <= start - 2].copy()
    cal = d[d.target_year.isin([start - 1, start])].copy()
    test = d[d.year == start].copy()
    assert train.target_year.max() < cal.target_year.min()
    assert cal.target_year.max() <= test.year.min()
    splits.append(dict(start=start, train=len(train), calibration=len(cal), test=len(test)))
    predictions = {}
    frequencies = train.target.value_counts(normalize=True).reindex(classes).to_numpy()
    predictions['training_frequency_baseline'] = np.tile(frequencies, (len(test),1))
    for name, features in [('without_history', base), ('with_observed_history', base + history)]:
        def x(frame):
            result = frame[features].copy()
            result['wage'] = np.log1p(result.wage.clip(lower=0))
            return result
        model = make_pipeline(SimpleImputer(strategy='median', add_indicator=True), HistGradientBoostingClassifier(max_iter=100, learning_rate=.05, l2_regularization=1, random_state=42))
        model.fit(x(train), train.target)
        assert np.array_equal(model.classes_, classes)
        cp = model.predict_proba(x(cal))
        temperatures = np.linspace(.5, 3, 51)
        def scale(q, t):
            q = np.clip(q, 1e-12, 1) ** (1 / t)
            return q / q.sum(axis=1, keepdims=True)
        t = min(temperatures, key=lambda t: log_loss(cal.target, scale(cp, t), labels=classes))
        predictions[name] = scale(model.predict_proba(x(test)), t)
    reference = predictions['with_observed_history']
    # Match all three class means using predictions only, never evaluation labels.
    raw = np.clip(predictions['without_history'], 1e-12, 1)
    shift = np.zeros(3)
    for _ in range(200):
        q = raw * np.exp(shift)
        q /= q.sum(axis=1, keepdims=True)
        shift += np.log(reference.mean(axis=0) / q.mean(axis=0))
    matched = raw * np.exp(shift)
    matched /= matched.sum(axis=1, keepdims=True)
    assert np.max(np.abs(matched.mean(axis=0) - reference.mean(axis=0))) < 1e-8
    predictions['without_history_matched'] = matched
    predictions['collapse'] = np.tile(reference.mean(axis=0), (len(test), 1))
    predictions['shuffle'] = reference[np.random.default_rng(42).permutation(len(test))]
    y = (test.target.to_numpy()[:, None] == classes).astype(float)
    reference_loss = ((reference-y)**2).sum(axis=1)
    groups = {'all': np.ones(len(test), dtype=bool)}
    for label, mask in [('age_under35',test.age<35),('age35_49',test.age.between(35,49)),('age50plus',test.age>=50),('sex1',test.sex==1),('sex2',test.sex==2)]:
        groups[label] = mask.to_numpy()
    # Distribution-relative wages avoid comparing nominal amounts across years.
    valid_wage = test.wage.where(test.wage > 0)
    quantiles = valid_wage.quantile([1/3,2/3]).to_numpy()
    groups['wage_low'] = (valid_wage <= quantiles[0]).to_numpy()
    groups['wage_middle'] = ((valid_wage > quantiles[0]) & (valid_wage <= quantiles[1])).to_numpy()
    groups['wage_high'] = (valid_wage > quantiles[1]).to_numpy()
    groups['wage_missing_nonpositive'] = valid_wage.isna().to_numpy()
    assert test.panel_id.is_unique
    for name, q in predictions.items():
        records.append(dict(start_year=start, model=name, n=len(test), brier=float(((q-y)**2).sum(axis=1).mean()), log_loss=float(log_loss(test.target, q, labels=classes)), predicted_no_job=float(q[:,1].mean()), observed_no_job=float(y[:,1].mean()), risk_sd=float(q[:,1].std()), auc_no_job=float(roc_auc_score(y[:,1],q[:,1])), auc_different_job=float(roc_auc_score(y[:,0],q[:,0]))))
        delta = ((q-y)**2).sum(axis=1) - reference_loss
        rng = np.random.default_rng(2026)
        boot = [delta[rng.integers(0,len(test),len(test))].mean() for _ in range(1000)]
        comparisons.append(dict(start_year=start, model=name, brier_delta=float(delta.mean()), lower=float(np.quantile(boot,.025)), upper=float(np.quantile(boot,.975))))
        for label, mask in groups.items():
            if not mask.any():
                continue
            group_records.append(dict(start_year=start, model=name, group=label, n=int(mask.sum()), brier=float(((q[mask]-y[mask])**2).sum(axis=1).mean()), predicted_no_job=float(q[mask,1].mean()), observed_no_job=float(y[mask,1].mean())))
            local_delta = delta[mask]
            calibration = q[mask,1] - y[mask,1]
            rng_group = np.random.default_rng(2026)
            stats = np.array([(local_delta[idx].mean(), calibration[idx].mean()) for idx in (rng_group.integers(0, mask.sum(), mask.sum()) for _ in range(1000))])
            group_intervals.append(dict(start_year=start, model=name, group=label, n=int(mask.sum()), brier_delta=float(local_delta.mean()), delta_lower=float(np.quantile(stats[:,0],.025)), delta_upper=float(np.quantile(stats[:,0],.975)), calibration_gap=float(calibration.mean()), gap_lower=float(np.quantile(stats[:,1],.025)), gap_upper=float(np.quantile(stats[:,1],.975))))
    for seed in range(100):
        q = reference[np.random.default_rng(seed).permutation(len(test))]
        shuffle_records.append(dict(start_year=start, seed=seed, brier_delta=float((((q-y)**2).sum(axis=1)-reference_loss).mean())))
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame(records).to_csv(out/'pilot_one_step.csv', index=False)
pd.DataFrame(comparisons).to_csv(out/'pilot_paired_intervals.csv', index=False)
pd.DataFrame(group_records).to_csv(out/'pilot_groups.csv', index=False)
pd.DataFrame(shuffle_records).to_csv(out/'pilot_shuffle_repeats.csv', index=False)
pd.DataFrame(group_intervals).to_csv(out/'pilot_group_intervals.csv', index=False)
(out/'pilot_metadata.json').write_text(json.dumps(dict(status='EXPLORATORY: A2 target and linkage provenance unresolved; not confirmation; no multi-step conclusions', splits=splits, features=base, history=history, excluded_unverified=['prior_job_change','tenure','history_years','wage_change','occupation_changed'], data_sha256=hashlib.sha256(Path(a.data).read_bytes()).hexdigest()), indent=2))
print(pd.DataFrame(records).to_string(index=False))
print(pd.DataFrame(comparisons).to_string(index=False))
