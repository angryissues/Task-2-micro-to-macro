"""Compare aggregate summaries under matched missingness patterns."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from aggregate_information import admissible_times, bounds, check_tolerance, minimum_with_tolerance
from expected_trajectory import trajectory


def load_cohort(root, start, outcomes):
    origin = pd.read_csv(root / f'cohort_{start}.csv.gz')
    bundle = joblib.load(root / f'models_{start}.joblib')
    states = np.column_stack([
        outcomes.reindex(pd.MultiIndex.from_arrays([origin.idind, np.full(len(origin), start + h)]))
        .fillna(-1).to_numpy(dtype=int) for h in range(1, 4)
    ])
    predictions = []
    with np.load(root / f'predictions_{start}.npz') as saved:
        assert np.array_equal(saved['idind'], origin.idind)
        for name in ('hgb_history', 'hgb_no_history'):
            shift = bundle['shifts'][name] if name == 'hgb_no_history' else None
            model = bundle['models'][name]
            risk = 1 - trajectory(model['model'], model['temperature'], origin, shift, horizons=3)
            saved_name = name if shift is None else name + '_matched'
            assert np.allclose(risk[:, 0], saved[saved_name][:, 1], atol=1e-12, rtol=0)
            predictions.append(risk)
        assert np.allclose(saved['hgb_history'].mean(0), saved['hgb_no_history_matched'].mean(0),
                           atol=1e-8, rtol=0)
    history, no_history = predictions
    labels = np.arange(3)[None, :] >= np.arange(4)[:, None]
    costs = ((no_history[:, None, :] - labels)**2 - (history[:, None, :] - labels)**2).mean(axis=2)
    return states, costs, np.digitize(origin.age.to_numpy(), [35, 50])


def matched_masks(states, ages, rng):
    complete = (states >= 0).all(axis=1)
    natural = states < 0
    random = np.zeros_like(natural[complete])
    tilted = random.copy()
    events = states[complete] == 1
    for group in range(3):
        pool = natural[ages == group]
        group_ids = np.flatnonzero(ages[complete] == group)
        random[group_ids] = pool[rng.integers(len(pool), size=len(group_ids))]
        tilted[group_ids] = random[group_ids]
        for _ in range(16):
            order = rng.permutation(group_ids)
            left, right = order[:2 * (len(order) // 2)].reshape(-1, 2).T
            delta = ((tilted[right].astype(int) - tilted[left]) *
                     (events[left].astype(int) - events[right])).sum(axis=1)
            accept = rng.random(len(left)) < np.minimum(1, 4.0**delta)
            left, right = left[accept], right[accept]
            tilted[left], tilted[right] = tilted[right].copy(), tilted[left].copy()
        bit = 2**np.arange(states.shape[1])
        assert np.array_equal(np.bincount(random[group_ids] @ bit, minlength=8),
                              np.bincount(tilted[group_ids] @ bit, minlength=8))
    return random, tilted


def evaluate(start, states, cost, ages):
    complete = (states >= 0).all(axis=1)
    complete_states, complete_cost, complete_age = states[complete], cost[complete], ages[complete]
    n = len(complete_cost)
    groups = [complete_age == group for group in range(3)]
    true_time = np.argmax(np.column_stack([complete_states == 1, np.ones(n, dtype=bool)]), axis=1)
    reference = complete_cost[np.arange(n), true_time].mean()
    direction = 1 if reference >= 0 else -1
    oriented = direction * complete_cost
    cumulative = np.cumsum(np.bincount(true_time, minlength=4))[:-1]
    group_counts = [np.cumsum(np.bincount(true_time[group], minlength=4))[:-1] for group in groups]
    lo, hi = bounds(cost, admissible_times(states))
    rows = [dict(start=start, regime='natural', n=len(states), lower=lo, upper=hi,
                 confirmed=lo > 1e-10 or hi < -1e-10)]
    for seed in range(80, 88):
        random, tilted = matched_masks(states, ages, np.random.default_rng(seed))
        for regime, mask in [('random_pattern', random), ('status_dependent', tilted)]:
            allowed = admissible_times(np.where(mask, -1, complete_states))
            assert allowed[np.arange(n), true_time].all()
            lower, _ = bounds(oriented, allowed)
            common = dict(start=start, regime=regime, seed=seed, n=n, missing_cells=mask.mean(),
                          hidden_no_job=int((mask & (complete_states == 1)).sum()),
                          unresolved=(allowed.sum(axis=1) > 1).mean(), full_difference=reference,
                          direction=direction, no_summary_margin=lower)
            previous_global = previous_age = np.inf
            for half_pp in (0, 1, 2):
                overall = minimum_with_tolerance(oriented, allowed, cumulative, n * half_pp // 200)
                age = sum(minimum_with_tolerance(oriented[group], allowed[group], counts,
                                                 int(group.sum()) * half_pp // 200) * group.mean()
                          for group, counts in zip(groups, group_counts))
                assert lower - 1e-9 <= overall <= age + 1e-9 <= abs(reference) + 2e-9
                assert overall <= previous_global + 1e-9 and age <= previous_age + 1e-9
                previous_global, previous_age = overall, age
                rows.append(dict(common, tolerance_pp=half_pp / 2, global_margin=overall, age_margin=age,
                                 global_confirmed=overall > 1e-10, age_confirmed=age > 1e-10))
        print(f'{start}: finished mask pair {seed - 79}/8', flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--panel', required=True, type=Path)
    parser.add_argument('--models', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    check_tolerance()
    panel = pd.read_csv(args.panel, usecols=['idind', 'year', 'state', 'age_anomaly'])
    known = panel.state.isin(['working', 'parental_leave', 'paid_leave', 'unpaid_leave', 'no_job'])
    known &= ~panel.age_anomaly.astype(str).str.upper().eq('TRUE')
    outcomes = (panel[known].set_index(['idind', 'year']).state == 'no_job').astype(int)
    rows = []
    for start in (2021, 2022):
        rows.extend(evaluate(start, *load_cohort(args.models, start, outcomes)))
    pd.DataFrame(rows).to_csv(args.out, index=False)


if __name__ == '__main__':
    main()
