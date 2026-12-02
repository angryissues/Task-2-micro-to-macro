"""Select which exact cumulative event counts to request before seeing them."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from aggregate_information import admissible_times, bounds
from validate_aggregate_information import load_cohort, matched_masks


def compressed_costs(cost, allowed, years):
    # Selected cumulative counts determine event counts between consecutive selected years.
    groups = np.split(np.arange(cost.shape[1]), years)
    low = np.column_stack([np.where(allowed[:, g], cost[:, g], np.inf).min(1) for g in groups])
    high = np.column_stack([np.where(allowed[:, g], cost[:, g], -np.inf).max(1) for g in groups])
    return low, high


def worst_width(low, high):
    """Max difference over two completions that give identical requested counts."""
    n, bins = low.shape
    if bins == 1:
        return (high - low).mean()
    person, interval = np.where(np.isfinite(low))
    source = np.r_[person, n + interval]
    dest = np.r_[n + interval, n + bins + person]
    edge = np.arange(len(source))
    matrix = coo_matrix((np.r_[np.ones(len(edge)), -np.ones(len(edge))],
                         (np.r_[source, dest], np.r_[edge, edge])),
                        shape=(2 * n + bins, len(edge))).tocsc()
    rhs = np.r_[np.ones(n), np.zeros(bins), -np.ones(n)]
    objective = np.r_[-high[person, interval], low[person, interval]]
    fit = linprog(objective, A_eq=matrix, b_eq=rhs, bounds=(0, 1), method='highs-ds')
    if not fit.success:
        raise RuntimeError(fit.message)
    assignment = np.rint(fit.x)
    assert np.allclose(fit.x, assignment, atol=1e-7, rtol=0)
    assert np.array_equal(matrix @ assignment, rhs)
    return max(0., -objective @ assignment / n)


def revealed_bounds(low, high, true_time, years):
    bins = np.searchsorted(years, true_time, side='right')
    counts = np.bincount(bins, minlength=low.shape[1])
    allowed = np.isfinite(low)
    lo = bounds(low, allowed, counts)[0]
    hi = bounds(high, allowed, counts)[1]
    return np.array([lo, hi])


def self_check():
    # This example also shows why two individually insufficient counts can be sufficient together.
    cost = np.array([[-.06, .14, -.06]])
    allowed = np.ones_like(cost, dtype=bool)
    truth = np.array([1])
    for years in ((), (1,), (2,), (1, 2)):
        low, high = compressed_costs(cost, allowed, years)
        lo, hi = revealed_bounds(low, high, truth, years)
        assert np.isclose(worst_width(low, high), 0.2 if len(years) < 2 else 0)
        assert np.isclose(lo, -.06 if len(years) < 2 else .14)
        assert np.isclose(hi, .14)
    # Exhaust both event assignments and compare the worst conditional width across count values.
    cost = np.array([[.1, -.8, -.1], [.4, .2, -.9], [.1, .4, .5]])
    allowed = np.array([[True, False, True], [True, True, True], [False, True, True]])
    import itertools
    for years in ((1,), (2,), (1, 2)):
        low, high = compressed_costs(cost, allowed, years)
        worlds = {}
        for t in itertools.product(*map(np.flatnonzero, allowed)):
            key = tuple(np.bincount(np.searchsorted(years, t, side='right'), minlength=len(years) + 1))
            worlds.setdefault(key, []).append(cost[np.arange(len(t)), t].mean())
        assert np.isclose(worst_width(low, high), max(max(v) - min(v) for v in worlds.values()))


def evaluate(start, states, cost, ages):
    complete = (states >= 0).all(axis=1)
    paths, costs, groups = states[complete], cost[complete], ages[complete]
    true_time = np.argmax(np.column_stack([paths == 1, np.ones(len(paths), dtype=bool)]), axis=1)
    truth = costs[np.arange(len(paths)), true_time].mean()
    overall = [np.ones(len(paths), dtype=bool)]
    by_age = [groups == age for age in range(3)]
    rows = []
    for seed in range(80, 88):
        random, tilted = matched_masks(states, ages, np.random.default_rng(seed))
        for regime, mask in [('random_pattern', random), ('status_dependent', tilted)]:
            allowed = admissible_times(np.where(mask, -1, paths))
            assert allowed[np.arange(len(paths)), true_time].all()
            lo, hi = bounds(costs, allowed)
            rows.append(dict(start=start, seed=seed, regime=regime, family='none', years='none',
                             fields=0, worst_width=hi-lo, lower=lo, upper=hi, full_delta=truth))
            for family, partition in [('overall', overall), ('age', by_age)]:
                for size in range(1, 4):
                    for years in combinations((1, 2, 3), size):
                        width = 0.
                        limits = np.zeros(2)
                        for group in partition:
                            low, high = compressed_costs(costs[group], allowed[group], years)
                            width += group.mean() * worst_width(low, high)
                            limits += group.mean() * revealed_bounds(low, high, true_time[group], years)
                        assert limits[0] <= truth + 1e-9 and limits[1] >= truth - 1e-9
                        assert limits[1] - limits[0] <= width + 1e-9 <= hi-lo + 2e-9
                        rows.append(dict(start=start, seed=seed, regime=regime, family=family,
                                         years='+'.join(map(str, years)), fields=size * len(partition),
                                         worst_width=width, lower=limits[0], upper=limits[1], full_delta=truth))
        print(f'{start}, mask pair {seed - 79}/8', flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--panel', required=True, type=Path)
    parser.add_argument('--models', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    self_check()
    panel = pd.read_csv(args.panel, usecols=['idind', 'year', 'state', 'age_anomaly'])
    known = panel.state.isin(['working', 'parental_leave', 'paid_leave', 'unpaid_leave', 'no_job'])
    known &= ~panel.age_anomaly.astype(str).str.upper().eq('TRUE')
    outcomes = (panel[known].set_index(['idind', 'year']).state == 'no_job').astype(int)
    mask_key = ['start', 'seed', 'regime']
    rows = []
    for start in (2021, 2022):
        rows.extend(evaluate(start, *load_cohort(args.models, start, outcomes)))
    result = pd.DataFrame(rows)
    result['confirmed'] = (result.lower > 1e-10) | (result.upper < -1e-10)
    # This tie-break and ranking use only model/partial-history quantities.
    ranking = result.sort_values(['worst_width', 'fields', 'family', 'years'])
    selections = []
    for budget in (1, 2, 3, 6, 9):
        first = ranking[ranking.fields <= budget].drop_duplicates(mask_key).copy()
        first['budget'] = budget
        selections.append(first)
    args.out.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out / 'plans.csv', index=False)
    pd.concat(selections).to_csv(args.out / 'before_reveal.csv', index=False)


if __name__ == '__main__':
    main()
