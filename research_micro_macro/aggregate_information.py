"""Sharp finite-cohort bounds on a paired multiyear Brier difference."""
import argparse
import itertools
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from expected_trajectory import trajectory


def admissible_times(states):
    """States use -1 for unknown, 0 for no event, and 1 for no_job."""
    n, horizon = states.shape
    allowed = np.zeros((n, horizon + 1), dtype=bool)
    reachable = np.ones(n, dtype=bool)
    for year in range(horizon):
        allowed[:, year] = reachable & (states[:, year] != 0)
        reachable &= states[:, year] != 1
    allowed[:, horizon] = reachable
    return allowed


def bounds(cost, allowed, totals=None):
    if totals is None:
        return np.where(allowed, cost, np.inf).min(axis=1).mean(), np.where(allowed, cost, -np.inf).max(axis=1).mean()
    n, categories = cost.shape
    person, year = np.where(allowed)
    edges = np.arange(len(person))
    constraints = coo_matrix((np.ones(2 * len(edges)),
                              (np.r_[person, n + year], np.r_[edges, edges])),
                             shape=(n + categories, len(edges))).tocsc()
    rhs = np.r_[np.ones(n), totals]
    result = []
    for sign in (1, -1):
        fit = linprog(sign * cost[person, year], A_eq=constraints, b_eq=rhs,
                      bounds=(0, None), method='highs-ds')
        if not fit.success:
            raise ValueError(f'Aggregate totals incompatible with histories or solver failure: {fit.message}')
        assignment = np.rint(fit.x)
        assert np.allclose(assignment, fit.x, atol=1e-7, rtol=0)
        assert np.array_equal(constraints @ assignment, rhs)
        result.append(cost[person, year] @ assignment / n)
    return tuple(result)


def check_small_problem():
    states = np.array([[-1, 0, 1], [0, -1, 0], [-1, -1, -1]])
    allowed = admissible_times(states)
    assert [np.flatnonzero(a).tolist() for a in allowed] == [[0, 2], [1, 3], [0, 1, 2, 3]]
    cost = np.random.default_rng(42).normal(size=allowed.shape)
    totals = np.array([1, 0, 1, 1])
    feasible = [cost[np.arange(3), t].mean() for t in itertools.product(*map(np.flatnonzero, allowed))
                if np.array_equal(np.bincount(t, minlength=4), totals)]
    assert np.allclose(bounds(cost, allowed, totals), [min(feasible), max(feasible)])
    try:
        bounds(cost, allowed, [0, 3, 0, 0])
    except ValueError:
        pass
    else:
        raise AssertionError('Incompatible totals accepted')


def minimum_with_tolerance(cost, allowed, cumulative, tolerance):
    """Send one unit per person into the event-year chain; bound cumulative flows."""
    n, categories = cost.shape
    person, year = np.where(allowed)
    chain = np.arange(categories - 1)
    edges = np.arange(len(person) + len(chain))
    source = np.r_[person, n + chain]
    destination = np.r_[n + year, n + chain + 1]
    matrix = coo_matrix((np.r_[np.ones(len(edges)), -np.ones(len(edges))],
                         (np.r_[source, destination], np.r_[edges, edges])),
                        shape=(n + categories, len(edges))).tocsc()
    rhs = np.r_[np.ones(n), np.zeros(len(chain)), -n]
    limits = [(0, 1)] * len(person) + list(zip(np.maximum(cumulative - tolerance, 0),
                                               np.minimum(cumulative + tolerance, n)))
    objective = np.r_[cost[person, year], np.zeros(len(chain))]
    fit = linprog(objective, A_eq=matrix, b_eq=rhs, bounds=limits, method='highs-ds')
    if not fit.success:
        raise ValueError(fit.message)
    integer = np.rint(fit.x)
    assert np.allclose(fit.x, integer, atol=1e-7, rtol=0)
    assert np.array_equal(matrix @ integer, rhs)
    assert (np.abs(integer[len(person):] - cumulative) <= tolerance).all()
    return objective @ integer / n


def first_failure(cost, allowed, totals, threshold=1e-10):
    cumulative = np.cumsum(totals)[:-1]
    lower = minimum_with_tolerance(cost, allowed, cumulative, 0)
    if lower <= threshold:
        return 0, lower, lower
    left, right = 0, len(cost)
    if bounds(cost, allowed)[0] > threshold:
        return None, lower, np.nan
    while right - left > 1:
        middle = (left + right) // 2
        if minimum_with_tolerance(cost, allowed, cumulative, middle) > threshold:
            left = middle
        else:
            right = middle
    last_lower = minimum_with_tolerance(cost, allowed, cumulative, right - 1)
    failing_lower = minimum_with_tolerance(cost, allowed, cumulative, right)
    assert last_lower > threshold >= failing_lower
    return right, lower, failing_lower


def check_tolerance():
    allowed = admissible_times(np.array([[-1, 0, 1], [0, -1, 0], [-1, -1, -1]]))
    cost = np.random.default_rng(29).normal(size=allowed.shape)
    totals = np.array([1, 0, 1, 1])
    cumulative = np.cumsum(totals)[:-1]
    for tolerance in range(4):
        candidates = [cost[np.arange(3), t].mean() for t in itertools.product(*map(np.flatnonzero, allowed))
                      if (np.abs(np.cumsum(np.bincount(t, minlength=4))[:-1] - cumulative) <= tolerance).all()]
        assert np.isclose(minimum_with_tolerance(cost, allowed, cumulative, tolerance), min(candidates))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--panel', required=True, type=Path)
    parser.add_argument('--models', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--tolerance-out', type=Path)
    args = parser.parse_args()
    check_small_problem()
    if args.tolerance_out:
        check_tolerance()
    panel = pd.read_csv(args.panel, usecols=['idind', 'year', 'state', 'age_anomaly'])
    usable = panel.state.isin(['working', 'parental_leave', 'paid_leave', 'unpaid_leave', 'no_job'])
    usable &= ~panel.age_anomaly.astype(str).str.upper().eq('TRUE')
    outcomes = (panel[usable].set_index(['idind', 'year']).state == 'no_job').astype(int)
    horizon = 3
    rows = []
    tolerance_rows = []
    for start in (2015, 2017, 2019):
        origin = pd.read_csv(args.models / f'cohort_{start}.csv.gz')
        bundle = joblib.load(args.models / f'models_{start}.joblib')
        states = np.column_stack([outcomes.reindex(pd.MultiIndex.from_arrays(
            [origin.idind, np.full(len(origin), start + h)])).fillna(-1).to_numpy(dtype=int)
                                  for h in range(1, horizon + 1)])
        forecasts = []
        with np.load(args.models / f'predictions_{start}.npz') as saved:
            assert np.array_equal(saved['idind'], origin.idind)
            for name, shift in [('hgb_history', None), ('hgb_no_history', bundle['shifts']['hgb_no_history'])]:
                fit = bundle['models'][name]
                risk = 1 - trajectory(fit['model'], fit['temperature'], origin, shift, horizons=horizon)
                saved_name = name if shift is None else name + '_matched'
                assert np.allclose(risk[:, 0], saved[saved_name][:, 1], atol=1e-12)
                forecasts.append(risk)
        history, no_history = forecasts
        assert abs(history[:, 0].mean() - no_history[:, 0].mean()) < 1e-8
        # Candidate event at index k implies y_h=1 from k onward. k=H means no event by H.
        labels = np.arange(horizon)[None, :] >= np.arange(horizon + 1)[:, None]
        cost = ((no_history[:, None, :] - labels)**2 - (history[:, None, :] - labels)**2).mean(axis=2)
        natural = admissible_times(states)
        low, high = bounds(cost, natural)
        rows.append(dict(start=start, scenario='natural', seed=None, n=len(states),
                         unresolved=(natural.sum(axis=1) > 1).mean(), lower=low, upper=high))

        complete = (states >= 0).all(axis=1)
        true_time = np.argmax(np.column_stack([states[complete] == 1, np.ones(complete.sum(), dtype=bool)]), axis=1)
        truth = cost[complete][np.arange(complete.sum()), true_time].mean()
        totals = np.bincount(true_time, minlength=horizon + 1)
        for seed in (41, 42, 43):
            # Preserve the dependence across waves within real missingness patterns.
            rng = np.random.default_rng(seed)
            masked = states[complete].copy()
            missing = (states < 0)[rng.integers(len(states), size=len(masked))]
            masked[missing] = -1
            allowed = admissible_times(masked)
            assert allowed[np.arange(len(masked)), true_time].all()
            low, high = bounds(cost[complete], allowed)
            tight_low, tight_high = bounds(cost[complete], allowed, totals)
            assert low - 1e-9 <= tight_low <= truth + 1e-9
            assert truth - 1e-9 <= tight_high <= high + 1e-9
            age = origin.age.to_numpy()[complete]
            group_bounds = []
            for group in (age < 35, (age >= 35) & (age < 50), age >= 50):
                group_totals = np.bincount(true_time[group], minlength=horizon + 1)
                group_bounds.append(np.asarray(bounds(cost[complete][group], allowed[group], group_totals))
                                    * group.mean())
            age_low, age_high = np.sum(group_bounds, axis=0)
            assert tight_low - 1e-9 <= age_low <= truth + 1e-9
            assert truth - 1e-9 <= age_high <= tight_high + 1e-9
            rows.append(dict(start=start, scenario='masked', seed=seed, n=len(masked),
                             unresolved=(allowed.sum(axis=1) > 1).mean(), lower=low, upper=high,
                             aggregate_lower=tight_low, aggregate_upper=tight_high,
                             age_lower=age_low, age_upper=age_high, full_score_difference=truth))
            if args.tolerance_out:
                patterns, frequencies = np.unique(states < 0, axis=0, return_counts=True)
                # Double pattern weight for each hidden no_job state, conditional on the full path.
                weights = frequencies[None, :] * 2.0 ** ((states[complete] == 1) @ patterns.T.astype(int))
                cumulative_weights = np.cumsum(weights, axis=1)
                draw = np.random.default_rng(seed).random(len(masked)) * cumulative_weights[:, -1]
                selected = (draw[:, None] >= cumulative_weights).sum(axis=1)
                informative = np.where(patterns[selected], -1, states[complete])
                for regime, partial in [('random_pattern', masked), ('status_dependent', informative)]:
                    feasible = admissible_times(partial)
                    assert feasible[np.arange(len(masked)), true_time].all()
                    failure, exact, failing_lower = first_failure(cost[complete], feasible, totals)
                    if regime == 'random_pattern':
                        assert np.isclose(exact, tight_low, atol=1e-10)
                    assert exact <= truth + 1e-9
                    tolerance_rows.append(dict(start=start, seed=seed, regime=regime, n=len(partial),
                                               missing_cells=(partial < 0).mean(),
                                               unresolved=(feasible.sum(axis=1) > 1).mean(),
                                               exact_lower=exact, first_failing_count=failure,
                                               first_failing_pp=None if failure is None else 100 * failure / len(partial),
                                               lower_at_failure=failing_lower))
    result = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)
    print(result.to_string(index=False, float_format=lambda value: f'{value:.6f}'))
    if args.tolerance_out:
        args.tolerance_out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(tolerance_rows).to_csv(args.tolerance_out, index=False)


if __name__ == '__main__':
    main()
