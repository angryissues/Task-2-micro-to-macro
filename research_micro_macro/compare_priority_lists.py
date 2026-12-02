"""Natural-missingness bounds on the coverage of fixed-capacity RLMS lists."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from aggregate_information import admissible_times, bounds
from expected_trajectory import trajectory
from validate_aggregate_information import load_cohort


def top_list(risk, k, reverse=False):
    order = np.arange(len(risk))
    ranked = np.lexsort((-order if reverse else order, -risk))
    chosen = np.zeros(len(risk), dtype=bool)
    chosen[ranked[:k]] = True
    threshold = risk[ranked[k - 1]]
    splits_tie = (risk > threshold).sum() < k < (risk >= threshold).sum()
    return chosen, bool(splits_tie)


def coverage_bounds(first, second, definitely_event, possibly_event):
    only_first, only_second = first & ~second, second & ~first
    low = (only_first & definitely_event).sum() - (only_second & possibly_event).sum()
    high = (only_first & possibly_event).sum() - (only_second & definitely_event).sum()
    return int(low), int(high)


def winner(low, high, tolerance=0):
    if low > tolerance:
        return 'history'
    if high < -tolerance:
        return 'no_history'
    return 'undetermined'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--panel', required=True, type=Path)
    parser.add_argument('--earlier-models', required=True, type=Path)
    parser.add_argument('--later-models', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    panel = pd.read_csv(args.panel, usecols=['idind', 'year', 'state', 'age_anomaly'])
    known = panel.state.isin(['working', 'parental_leave', 'paid_leave', 'unpaid_leave', 'no_job'])
    known &= ~panel.age_anomaly.astype(str).str.upper().eq('TRUE')
    outcomes = (panel[known].set_index(['idind', 'year']).state == 'no_job').astype(int)
    rows = []
    for start in (2015, 2017, 2019, 2021, 2022):
        root = args.earlier_models if start < 2021 else args.later_models
        states, previous_cost, _ = load_cohort(root, start, outcomes)
        origin = pd.read_csv(root / f'cohort_{start}.csv.gz')
        bundle = joblib.load(root / f'models_{start}.joblib')
        predictions = []
        for name in ('hgb_history', 'hgb_no_history'):
            m = bundle['models'][name]
            shift = bundle['shifts'][name] if name == 'hgb_no_history' else None
            predictions.append(1 - trajectory(m['model'], m['temperature'], origin, shift, horizons=3))
        history, no_history = predictions
        allowed = admissible_times(states)
        labels = np.arange(3)[None, :] >= np.arange(4)[:, None]
        delta = ((no_history[:, None, :] - labels)**2 - (history[:, None, :] - labels)**2)
        assert np.allclose(delta.mean(axis=2), previous_cost, atol=1e-12, rtol=0)
        n = len(states)
        for h in (1, 2, 3):
            possibly_event = allowed[:, :h].any(axis=1)
            definitely_event = ~allowed[:, h:].any(axis=1)
            unknown = possibly_event & ~definitely_event
            brier_low, brier_high = bounds(delta[:, :, h - 1], allowed)
            avg_low, avg_high = bounds(delta[:, :, :h].mean(axis=2), allowed)
            for budget in (5, 10, 20):
                k = n * budget // 100
                first, first_tie = top_list(history[:, h - 1], k)
                second, second_tie = top_list(no_history[:, h - 1], k)
                low, high = coverage_bounds(first, second, definitely_event, possibly_event)
                # Cross-check the closed form with the full admissible event-time calculation.
                paired = (first.astype(int) - second)[:, None] * labels[:, h - 1]
                assert np.allclose([low, high], n * np.array(bounds(paired, allowed)), atol=1e-9, rtol=0)
                rev_first, _ = top_list(history[:, h - 1], k, reverse=True)
                rev_second, _ = top_list(no_history[:, h - 1], k, reverse=True)
                rev_low, rev_high = coverage_bounds(rev_first, rev_second, definitely_event, possibly_event)
                assert high - low == (unknown & (first ^ second)).sum()
                rows.append(dict(start=start, horizon=h, budget_pct=budget, cohort=n, places=k,
                                 overlap=int((first & second).sum()), unresolved_in_disagreement=int((unknown & (first ^ second)).sum()),
                                 extra_events_lower=low, extra_events_upper=high, coverage_winner=winner(low, high),
                                 brier_lower=brier_low, brier_upper=brier_high, brier_winner=winner(brier_low, brier_high, 1e-10),
                                 average_brier_lower=avg_low, average_brier_upper=avg_high,
                                 average_brier_winner=winner(avg_low, avg_high, 1e-10),
                                 threshold_tie=first_tie or second_tie, reverse_tie_lower=rev_low, reverse_tie_upper=rev_high,
                                 reverse_tie_winner=winner(rev_low, rev_high)))
    result = pd.DataFrame(rows)
    assert len(result) == 45 and not result.duplicated(['start', 'horizon', 'budget_pct']).any()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)


if __name__ == '__main__':
    main()
