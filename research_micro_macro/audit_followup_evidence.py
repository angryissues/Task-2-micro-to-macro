"""Audit direct and retrospective evidence for missing annual RLMS statuses."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from aggregate_information import admissible_times, bounds
from validate_aggregate_information import load_cohort


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--panel', type=Path, required=True)
    parser.add_argument('--retrospective', type=Path, required=True)
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    panel = pd.read_csv(args.panel, usecols=['idind', 'year', 'state', 'age_anomaly'])
    known = panel.state.isin(['working', 'parental_leave', 'paid_leave', 'unpaid_leave', 'no_job'])
    clean = panel[~panel.age_anomaly.astype(str).str.upper().eq('TRUE')]
    direct = (clean[known.reindex(clean.index)].set_index(['idind', 'year']).state == 'no_job').astype(int)
    present = pd.Series(1, index=panel.set_index(['idind', 'year']).index)
    aux = clean.merge(pd.read_csv(args.retrospective), on=['idind', 'year'], validate='one_to_one')
    # Questionnaire routing check, copied from the opening current-status question.
    routing = aux.set_index(['idind', 'year']).j77.map({1: 0, 2: 1}).dropna()
    overlap = pd.concat([direct.rename('direct'), routing.rename('routing')], axis=1).dropna()
    stop = aux.set_index(['idind', 'year']).j80a
    rows = []
    for start in (2021, 2022):
        states, costs, _ = load_cohort(args.models, start, direct)
        ids = pd.read_csv(args.models / f'cohort_{start}.csv.gz', usecols=['idind']).idind
        years = np.arange(start + 1, 2026)
        def matrix(series):
            return np.column_stack([series.reindex(pd.MultiIndex.from_arrays(
                [ids, np.full(len(ids), year)])).to_numpy() for year in years])

        current = np.nan_to_num(matrix(direct), nan=-1).astype(int)
        copied = matrix(routing)
        stop_year = matrix(stop)
        retrospective = np.zeros_like(current, dtype=bool)
        raw_overlap = raw_conflicts = skipped_anchors = 0
        for index, anchor in enumerate(years):
            last = stop_year[:, index, None]
            eligible = (current[:, index, None] == 1) & (last >= start) & (last < anchor)
            back = eligible & (years[None, :] > last) & (years[None, :] < anchor)
            known_pairs = back & (current >= 0)
            raw_overlap += known_pairs.sum()
            conflicts = back & (current == 0)
            raw_conflicts += conflicts.sum()
            conflict_anchor = conflicts.any(axis=1)
            skipped_anchors += conflict_anchor.sum()
            retrospective |= back & ~conflict_anchor[:, None]
        route_add = (states < 0) & ~np.isnan(copied[:, :3])
        retro_add = (states < 0) & retrospective[:, :3]
        routed = np.where(route_add, copied[:, :3], states).astype(int)
        retro_only = np.where(retro_add, 1, states)
        combined = np.where(retro_add & ~route_add, 1, routed)
        absent_rows = (np.isnan(matrix(present)[:, :3]) & (states < 0)).sum()

        for mode, augmented in [('direct', states), ('routing_copy', routed),
                                ('retrospective_sensitivity', retro_only), ('combined_sensitivity', combined)]:
            allowed = admissible_times(augmented)
            lo, hi = bounds(costs, allowed)
            for h in range(3):
                any_event = allowed[:, :h + 1].any(axis=1)
                any_no_event = allowed[:, h + 1:].any(axis=1)
                rows.append(dict(start=start, mode=mode, horizon=h + 1, cohort=len(ids),
                                 resolved_cells=int(((states < 0) & (augmented >= 0)).sum()),
                                 changed_people=int((states != augmented).any(axis=1).sum()),
                                 missing_direct_cells=int((states < 0).sum()), absent_rows=int(absent_rows),
                                 first_event_lower=int((~any_no_event).sum()), first_event_upper=int(any_event.sum()),
                                 score_lower=lo, score_upper=hi,
                                 retrospective_overlap_pairs=raw_overlap, retrospective_conflict_pairs=raw_conflicts,
                                 skipped_anchors=skipped_anchors))
    result = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)
    print(f'Routing and direct status: {len(overlap)} comparable, {(overlap.direct != overlap.routing).sum()} disagreements')
    print(result[result.horizon == 3].to_string(index=False))


if __name__ == '__main__':
    main()
