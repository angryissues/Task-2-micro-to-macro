"""Analyze adjacent RLMS waves and export only cohort-level summaries."""

import argparse
from math import ceil, floor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


START_YEARS = range(2016, 2025)
PANDEMIC_STARTS = (2019, 2020)
AGE_RANGES = {"18_to_100": 100, "18_to_64": 64}
DEFINITIONS = {"working_or_leave": (1, 2, 3, 4), "working_only": (1,)}


def load_panel(path):
    fields = [
        "idind", "year", "age", "h5", "educ", "j1", "j8", "j10", "age_anomaly",
    ]
    panel = pd.read_csv(path, usecols=fields)
    assert not panel.duplicated(["idind", "year"]).any()
    assert panel["j8"].dropna().between(0, 744).all()
    panel["status"] = panel["j1"].where(panel["j1"].isin(range(1, 6)))
    panel["log_pay"] = np.log1p(panel["j10"].where(panel["j10"] >= 0))
    panel["valid_link"] = ~panel["age_anomaly"].fillna(False)
    valid = panel.loc[panel["valid_link"], ["idind", "year", "status", "j8"]]
    prior = valid[["idind", "year", "status"]].copy()
    prior["year"] += 1
    prior = prior.rename(columns={"status": "prior_status"})
    following = valid.copy()
    following["year"] -= 1
    following = following.rename(columns={"status": "next_status", "j8": "next_hours"})
    panel = panel.join(prior.set_index(["idind", "year"]), on=["idind", "year"])
    panel = panel.join(following.set_index(["idind", "year"]), on=["idind", "year"])
    return panel.loc[panel["valid_link"] & panel["status"].notna()].copy()


def evaluate_flows(cohort, attached, definition, age_range, year):
    start = cohort["status"].isin(attached)
    end = cohort["next_status"].isin(attached)
    known = cohort["next_status"].notna()
    entries = int((~start & end & known).sum())
    exits = int((start & ~end & known).sum())
    missing_start_attached = int((start & ~known).sum())
    missing_start_other = int((~start & ~known).sum())
    n = len(cohort)
    known_n = int(known.sum())
    # Intersect both flow intervals at fixed net change zero.
    balanced_low = max(entries, exits)
    balanced_high = min(entries + missing_start_other, exits + missing_start_attached)
    return dict(
        year=year, definition=definition, ages=age_range, n=n, known=known_n,
        attached=int(start.sum()), entries=entries, exits=exits,
        missing_start_attached=missing_start_attached, missing_start_other=missing_start_other,
        observed_entry_pp=100 * entries / known_n,
        observed_exit_pp=100 * exits / known_n,
        observed_entry_rate=entries / int((~start & known).sum()),
        observed_exit_rate=exits / int((start & known).sum()),
        observed_turnover_pp=100 * (entries + exits) / known_n,
        observed_net_pp=100 * (entries - exits) / known_n,
        turn_low=100 * (entries + exits) / n,
        turn_high=100 * (entries + exits + n - known_n) / n,
        net_low=100 * (entries - exits - missing_start_attached) / n,
        net_high=100 * (entries - exits + missing_start_other) / n,
        zero_net_turn_low=200 * balanced_low / n if balanced_low <= balanced_high else np.nan,
        zero_net_turn_high=200 * balanced_high / n if balanced_low <= balanced_high else np.nan,
    )


def evaluate_hours(cohort, year):
    working_now = cohort["status"].eq(1)
    working_next = cohort["next_status"].eq(1)
    hours_now = cohort["j8"].where(working_now, 0)
    hours_next = cohort["next_hours"].where(working_next, 0)
    known_next = cohort["next_status"].notna()
    complete = hours_now.notna() & hours_next.notna() & known_next
    p0, p1 = working_now[complete].mean(), working_next[complete].mean()
    m0 = hours_now[complete & working_now].mean()
    m1 = hours_next[complete & working_next].mean()
    extensive = (p1 - p0) * (m0 + m1) / 2
    intensive = (m1 - m0) * (p0 + p1) / 2
    change = (hours_next[complete] - hours_now[complete]).mean()
    assert np.isclose(change, extensive + intensive)
    # Zero outside "currently working" defines this index, not actual hours for all states.
    hours_next = hours_next.where(known_next)
    change_low = (hours_next.fillna(0) - hours_now.fillna(744)).mean()
    change_high = (hours_next.fillna(744) - hours_now.fillna(0)).mean()
    return dict(
        year=year, n=len(cohort), complete=int(complete.sum()),
        working_now_with_hours=int((working_now & hours_now.notna()).sum()),
        working_now=int(working_now.sum()),
        working_next_with_hours=int((working_next & hours_next.notna()).sum()),
        working_next=int(working_next.sum()),
        working_share_start=p0, working_share_end=p1, hours_working_start=m0, hours_working_end=m1,
        extensive=extensive, intensive=intensive, change=change,
        full_change_low=change_low, full_change_high=change_high,
    )


def predict(train, test, history):
    numeric = ["age", "j8", "log_pay"]
    categorical = ["status", "h5", "educ"]
    if history:
        categorical.append("prior_status")
    prep = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(add_indicator=True), StandardScaler()), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    model = make_pipeline(prep, LogisticRegression(max_iter=1000))
    model.fit(train, train["next_status"].isin(DEFINITIONS["working_or_leave"]))
    return model.predict_proba(test)[:, 1]


def absolute_error_difference(first, second, observed_low, observed_high):
    # Piecewise linear in an integer total: only endpoints and neighbors of kinks matter.
    candidates = [observed_low, observed_high, floor(first), ceil(first), floor(second), ceil(second)]
    differences = [
        abs(first - total) - abs(second - total)
        for total in candidates
        if observed_low <= total <= observed_high
    ]
    return min(differences), max(differences)


def evaluate_models(panel, year):
    attached = DEFINITIONS["working_or_leave"]
    train = panel.loc[panel["year"].between(year - 5, year - 1) & panel["next_status"].notna()]
    test = panel.loc[panel["year"].eq(year)]
    assert train["year"].max() + 1 <= year and test["idind"].is_unique
    start, end = test["status"].isin(attached), test["next_status"].isin(attached)
    known = test["next_status"].notna()
    train_end = train["next_status"].isin(attached)
    rates = train_end.groupby(train["status"].isin(attached)).mean()
    predictions = {
        "start_status_rate": start.map(rates).to_numpy(),
        "no_prior_status": predict(train, test, history=False),
        "with_prior_status": predict(train, test, history=True),
    }
    entries = int((~start & end & known).sum())
    exits = int((start & ~end & known).sum())
    entries_hi = entries + int((~start & ~known).sum())
    exits_hi = exits + int((start & ~known).sum())
    records = []
    for model, p in predictions.items():
        assert np.isfinite(p).all() and np.all((0 <= p) & (p <= 1))
        predicted_entries = p[~start].sum()
        predicted_exits = (1 - p[start]).sum()
        observed_entries_error = p[~start & known].sum() - entries
        observed_exits_error = (1 - p[start & known]).sum() - exits
        records.append(dict(
            year=year, model=model, n_train=len(train), n_test=len(test), n_outcomes=int(known.sum()),
            brier=((p[known] - end[known]) ** 2).mean(),
            predicted_entries=predicted_entries, predicted_exits=predicted_exits,
            predicted_turnover_pp=100 * (predicted_entries + predicted_exits) / len(test),
            predicted_net_pp=100 * (predicted_entries - predicted_exits) / len(test),
            inside_flow_box=entries <= predicted_entries <= entries_hi and exits <= predicted_exits <= exits_hi,
            observed_entries_error_pp=100 * observed_entries_error / known.sum(),
            observed_exits_error_pp=100 * observed_exits_error / known.sum(),
            observed_flow_absolute_error_pp=100 * (abs(observed_entries_error) + abs(observed_exits_error)) / known.sum(),
        ))
    paired = []
    by_model = {row["model"]: row for row in records}
    history = by_model["with_prior_status"]
    p = predictions["with_prior_status"]
    for reference in ("no_prior_status", "start_status_rate"):
        baseline = by_model[reference]
        q = predictions[reference]
        diff_zero = p**2 - q**2
        diff_one = (1 - p)**2 - (1 - q)**2
        known_diff = np.where(end[known], diff_one[known], diff_zero[known])
        lower = (known_diff.sum() + np.minimum(diff_zero[~known], diff_one[~known]).sum()) / len(test)
        upper = (known_diff.sum() + np.maximum(diff_zero[~known], diff_one[~known]).sum()) / len(test)
        entry_low, entry_high = absolute_error_difference(
            history["predicted_entries"], baseline["predicted_entries"], entries, entries_hi,
        )
        exit_low, exit_high = absolute_error_difference(
            history["predicted_exits"], baseline["predicted_exits"], exits, exits_hi,
        )
        paired.append(dict(
            year=year, reference=reference, brier_diff_observed=known_diff.mean(),
            full_brier_diff_low=lower, full_brier_diff_high=upper,
            full_flow_error_diff_low_pp=100 * (entry_low + exit_low) / len(test),
            full_flow_error_diff_high_pp=100 * (entry_high + exit_high) / len(test),
        ))
    return records, paired


def period_contrasts(flows):
    records = []
    for (definition, ages), rows in flows.groupby(["definition", "ages"]):
        base = rows.loc[rows["year"].between(2016, 2018)].mean(numeric_only=True)
        for observed in rows.loc[rows["year"].isin(PANDEMIC_STARTS)].to_dict("records"):
            records.append(dict(
                definition=definition, ages=ages, year=observed["year"],
                observed_turn_diff=observed["observed_turnover_pp"] - base["observed_turnover_pp"],
                full_turn_diff_low=observed["turn_low"] - base["turn_high"],
                full_turn_diff_high=observed["turn_high"] - base["turn_low"],
                observed_net_diff=observed["observed_net_pp"] - base["observed_net_pp"],
                full_net_diff_low=observed["net_low"] - base["net_high"],
                full_net_diff_high=observed["net_high"] - base["net_low"],
            ))
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    panel = load_panel(args.panel)
    flows, hours, models, paired = [], [], [], []
    for age_range, end_age in AGE_RANGES.items():
        adults = panel.loc[panel["age"].between(18, end_age)]
        for year in START_YEARS:
            cohort = adults.loc[adults["year"].eq(year)]
            for definition, attached in DEFINITIONS.items():
                flows.append(evaluate_flows(cohort, attached, definition, age_range, year))
            if age_range == "18_to_100":
                hours.append(evaluate_hours(cohort, year))
                model_records, paired_records = evaluate_models(adults, year)
                models.extend(model_records)
                paired.extend(paired_records)
    args.out.mkdir(parents=True, exist_ok=True)
    flows = pd.DataFrame(flows)
    summaries = {
        "flows": flows, "pandemic_contrasts": period_contrasts(flows), "hours": pd.DataFrame(hours),
        "model_scores": pd.DataFrame(models), "paired_model_bounds": pd.DataFrame(paired),
    }
    for name, summary in summaries.items():
        summary.to_csv(args.out / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
