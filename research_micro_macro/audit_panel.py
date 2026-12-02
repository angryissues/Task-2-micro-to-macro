"""Audit observed consecutive trajectories without exporting respondent records."""
import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    source = Path(a.data)
    people = defaultdict(dict)
    duplicate = 0
    years = Counter()
    targets = Counter()
    with gzip.open(source, 'rt', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames
        for r in reader:
            year = int(float(r['year']))
            key = r['panel_id']
            duplicate += year in people[key]
            people[key][year] = r
            years[year] += 1
            targets[r['target']] += 1
    support = []
    for start in sorted(years):
        for horizon in range(1, 6):
            at_risk = eligible = first_exit = broken = 0
            for panel in people.values():
                if start not in panel:
                    continue
                at_risk += 1
                complete = True
                exited = False
                for year in range(start, start + horizon):
                    row = panel.get(year)
                    if row is None or not row['target_year'] or int(float(row['target_year'])) != year + 1 or row['target'] not in {'same_job', 'different_job', 'no_job'}:
                        complete = False
                        break
                    if row['target'] == 'no_job':
                        exited = True
                        break
                if complete:
                    eligible += 1
                    first_exit += exited
                else:
                    broken += 1
            support.append(dict(start_year=start, horizon=horizon, initial_rows=at_risk,
                                resolved_first_exit=eligible, observed_first_exits=first_exit,
                                unresolved=broken))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'trajectory_support.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(support[0]))
        w.writeheader()
        w.writerows(support)
    metadata = dict(sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    rows=sum(years.values()), people=len(people), duplicate_person_years=duplicate,
                    columns=columns, rows_by_year=dict(sorted(years.items())), targets=dict(targets),
                    warning='Resolved means observed first exit or uninterrupted observed transitions through horizon. Unresolved attrition is not unemployment. Annual observations cannot detect within-year interruptions. No re-entry model is estimated.')
    (out / 'audit.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
    print(json.dumps(metadata, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
