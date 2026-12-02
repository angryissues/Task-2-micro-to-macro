"""Check prepared-table history against adjacent observations; aggregate outputs only."""
import csv
import gzip
import json
import argparse
from collections import Counter
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--data', required=True)
p.add_argument('--out', required=True)
a = p.parse_args()
with gzip.open(a.data, 'rt') as f:
    rows = list(csv.DictReader(f))
index = {(r['panel_id'], int(float(r['year']))): r for r in rows}
counts = Counter()
discrepancies = Counter()
for r in rows:
    year = int(float(r['year']))
    prev = index.get((r['panel_id'], year - 1))
    if not prev:
        continue
    counts['adjacent_pairs'] += 1
    if r['prior_job_change'] and prev['target'] in ('same_job', 'different_job'):
        counts['prior_change_comparable'] += 1
        counts['prior_change_matches_previous_target'] += int(float(r['prior_job_change'])) == int(prev['target'] == 'different_job')
        if int(float(r['prior_job_change'])) != int(prev['target'] == 'different_job'):
            discrepancies[(year, prev['target'], r['prior_job_change'], r['target'])] += 1
    if prev['target'] == 'no_job':
        counts['rows_present_after_previous_no_job'] += 1
    if r['occupation_changed'] and r['occupation'] and prev['occupation']:
        counts['occupation_change_comparable'] += 1
        counts['occupation_change_matches_past'] += int(float(r['occupation_changed'])) == int(r['occupation'] != prev['occupation'])
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
result = dict(counts)
result['interpretation'] = 'Internal consistency only. Agreement does not establish original questionnaire definitions or absence of leakage. panel_id linkage still requires provenance verification.'
(out / 'feature_timing_audit.json').write_text(json.dumps(result, indent=2))
with (out / 'prior_change_discrepancies.csv').open('w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['year', 'previous_target', 'prior_job_change', 'current_target', 'count'])
    for key, n in sorted(discrepancies.items()):
        w.writerow([*key, n])
print(json.dumps(result, indent=2))
