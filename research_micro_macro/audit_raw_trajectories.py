"""Observed first-no-job bounds on audited RLMS; aggregate outputs only."""
import argparse
import csv
import gzip
from collections import Counter
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--data', required=True)
p.add_argument('--out', required=True)
a = p.parse_args()
with gzip.open(a.data, 'rt') as f:
    rows = list(csv.DictReader(f))
index = {(r['idind'], int(r['year'])): r for r in rows}
last_year = max(int(r['year']) for r in rows)
result = []
for start in range(2010, last_year):
    cohort = [r for r in rows if int(r['year']) == start and r['eligible_origin'] == 'TRUE']
    for horizon in range(1, 6):
        if start + horizon > last_year:
            continue
        counts = Counter()
        for origin in cohort:
            status = 'survived'
            for year in range(start + 1, start + horizon + 1):
                r = index.get((origin['idind'], year))
                if r is None:
                    status = 'missing_interview'
                    break
                if r['age_anomaly'] == 'TRUE':
                    status = 'suspect_age'
                    break
                if r['state'] == 'unknown':
                    status = 'unknown_state'
                    break
                if r['state'] == 'no_job':
                    status = 'first_no_job'
                    break
                assert r['state'] in {'working','parental_leave','paid_leave','unpaid_leave'}
            counts[status] += 1
        n = len(cohort)
        unknown = sum(counts[k] for k in ('missing_interview','suspect_age','unknown_state'))
        assert counts.total() == n
        result.append(dict(start_year=start,horizon=horizon,n=n,observed_first_no_job=counts['first_no_job'],observed_survived=counts['survived'],missing_interview=counts['missing_interview'],suspect_age=counts['suspect_age'],unknown_state=counts['unknown_state'],unresolved=unknown,unresolved_fraction=unknown/n,survival_lower=counts['survived']/n,survival_upper=(counts['survived']+unknown)/n))
out = Path(a.out)
out.mkdir(parents=True,exist_ok=True)
with (out/'raw_trajectory_support.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
selected=[r for r in result if r['start_year'] in (2015,2017,2019) and r['horizon'] in (1,2,3,5)]
lines=['# Пункт 2: доступность наблюдаемых траекторий новой панели','',
       'Событие — первое наблюдаемое годовое j1=5. Отпуска сохраняют состояние без события; неизвестная смена места работы не мешает установить наличие работы. После первого неизвестного годового состояния непрерывность не восстанавливается задним числом.','',
       '| Старт | Горизонт | Людей | Неопределённость | Границы без первого no_job |','|---|---|---|---|---|']
for r in selected:
    lines.append(f"| {r['start_year']} | {r['horizon']} | {r['n']} | {100*r['unresolved_fraction']:.1f}% | {100*r['survival_lower']:.1f}–{100*r['survival_upper']:.1f}% |")
lines += ['', 'Выбор до новых модельных результатов: старты 2015, 2017, 2019; основной горизонт 1 год, расширенные 2–3, пятилетний — диагностический. Выбраны заранее обсуждённые старты с несколькими годами предыдущих данных и доступным пятилетним окном; это не независимые когорты по людям. Ширина границ равна доле неопределённости: попадание прогноза внутрь не доказывает точность, выход за границы указывает несовместимость с наблюдениями при принятых определениях.','',
          'Это точные границы по неизвестным исходам данной выборки, не доверительные интервалы населения. Невзвешенная выборка взрослых работающих не равна населению России. Уход/возврат между ежегодными интервью не наблюдаются. Год 2025 не используется как старт с несуществующим будущим.','',
          'Пункт 2 закрыт: все допустимые старты и горизонты рассчитаны, причины неопределённости разделены, старты и иерархия горизонтов закреплены. Следующий пункт 3 — окончательный протокол моделей и симуляции.']
(out/'raw_trajectory_support_report.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines))
