"""Independently verify frozen prediction matching; export aggregates only."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

p=argparse.ArgumentParser();p.add_argument('--private',required=True);p.add_argument('--out',required=True)
a=p.parse_args();private=Path(a.private);out=Path(a.out)
metrics=pd.read_csv(out/'raw_model_metrics.csv')
records=[]
for start in (2015,2017,2019):
    z=np.load(private/f'predictions_{start}.npz')
    reference=z['hgb_history'];means=reference.mean(axis=0)
    assert len(np.unique(z['idind']))==len(reference)
    for name in z.files:
        if name=='idind':continue
        q=z[name]
        expected=name.endswith('_matched') or name.startswith(('collapse','shuffle','bias')) or name=='hgb_history'
        error=float(np.abs(q.mean(axis=0)-means).max())
        if expected:assert error<1e-8
        if name.startswith('shuffle'):
            for k in range(3):assert np.array_equal(np.sort(q[:,k]),np.sort(reference[:,k]))
        records.append(dict(start_year=start,model=name,n=len(q),expected_matched=expected,max_class_mean_error=error,mean_person_no_job_change=float(np.abs(q[:,1]-reference[:,1]).mean()),sd_no_job=float(q[:,1].std())))
checks=pd.DataFrame(records);checks.to_csv(out/'raw_matching_checks.csv',index=False)
lines=['# Пункт 5: согласование средних прогнозов','',
       'Независимая проверка сохранённых индивидуальных прогнозов. Одна и та же полная исходная когорта, включая людей с неизвестным будущим исходом. Во всех сопоставленных вариантах средние трёх классов совпадают с HGB с основной историей с погрешностью менее 1e-8. У shuffle дополнительно проверено точное сохранение распределения каждого класса.','',
       '| Старт | Вариант | Brier по известным исходам | Максимальное отличие средних |','|---|---|---|---|']
names=['hgb_history','hgb_no_history','hgb_no_history_matched','logistic_history_matched','train_frequency_matched','collapse_0.0','bias_age','bias_sex','bias_education','bias_wage']
for start in (2015,2017,2019):
    for name in names:
        r=metrics[(metrics.start_year==start)&(metrics.model==name)].iloc[0]
        c=checks[(checks.start_year==start)&(checks.model==name)].iloc[0]
        lines.append(f'| {start} | {name} | {r.brier:.5f} | {c.max_class_mean_error:.2e} |')
lines += ['', 'Согласование определяется только по текущим характеристикам/прогнозам исходной когорты, без будущих ответов. Эти поправки сохранены для rollout; по будущим фактическим данным повторно не настраиваются. Использование всей стартовой когорты для согласования — часть дизайна, не проверка переноса на неизвестную будущую когорту.','',
          'Совпадение средних гарантируется на полной стартовой когорте. На подмножестве известных будущих ответов оно не обязано сохраняться: отбор наблюдаемых людей может изменить средние. Поэтому различие Brier условно на наблюдаемости не доказывает преимущество на всей когорте.','',
          'hgb_rich_history — дополнительное одношаговое сравнение без согласования, не входит в основной matched rollout. Несогласованные варианты сохранены для прозрачности. Попадание средних разных моделей друг в друга не означает совпадения с реальными долями.','',
          'Все проверки пройдены. Пункт 5 закрыт; следующий пункт 6 — индивидуальное ранжирование, групповые ошибки и интервалы одношагового сравнения на новой панели.']
(out/'raw_matching_report.md').write_text('\n'.join(lines)+'\n')
print(checks.groupby('start_year').agg(variants=('model','count'),matched=('expected_matched','sum')))
print(metrics[metrics.model.isin(['hgb_history','hgb_no_history_matched'])][['start_year','model','brier']].to_string(index=False))
