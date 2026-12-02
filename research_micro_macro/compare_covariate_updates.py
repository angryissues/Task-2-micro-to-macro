import argparse
from pathlib import Path
import numpy as np
import pandas as pd
p=argparse.ArgumentParser();p.add_argument('--baseline',required=True);p.add_argument('--alternative',required=True);a=p.parse_args()
base=pd.read_csv(Path(a.baseline)/'raw_rollout_summary.csv');out=Path(a.alternative);alt=pd.read_csv(out/'raw_rollout_summary.csv')
keys=['start_year','model','horizon','group'];m=alt.merge(base,on=keys,suffixes=('_updated','_frozen'),validate='one_to_one')
m['change_due_to_updates']=m.survival_updated-m.survival_frozen
m['change_in_paired_drift']=m.paired_drift_updated-m.paired_drift_frozen
assert np.allclose(m.loc[m.horizon==1,'change_due_to_updates'],0)
m.to_csv(out/'comparison_with_frozen.csv',index=False)
lines=['# Проверка чувствительности к зарплате и часам','',
       'Сравниваются прежние замороженные признаки и простое альтернативное обновление. Для каждого старта медианы изменения log1p(выплаты) и часов оценены на известных соседних переходах, завершившихся не позже start−2, отдельно по следующему working/leave. Обученные модели и поправки согласования не менялись. Будущие фактические выплаты не использовались.','',
       'После разыгранного статуса применяется соответствующая медиана; неизвестные признаки остаются неизвестными, часы ограничены 0–744. Это сценарная чувствительность, а не доказанно правильная модель зарплат, не дефлированный доход и не причинный эффект оплаты. Структура пропусков может влиять на оценённые медианы.','',
       '| Старт | Вариант | Пятый год, заморожено | Пятый год, обновление | Сдвиг, п.п. |','|---|---|---|---|---|']
for r in m[(m['group']=='all')&(m.horizon==5)&m.model.isin(['hgb_history','hgb_no_history_matched','collapse_0.0','logistic_history_matched'])].itertuples():
    lines.append(f'| {r.start_year} | {r.model} | {100*r.survival_frozen:.2f}% | {100*r.survival_updated:.2f}% | {100*r.change_due_to_updates:+.2f} |')
lines += ['', '40 парных повторов на старт/вариант, те же случайные числа по шагам и исходным людям. Проверено, что первый шаг не изменился. Группы фиксированы на старте. Результаты модели не ранжируются как истинно лучшие только по попаданию в границы реализованных исходов.','',
          'Основной план остаётся 7/10. Выполнена чувствительность к одному альтернативному правилу признаков; пункт 8 требует неопределённости многолетнего результата с переобучением. Одношаговые 100 refit не заменяют этот расчёт.']
(out/'REPORT.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines[4:]))
