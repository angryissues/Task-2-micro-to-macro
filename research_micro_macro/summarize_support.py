"""Produce aggregate identification bounds for the prepared panel."""
import csv
from pathlib import Path

root = Path(__file__).parent
rows = list(csv.DictReader((root / 'results/trajectory_support.csv').open()))
output = []
for row in rows:
    r = {k: int(v) for k, v in row.items()}
    n = r['initial_rows']
    survivors = r['resolved_first_exit'] - r['observed_first_exits']
    r['survival_lower'] = survivors / n
    r['survival_upper'] = (survivors + r['unresolved']) / n
    r['unresolved_fraction'] = r['unresolved'] / n
    output.append(r)
with (root / 'results/observed_survival_bounds.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(output[0]))
    w.writeheader()
    w.writerows(output)
selected = [r for r in output if r['start_year'] in (2015, 2017, 2019) and r['horizon'] in (1, 3, 5)]
lines = ['# Поддержка наблюдаемой динамики: первый аудит', '',
         'Границы не требуют предположения, что исчезнувшие из таблицы похожи на оставшихся. Они относятся только к исходной когорте подготовленной A2-таблицы. Само включение в A2 может зависеть от наличия следующего интервью; это требует проверки исходного построения.', '',
         '| Старт | Горизонт | Человек | Неопределённые исходы | Границы доли без первого no_job |',
         '|---|---|---|---|---|']
for r in selected:
    lines.append(f"| {r['start_year']} | {r['horizon']} | {r['initial_rows']} | {100*r['unresolved_fraction']:.1f}% | {100*r['survival_lower']:.1f}–{100*r['survival_upper']:.1f}% |")
lines += ['', 'Пятилетние границы могут быть слишком широкими для различения моделей. Поэтому основной анализ должен показывать горизонты 1–3 года, а пятилетний — дополнительный с явной неопределённостью. Это предварительное решение по поддержке данных, до новых модельных результатов.', '',
          'Предварительные исторические старты: 2015, 2017, 2019. Для старта s: train target_year ≤ s−2, calibration target_year ∈ {s−1,s}, оценка переходов с исходным year ≥ s. Окончательно закрепить после проверки target и признаков.', '',
          'Ограничения: зарплатные единицы и очистка, происхождение panel_id, смысл no_job и временная доступность производных признаков ещё не подтверждены исходным кодом. Пустые expected_reemployment/job_loss_risk исключены. Никакие результаты моделей в этом аудите не вычислялись.']
(root / 'results/support_report.md').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))
