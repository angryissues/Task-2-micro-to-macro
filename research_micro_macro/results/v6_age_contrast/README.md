# Воспроизведение ограниченного возрастного анализа

Протокол: ../../AGE_CONTRAST_PROTOCOL.md. Итог: REPORT.md.

Запуск из корня рабочей папки:

```sh
OMP_NUM_THREADS=1 research_micro_macro/.venv/bin/python research_micro_macro/analyze_age_contrast.py --private /absolute/path/to/private/models_v2 --out research_micro_macro/results/v6_age_contrast
```

Нужны ранее построенные приватные cohort_YYYY.csv.gz, models_YYYY.joblib и predictions_YYYY.npz для 2015/2017/2019; загружать только доверенные собственные joblib. Источники агрегатов: results/v2, v3_bounds, v4_updates и все 100 refit-файлов v5_multiyear_refit. Нового обучения нет: контрасты вычисляются совместно внутри уже выполненных переобучений.

- point_group_risks.csv: исходные точные ожидаемые риски групп и наблюдаемые границы.
- paired_refit_age_contrasts.csv: только возрастные агрегаты каждого переобучения, без индивидуальных ответов.
- age_contrast_summary.csv: возрастные контрасты, парные интервалы их изменений, наблюдаемость и границы.
- update_sensitivity.csv: чувствительность контраста к обновлению выплат/часов, средние парных повторов и Monte Carlo standard errors.
- checks.json: выполненные проверки и SHA-256 кода, протокола и исходных агрегатов.

Все доли в CSV выражены в единицах 0–1, в отчёте умножены на 100 и показаны в процентных пунктах. Новые индивидуальные файлы не сохраняются. Скрипт читает приватные файлы, а в каталог результатов пишет только агрегаты.
