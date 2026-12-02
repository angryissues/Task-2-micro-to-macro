"""One fixed retrospective age contrast; write aggregates only."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from expected_trajectory import trajectory

STARTS = (2015, 2017, 2019)
HORIZONS = (1, 2, 3)
GROUPS = ('age_under35', 'age50plus')
MODELS = ('history', 'no_history_matched')
NAMES = {'hgb_history': 'history', 'hgb_no_history_matched': 'no_history_matched'}


def interval(values):
    return np.quantile(values, [.025, .975])


def contrast_bounds(young_lower, young_upper, old_lower, old_upper):
    return young_lower - old_upper, young_upper - old_lower


def check_bounds_identity():
    # Enumerate binary unknown survival outcomes in two disjoint toy groups.
    possible = []
    for young in itertools.product((0, 1), repeat=2):
        for old in itertools.product((0, 1), repeat=1):
            possible.append((1 + sum(young)) / 4 - (1 + sum(old)) / 3)
    assert np.allclose([min(possible), max(possible)],
                       contrast_bounds(1 / 4, 3 / 4, 1 / 3, 2 / 3))


def bootstrap_contrasts(root):
    frames = []
    for rep in range(100):
        frame = pd.read_csv(root / f'refit_{rep:03d}.csv')
        assert frame.rep.eq(rep).all()
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    data = data[data.model.isin(MODELS) & data['group'].isin(GROUPS)
                & data.horizon.isin(HORIZONS)].copy()
    key = ['rep', 'start_year', 'model', 'horizon', 'group']
    assert not data.duplicated(key).any()
    assert len(data) == 100 * len(STARTS) * len(MODELS) * len(HORIZONS) * len(GROUPS)
    assert np.isfinite(data.survival).all()
    assert data.n_cohort.gt(0).all()
    table = data.pivot(index=key[:-1], columns='group', values='survival')
    # Risk(old)-risk(young) equals survival(young)-survival(old).
    gap = (table.age_under35 - table.age50plus).rename('risk_gap').reset_index()
    paired = gap.pivot(index=['rep', 'start_year', 'horizon'], columns='model', values='risk_gap')
    paired['change'] = paired.no_history_matched - paired.history
    return gap, paired.reset_index()


def mc_contrasts(path):
    data = pd.read_csv(path)
    data = data[data.model.isin(NAMES) & data['group'].isin(GROUPS)
                & data.horizon.isin(HORIZONS)].copy()
    data['model'] = data.model.map(NAMES)
    key = ['start_year', 'rep', 'model', 'horizon']
    assert not data.duplicated(key + ['group']).any()
    table = data.pivot(index=key, columns='group', values='survival')
    assert table.notna().all().all()
    assert len(table) == 3 * 40 * 2 * 3
    gap = (table.age_under35 - table.age50plus).rename('risk_gap').reset_index()
    paired = gap.pivot(index=['start_year', 'rep', 'horizon'], columns='model', values='risk_gap')
    paired['change'] = paired.no_history_matched - paired.history
    return paired.reset_index()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--private', required=True)
    parser.add_argument('--results', default=str(Path(__file__).parent / 'results'))
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    private, results, out = map(Path, (args.private, args.results, args.out))
    out.mkdir(parents=True, exist_ok=True)
    check_bounds_identity()
    gaps, paired = bootstrap_contrasts(results / 'v5_multiyear_refit')
    bounds = pd.read_csv(results / 'v3_bounds/raw_group_bounds.csv')
    assert not bounds.duplicated(['start_year', 'horizon', 'group']).any()
    points = []
    for start in STARTS:
        origin = pd.read_csv(private / f'cohort_{start}.csv.gz')
        bundle = joblib.load(private / f'models_{start}.joblib')
        saved = np.load(private / f'predictions_{start}.npz')
        assert np.array_equal(origin.idind.to_numpy(), saved['idind'])
        assert np.allclose(saved['hgb_history'].mean(axis=0),
                           saved['hgb_no_history_matched'].mean(axis=0), atol=1e-8)
        masks = {'age_under35': origin.age.lt(35).to_numpy(),
                 'age50plus': origin.age.ge(50).to_numpy()}
        assert not (masks['age_under35'] & masks['age50plus']).any()
        for original_name, name in NAMES.items():
            base = original_name.removesuffix('_matched')
            fitted = bundle['models'][base]
            path = trajectory(fitted['model'], fitted['temperature'], origin,
                              shift=bundle['shifts'][base] if original_name.endswith('_matched') else None,
                              horizons=3)
            assert np.allclose(path[:, 0], 1 - saved[original_name][:, 1], atol=1e-12)
            for horizon in HORIZONS:
                group_bounds = {}
                survival = {}
                for group, mask in masks.items():
                    row = bounds[(bounds.start_year == start) & (bounds.horizon == horizon)
                                 & (bounds['group'] == group)]
                    assert len(row) == 1 and row.iloc[0]['n'] == mask.sum()
                    group_bounds[group] = row.iloc[0]
                    survival[group] = path[mask, horizon - 1].mean()
                young, old = (group_bounds[group] for group in GROUPS)
                lower, upper = contrast_bounds(young.observed_lower, young.observed_upper,
                                               old.observed_lower, old.observed_upper)
                points.append(dict(start_year=start, horizon=horizon, model=name,
                                   risk_young=1-survival['age_under35'],
                                   risk_old=1-survival['age50plus'],
                                   risk_gap=survival['age_under35']-survival['age50plus'],
                                   observed_gap_lower=lower, observed_gap_upper=upper,
                                   n_young=int(young['n']), n_old=int(old['n']),
                                   unknown_young=young.unknown_fraction, unknown_old=old.unknown_fraction))
    points = pd.DataFrame(points)
    rows = []
    for start in STARTS:
        for horizon in HORIZONS:
            cell = points[(points.start_year == start) & (points.horizon == horizon)].set_index('model')
            boot = paired[(paired.start_year == start) & (paired.horizon == horizon)]
            assert len(boot) == 100 and boot.rep.nunique() == 100
            history, no_history = cell.loc['history'], cell.loc['no_history_matched']
            record = dict(start_year=start, horizon=horizon,
                          history_gap=history.risk_gap, no_history_gap=no_history.risk_gap,
                          change=no_history.risk_gap-history.risk_gap,
                          observed_gap_lower=history.observed_gap_lower,
                          observed_gap_upper=history.observed_gap_upper,
                          observed_direction_identified=not(history.observed_gap_lower <= 0 <= history.observed_gap_upper),
                          model_sign_reversed=bool(history.risk_gap*no_history.risk_gap < 0),
                          n_young=int(history.n_young), n_old=int(history.n_old),
                          unknown_young=history.unknown_young, unknown_old=history.unknown_old,
                          reps=100)
            for name in (*MODELS, 'change'):
                low, high = interval(boot[name])
                record[f'{name}_median'] = boot[name].median()
                record[f'{name}_lower'] = low
                record[f'{name}_upper'] = high
            for name, gap in [('history', history.risk_gap), ('no_history_matched', no_history.risk_gap)]:
                record[f'{name}_inside_observed_gap'] = bool(history.observed_gap_lower <= gap <= history.observed_gap_upper)
            rows.append(record)
    summary = pd.DataFrame(rows)
    frozen = mc_contrasts(results / 'v2/raw_rollout_repetitions.csv')
    updated = mc_contrasts(results / 'v4_updates/raw_rollout_repetitions.csv')
    sensitivity = frozen.merge(updated, on=['start_year', 'rep', 'horizon'],
                               suffixes=('_frozen', '_updated'), validate='one_to_one')
    for name in (*MODELS, 'change'):
        sensitivity[f'{name}_update_effect'] = sensitivity[f'{name}_updated'] - sensitivity[f'{name}_frozen']
    first = sensitivity[sensitivity.horizon == 1]
    assert np.allclose(first[[f'{name}_update_effect' for name in (*MODELS, 'change')]], 0)
    sens_rows = []
    for (start, horizon), frame in sensitivity.groupby(['start_year', 'horizon']):
        record = dict(start_year=start, horizon=horizon, mc_reps=len(frame))
        for name in (*MODELS, 'change'):
            for setting in ('frozen', 'updated', 'update_effect'):
                values = frame[f'{name}_{setting}']
                record[f'{name}_{setting}_mean'] = values.mean()
                record[f'{name}_{setting}_mcse'] = values.std(ddof=1) / np.sqrt(len(values))
        sens_rows.append(record)
    points.to_csv(out / 'point_group_risks.csv', index=False)
    paired.to_csv(out / 'paired_refit_age_contrasts.csv', index=False)
    summary.to_csv(out / 'age_contrast_summary.csv', index=False)
    sens_summary = pd.DataFrame(sens_rows)
    sens_summary.to_csv(out / 'update_sensitivity.csv', index=False)
    report = [
        '# Ограниченная проверка возрастного вывода', '',
        'Дата: 22 ноября 2026. Протокол — ../../AGE_CONTRAST_PROTOCOL.md. '
        'Ретроспективное расширение уже использованных данных, не независимое подтверждение.', '',
        '## Вывод для решения о дальнейшей работе', '',
        'В выбранном сравнении не найдено убедительного свидетельства, что исключение дополнительной '
        'истории меняет возрастной вывод. Обе модели дают больший риск первого годового no_job для '
        'работавших на старте людей от 50 лет относительно людей младше 35 лет во всех трёх когортах '
        'и на всех горизонтах 1–3 года. Направление не меняется, а все девять приближённых '
        '95% интервалов изменения возрастной разницы включают ноль. Это не доказательство '
        'эквивалентности моделей: допустимый размер изменения не был заранее задан, интервалы имеют ненулевую ширину.', '',
        'Неизвестные ответы не позволяют без дополнительных предположений установить даже знак '
        'реализованной возрастной разницы во всей стартовой когорте. Все девять наблюдаемых диапазонов '
        'включают ноль и оба основных прогнозных контраста. Это ограничение проверки по данным, '
        'а не положительная валидация обеих моделей.', '',
        '## Что сравнивали', '',
        'D = риск(50+) − риск(<35); положительное значение означает больший риск у старшей группы. '
        'Риск — хотя бы один годовой no_job до горизонта среди работавших на старте; '
        'возможны выход на пенсию и другие причины отсутствия работы. Это не только увольнение, '
        'не причинный эффект возраста и не уровень безработицы. Возрастные группы фиксированы на старте.', '',
        'Две модели HGB: с дополнительной историей и отдельно обученная без неё. Их средние вероятности '
        'первого шага согласованы по всей когорте, а не отдельно по возрастам. Персональные прогнозы '
        'получены без будущих ответов. Основные траектории — точные ожидания при замороженных '
        'выплатах/часах и ежегодном изменении возраста и симулируемых состояний.', '',
        '## Основные результаты', '',
        'Все значения ниже в процентных пунктах. Δ — D(без истории) − D(с историей). '
        'Интервал Δ рассчитан из парных контрастов внутри каждого из 100 person-cluster переобучений; '
        'готовые интервалы отдельных групп не вычитались.', '',
        '| Старт | Горизонт, лет | D с историей | D без истории | Δ | 95% bootstrap-интервал Δ | Допустимая наблюдаемая разница D |',
        '|---|---|---|---|---|---|---|',
    ]
    for row in summary.itertuples():
        report.append(f'| {row.start_year} | {row.horizon} | {100*row.history_gap:.2f} | '
                      f'{100*row.no_history_gap:.2f} | {100*row.change:+.2f} | '
                      f'[{100*row.change_lower:+.2f}; {100*row.change_upper:+.2f}] | '
                      f'[{100*row.observed_gap_lower:+.2f}; {100*row.observed_gap_upper:+.2f}] |')
    largest = summary.loc[summary.change.abs().idxmax()]
    report.extend([
        '', f'Максимальное абсолютное изменение точечного контраста — {100*abs(largest.change):.2f} п.п. '
        f'(старт {int(largest.start_year)}, горизонт {int(largest.horizon)} года). '
        'Это наблюдаемый размер в данном эксперименте, не универсальная верхняя граница эффекта истории.', '',
        'По отдельности модельные возрастные контрасты положительны и в приближённых bootstrap-интервалах '
        'всех ячеек (age_contrast_summary.csv). Они характеризуют устойчивость обученного модельного '
        'вывода, а не устраняют неизвестность реализованных исходов.', '',
        '## Обновление выплат и часов', '',
        'В ранее рассчитанной альтернативе v4_updates направление возрастной разницы остаётся тем же '
        'во всех ячейках для обеих моделей. Это средние 40 парных Monte Carlo-повторов, '
        'а не точная рекурсия и не дополнительный bootstrap. Первый шаг совпадает, поскольку '
        'обновления происходят после него.', '',
        '| Старт | Горизонт | D с историей, обновление | D без истории, обновление | Δ при обновлении | Изменение Δ относительно frozen |',
        '|---|---|---|---|---|---|',
    ])
    for row in sens_summary.itertuples():
        report.append(f'| {row.start_year} | {row.horizon} | {100*row.history_updated_mean:.2f} | '
                      f'{100*row.no_history_matched_updated_mean:.2f} | {100*row.change_updated_mean:+.2f} | '
                      f'{100*row.change_update_effect_mean:+.2f} |')
    report.extend([
        '', 'Monte Carlo standard errors сохранены в update_sensitivity.csv. Их нельзя принимать '
        'за неопределённость обучения или неизвестных исходов. Совместное переобучение сценария '
        'обновления не проводилось.', '',
        '## Почему данные не определяют направление', '',
        'Для двух непересекающихся групп границы D равны '
        '[L_survival(<35) − U_survival(50+), U_survival(<35) − L_survival(50+)]. '
        'Использованы уточнённые v3_bounds с поздними no_job после пропуска. '
        'По неизвестным историям можно получить разные допустимые возрастные разницы. '
        'Численность и доли неизвестности сохранены в age_contrast_summary.csv; '
        'речь о конкретных невзвешенных когортах, не гарантированной оценке населения России.', '',
        'Реализованные границы не являются доверительными интервалами ожидаемых рисков. '
        'Совместимость прогнозного среднего с ними не доказывает точность; выход за них '
        'тоже не был бы самостоятельным статистическим тестом модели.', '',
        '## Ограничения вывода', '',
        '- Возрастной контраст выбран до нового расчёта, но после знакомства с предыдущими '
        'групповыми результатами. Это исследовательский, не проспективно подтверждающий анализ.',
        '- Девять ячеек зависимы, интервалы по 100 повторам приблизительны и не скорректированы '
        'на множественность. Неподтверждение различия не доказывает его отсутствия.',
        '- Переотбор по людям не является полной поправкой на домохозяйства, PSU и дизайн опроса. '
        'Неизвестные исходы не восстанавливаются bootstrap-повторами.',
        '- Преимущество истории в индивидуальном одношаговом прогнозе совместимо с отсутствием '
        'убедительного изменения конкретной возрастной разницы. Это разные задачи.', '',
        '## Решение после ограниченного анализа', '',
        'Не использовать этот эксперимент как положительное доказательство, что история '
        'меняет содержательный возрастной вывод. Не продолжать перебор групп ради изменения знака. '
        'Следующий шаг — обсудить с руководителем, достаточно ли статьи как эмпирического аудита '
        'чувствительности и пределов проверки. Если требуется подтверждённое изменение содержательного '
        'вывода или улучшение конкретной системы, текущий эксперимент такого результата не дал: '
        'постановку следует пересмотреть до новых больших расчётов.', '',
        '### Короткий текст для руководителя', '',
        '«Проверили один конкретный вывод: различие риска первого наблюдаемого отсутствия работы '
        'между работающими на старте людьми младше 35 и от 50 лет. На горизонтах 1–3 года '
        'модели с историей и без неё сохраняют одно направление возрастной разницы. '
        'Максимальное изменение оценки — около 1 п.п.; интервалы изменения включают ноль. '
        'Из-за неизвестных последующих ответов без дополнительных предположений не удаётся '
        'определить знак реализованной разницы во всей когорте. Поэтому аргумент, что история '
        'меняет именно этот практический вывод, не подтвердился. Предлагаю обсудить, '
        'достаточен ли вклад диагностики и границ валидации или стоит изменить постановку».', '',
        'Ограниченный анализ: 1/1 выполнен. Основной план 10/10, подготовительные дополнения 3/3; '
        'эти счётчики не означают готовность статьи к подаче.',
    ])
    (out / 'REPORT.md').write_text('\n'.join(report)+'\n')
    sources = [Path(__file__), Path(__file__).with_name('AGE_CONTRAST_PROTOCOL.md'),
               results / 'v3_bounds/raw_group_bounds.csv',
               results / 'v2/raw_rollout_repetitions.csv',
               results / 'v4_updates/raw_rollout_repetitions.csv']
    sources.extend(results / 'v5_multiyear_refit' / f'refit_{rep:03d}.csv' for rep in range(100))
    manifest = dict(bootstrap_reps=100, monte_carlo_reps=40,
                    checks=['paired complete keys', 'disjoint age groups and cohort sizes',
                            'matched first-step aggregate probabilities', 'saved first-step predictions',
                            'bounds toy exhaustive enumeration', 'first-step update identity'],
                    sha256={str(p.relative_to(Path(__file__).parent)) if p.is_relative_to(Path(__file__).parent) else str(p):
                            hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    (out / 'checks.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    print(summary[['start_year','horizon','history_gap','no_history_gap','change',
                   'change_lower','change_upper','observed_gap_lower','observed_gap_upper']].to_string(index=False))
    print('Checks passed. All saved results are group aggregates.')


if __name__ == '__main__':
    main()
