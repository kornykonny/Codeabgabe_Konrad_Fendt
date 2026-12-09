"""Median and Q90–Q10 spread contrasts over time and between Peak and Off-peak."""
import json

import numpy as np

from seminararbeit.dateien import json_write
from seminararbeit.pfade import sha256
from seminararbeit.statistik.lastgruppen import matlab_quantile
from seminararbeit.zeitvergleich.bootstrap import (
    BLOCK_LENGTH, REPETITIONS, load_draws, percentile_profile,
)
from seminararbeit.zeitvergleich.modell import GROUPS, VARIABLES
from seminararbeit.zeitvergleich.stichprobe import INDEX_NAMES, LABELS, MAIN_PERIODS, OUTPUT


# Basic bootstrap interval. The results tables report pointwise 90% intervals (Section 4.3).
def basic_interval(estimate, draws, level):
    """Reflect the empirical bootstrap quantiles around the point estimate."""
    tail = (1 - level) / 2
    bounds = matlab_quantile(np.asarray(draws), [tail, 1 - tail], axis=0)
    return [float(2 * estimate - bounds[1]), float(2 * estimate - bounds[0])]


# Two-sided unadjusted p-value from the centred bootstrap errors (Section 4.3).
def bootstrap_pvalue(estimate, draws):
    """Calculate the two-sided p-value from the empirical tail proportions."""
    errors = np.asarray(draws) - estimate
    # Equal-tail inversion of the centered/basic bootstrap distribution under H0=0.
    left = np.mean(errors <= estimate)
    right = np.mean(errors >= estimate)
    return float(min(1., 2 * min(left, right)))


def summarize_scalar(estimate, draws):
    return dict(estimate=float(estimate), ci90=basic_interval(estimate, draws, .90),
                ci95=basic_interval(estimate, draws, .95), ci99=basic_interval(estimate, draws, .99),
                p_bootstrap=bootstrap_pvalue(estimate, draws))


# Calculate the 48 primary contrasts and 72 supplementary within-period tests (Sections 4.2 and 5.1–5.4).
def collect_results(output=OUTPUT, draw_loader=load_draws, period_labels=LABELS):
    """Subtract coefficients within each draw and save the contrasts and within-period tests."""
    points = json.loads((output / 'punktschaetzungen.json').read_text(encoding='utf-8'))
    path = output / 'zeitvergleich_ergebnisse.json'
    estimates = {}
    for key, model in points.items():
        if model['period'] not in MAIN_PERIODS:
            continue
        draws = draw_loader(model)
        point = np.asarray(model['coefficients'])
        targets = {}
        for variable in VARIABLES:
            suffixes = ('',) if model['model'] == 'linear' else tuple('_' + group for group in GROUPS)
            for suffix in suffixes:
                term = variable + suffix
                j = model['terms'].index(term)
                # Q50 slope and the Q90 slope minus the Q10 slope (Section 4.2 (eq:median-spread)).
                targets[term] = {
                    'median': dict(point=float(point[4, j]), draws=draws[5][:, j]),
                    'spread': dict(point=float(point[8, j] - point[0, j]), draws=draws[9][:, j] - draws[1][:, j]),
                }
        estimates[key] = dict(model=model, point=point, draws=draws, targets=targets)
    comparisons = []
    for model_name in ('linear', 'nonlinear'):
        if f'early_daily_{model_name}' not in estimates:
            continue
        suffixes = ('',) if model_name == 'linear' else tuple('_' + group for group in GROUPS)
        for variable in ('wind_gw', 'solar_gw'):
            for suffix in suffixes:
                term = variable + suffix
                for target in ('median', 'spread'):
                    changes = {}
                    for index in INDEX_NAMES:
                        early = estimates[f'early_{index}_{model_name}']['targets'][term][target]
                        late = estimates[f'late_{index}_{model_name}']['targets'][term][target]
                        # 2023–2025 minus 2019–2021 for each index (Sections 5.1–5.3 (eq:period-window-contrasts)).
                        point, boot = late['point'] - early['point'], late['draws'] - early['draws']
                        changes[index] = dict(point=point, draws=boot)
                        comparisons.append(dict(comparison='time_change', index=index, model=model_name,
                            variable=variable, group=suffix.lstrip('_') or 'all', target=target,
                            early=early['point'], late=late['point'], **summarize_scalar(point, boot)))
                    # Subtract the Off-peak period contrast from the Peak period contrast (Section 5.4).
                    point = changes['peak']['point'] - changes['offpeak']['point']
                    boot = changes['peak']['draws'] - changes['offpeak']['draws']
                    comparisons.append(dict(comparison='difference_of_time_changes', index='peak_minus_offpeak',
                        model=model_name, variable=variable, group=suffix.lstrip('_') or 'all', target=target,
                        **summarize_scalar(point, boot)))
    primary = [row for row in comparisons if row['model'] == 'nonlinear']
    assert len(primary) == 48
    serializable = {}
    for key, item in estimates.items():
        model, draws = item['model'], item['draws']
        serializable[key] = dict(**model, **percentile_profile(draws),
                                 target_summaries={term: {target: summarize_scalar(t['point'], t['draws'])
                                                        for target, t in targets.items()}
                                                   for term, targets in item['targets'].items()})
    results = dict(
        primary_periods=[period_labels[period] for period in MAIN_PERIODS],
        bootstrap_repetitions=REPETITIONS,
        bootstrap_selection='First 1,000 draws in generation order within each period and quantile',
        block_length_calendar_days=BLOCK_LENGTH,
        covariance_rule='Shared across windows and models within each period and quantile; independent across quantiles and periods',
        contrast_intervals='Basic/bootstrap-error intervals, pointwise 90/95/99 percent; centered equal-tail test of contrast=0 using empirical tail proportions',
        thresholds='Conditional on empirical 10/90 load cutoffs; no re-estimation of cutoffs in bootstrap',
        primary_test_family='48 nonlinear-model contrasts: 36 within-index time changes and 12 differences of peak/offpeak time changes; two-sided unadjusted bootstrap p-values and pointwise basic intervals',
        comparisons=comparisons, models=serializable)
    json_write(path, results)
    # Within-period tests from the load-dependent models (Sections 5.1–5.3 and Appendix B).
    rows = []
    for model in serializable.values():
        if model['period'] not in MAIN_PERIODS or model['model'] != 'nonlinear':
            continue
        for term, summaries in model['target_summaries'].items():
            variable, group = term.rsplit('_', 1)
            if variable in ('wind_gw', 'solar_gw'):
                for target, summary in summaries.items():
                    rows.append(dict(period=model['period'], index=model['index'], variable=variable,
                                     group=group, target=target, **summary))
    assert len(rows) == 72
    json_write(output / 'einzelzeitraeume.json', dict(
        source_sha256=sha256(path), bootstrap_repetitions=REPETITIONS,
        role='Supplementary unadjusted within-period tests', rows=rows))
    return results
