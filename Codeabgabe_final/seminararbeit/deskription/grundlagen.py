"""Helpers for descriptive statistics and plots."""
import hashlib
import json
import math
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from seminararbeit.pfade import ROOT

HERE = ROOT / 'analyse/zeitvergleich_2019_2025/eda'
PROJECT = ROOT
STUDY = HERE.parent
RESULTS = STUDY / 'ergebnisse'
OUT = HERE / 'output'
FIGURES = PROJECT / 'outputs/figures'
PERIODS = ('early', 'late')
INDICES = ('daily', 'peak', 'offpeak')
LABELS = {'early': '2019–2021', 'late': '2023–2025', 'daily': 'Daily', 'peak': 'Peak', 'offpeak': 'Off-peak'}
VARIABLES = ('price_eur_mwh', 'load_gw', 'wind_gw', 'solar_gw')
FORECASTS = VARIABLES[1:]
COLORS = {'early': '#255C83', 'late': '#AC551C'}
FONT = '#222222'
from seminararbeit.statistik.lastgruppen import matlab_quantile


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False,
                               allow_nan=False) + '\n', encoding='utf-8')


def manual_hazen(values, probabilities):
    """Independent sorted-position interpolation, rather than np.quantile."""
    ordered = sorted(float(x) for x in values)
    positions = [(i + .5) / len(ordered) for i in range(len(ordered))]
    return np.interp(probabilities, positions, ordered)


def describe(values):
    values = np.asarray(values, dtype=float)
    assert np.isfinite(values).all()
    quantiles = matlab_quantile(values, [.1, .5, .9])
    np.testing.assert_allclose(quantiles, manual_hazen(values, [.1, .5, .9]),
                               atol=1e-10, rtol=1e-12)
    mean = math.fsum(float(x) for x in values) / len(values)
    sd = math.sqrt(math.fsum((float(x) - mean)**2 for x in values) / (len(values) - 1))
    np.testing.assert_allclose([mean, sd], [values.mean(), values.std(ddof=1)],
                               atol=1e-10, rtol=1e-12)
    return dict(n=len(values), mean=mean, sd=sd, minimum=float(min(values)),
                p10=float(quantiles[0]), p50=float(quantiles[1]),
                p90=float(quantiles[2]), maximum=float(max(values)),
                p90_minus_p10=float(quantiles[2] - quantiles[0]))


# Read saved index series and verify samples and load cutoffs (Section 3.6 and Appendix A).
def load_samples():
    models = {model['key']: model for model in json.loads((RESULTS / 'modelle.json').read_text(encoding='utf-8'))}
    summaries, samples, files, checks = {}, {}, {}, []
    for index in INDICES:
        for period in PERIODS:
            key = period + '_' + index
            path = RESULTS / f'index_{key}.json'
            frame = pd.read_json(path, orient='table')
            sample = frame.loc[frame.eligible_model_row].copy()
            dates = sample.index.strftime('%Y-%m-%d').tolist()
            linear, nonlinear = (models[key + '_' + name] for name in ('linear', 'nonlinear'))
            assert dates == linear['dates'] == nonlinear['dates']
            assert len(sample) == linear['observations'] == nonlinear['observations']
            assert sample[VARIABLES[0]].notna().all()
            for model in (linear, nonlinear):
                design_path = RESULTS / 'designs' / (model['key'] + '.npz')
                with np.load(design_path) as design:
                    np.testing.assert_allclose(design['outcome'], sample.price_eur_mwh,
                                               rtol=1e-12, atol=1e-10)
                    np.testing.assert_array_equal(design['calendar_positions'], sample.calendar_position)
                    for var in FORECASTS:
                        if model['model'] == 'linear':
                            reconstructed = design['matrix'][:, model['terms'].index(var)]
                        else:
                            columns = [model['terms'].index(var + '_' + group)
                                       for group in ('low', 'middle', 'high')]
                            reconstructed = design['matrix'][:, columns].sum(axis=1)
                        np.testing.assert_allclose(reconstructed, sample[var],
                                                   rtol=1e-12, atol=1e-10)
                files[design_path.relative_to(PROJECT).as_posix()] = sha(design_path)
            cuts = np.asarray(nonlinear['cuts_gw'])
            complete = frame.loc[frame.complete_day, 'load_gw'].to_numpy()
            np.testing.assert_allclose(cuts, manual_hazen(complete, [.1, .9]),
                                       rtol=1e-12, atol=1e-10)
            # [lower cutoff, upper cutoff): exactly the existing right-side rule.
            groups = np.searchsorted(cuts, sample.load_gw.to_numpy(), side='right')
            counts = {name: int((groups == i).sum())
                      for i, name in enumerate(('low', 'middle', 'high'))}
            assert counts == nonlinear['group_counts']
            stats = {var: describe(sample[var]) for var in VARIABLES}
            stats['price_eur_mwh']['negative_count'] = int((sample.price_eur_mwh < 0).sum())
            stats['price_eur_mwh']['negative_share_percent'] = 100 * int((sample.price_eur_mwh < 0).sum()) / len(sample)
            summaries[key] = dict(index=index, period=period, n=len(sample),
                                  first_date=dates[0], last_date=dates[-1],
                                  load_cutoffs_gw=cuts.tolist(), group_counts=counts,
                                  complete_observations_before_lags=len(complete),
                                  statistics=stats)
            samples[key] = sample
            files[path.relative_to(PROJECT).as_posix()] = sha(path)
            checks.append(dict(sample=key, n=len(sample), dates_and_designs_match=True,
                               original_cutoffs_and_group_counts_match=True,
                               independent_statistics_match=True))
    files[(RESULTS / 'modelle.json').relative_to(PROJECT).as_posix()] = sha(RESULTS / 'modelle.json')
    return summaries, samples, files, checks


def plot_style():
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Latin Modern Roman', 'DejaVu Serif'],
                         'font.size': 9, 'text.color': FONT, 'axes.labelcolor': FONT,
                         'xtick.color': '#4B4B4B', 'ytick.color': '#4B4B4B',
                         'axes.linewidth': .5, 'svg.fonttype': 'path', 'pdf.fonttype': 42,
                         'figure.facecolor': 'white', 'axes.facecolor': 'white',
                         'savefig.facecolor': 'white', 'axes.unicode_minus': True})


def save_figure(fig, stem):
    # Fixed physical dimensions are retained across formats (no tight crop).
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / (stem + '.png'), dpi=300)
    plt.close(fig)
