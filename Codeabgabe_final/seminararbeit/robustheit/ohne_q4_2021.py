"""DE-LU sensitivity check for Section 5.4: exclude deliveries from October through December 2021."""

import argparse

import numpy as np

from seminararbeit.dateien import json_write, npz_write
from seminararbeit.pfade import ZEITVERGLEICH, sha256
from seminararbeit.robustheit.gemeinsam import points, read_json
from seminararbeit.zeitvergleich import bootstrap
from seminararbeit.zeitvergleich.kontraste import collect_results
from seminararbeit.zeitvergleich.modell import VARIABLES, make_design
from seminararbeit.zeitvergleich.stichprobe import (
    INDEX_NAMES, LABELS, OUTPUT as BASE, PERIODS, aggregate_period, approved_raw_data, describe_period,
)

OUTPUT = ZEITVERGLEICH / 'robustheit_ohne_q4_2021' / 'ergebnisse'
CUTOFF = '2021-10-01'
PERIOD_LABELS = {**LABELS, 'early': 'January 2019–September 2021'}


def prepare_models():
    """Recompute load cutoffs from complete delivery windows through September 2021."""
    values, source = approved_raw_data()
    start = PERIODS['early'][0]
    frames, calendar = aggregate_period(values, start, CUTOFF)
    sample = describe_period('early', frames)
    sample.update(label=PERIOD_LABELS['early'], end_exclusive=CUTOFF)
    baseline = {model['key']: model for model in read_json(BASE / 'modelle.json')}
    models = []
    for index, frame in frames.items():
        model, matrix, outcome, positions = make_design(frame, 'early', index, 'nonlinear', len(calendar))
        original = baseline[model['key']]
        n = model['observations']
        assert model['terms'] == original['terms']
        assert model['dates'] == [day for day in original['dates'] if day < CUTOFF]
        assert model['cuts_gw'] == sample['indices'][index]['load_cutoffs_gw']
        controls = [j for j, term in enumerate(model['terms']) if not term.startswith(VARIABLES)]
        path = BASE / 'designs' / (model['key'] + '.npz')
        with np.load(path) as saved:
            np.testing.assert_array_equal(matrix[:, controls], saved['matrix'][:n, controls])
            np.testing.assert_array_equal(outcome, saved['outcome'][:n])
            np.testing.assert_array_equal(positions, saved['calendar_positions'][:n])
        target = OUTPUT / 'designs' / path.name
        npz_write(target, matrix=matrix, outcome=outcome, calendar_positions=positions)
        json_write(target.with_suffix('.json'), model)
        models.append(model)
        sample['indices'][index].update(main_model_rows=original['observations'],
                                         main_load_cutoffs_gw=original['cuts_gw'])
    json_write(OUTPUT / 'stichprobe.json', dict(early=sample, late=PERIODS['late'],
               timezone='Europe/Berlin', late_reused_from_main=True, source=source))
    return models


def load_draws(model):
    if model['period'] == 'late':
        return bootstrap.load_draws(model)
    return bootstrap.load_draws(model, OUTPUT / bootstrap.BOOTSTRAP_DIRECTORY, OUTPUT)


def collect():
    """Calculate the same 48 contrasts and compare them with the main estimates."""
    baseline_points = read_json(BASE / 'punktschaetzungen.json')
    baseline_models = {model['key']: model for model in read_json(BASE / 'modelle.json')}
    points_path = OUTPUT / 'punktschaetzungen.json'
    fitted = read_json(points_path)
    for index in INDEX_NAMES:
        key = f'late_{index}_nonlinear'
        model = baseline_points[key]
        assert model['fingerprint'] == baseline_models[key]['fingerprint']
        fitted[key] = model
    json_write(points_path, fitted)

    def contrast_key(row):
        return tuple(row[field] for field in ('comparison', 'index', 'variable', 'group', 'target'))

    results = collect_results(OUTPUT, load_draws, PERIOD_LABELS)
    baseline_path = BASE / 'zeitvergleich_ergebnisse.json'
    baseline = {contrast_key(row): row for row in read_json(baseline_path)['comparisons']
                if row['model'] == 'nonlinear'}
    rows = []
    for contrast in results['comparisons']:
        original = baseline[contrast_key(contrast)]
        if contrast['comparison'] == 'time_change':
            assert contrast['late'] == original['late']
        rows.append(dict(**contrast, main_estimate=original['estimate'], main_ci90=original['ci90'],
                         main_p_bootstrap=original['p_bootstrap'],
                         estimate_minus_main=contrast['estimate'] - original['estimate']))
    assert len(rows) == len(baseline) == 48
    json_write(OUTPUT / 'vergleich_mit_hauptlauf.json',
               dict(cutoff_berlin=CUTOFF, baseline_sha256=sha256(baseline_path),
                    periods=PERIOD_LABELS, comparisons=rows))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('run', 'collect'))
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args(argv)
    if args.stage == 'run':
        models = prepare_models()
        points(models, OUTPUT, VARIABLES)
        bootstrap.ensure_resamples(models, OUTPUT, ('early',))
        bootstrap.run_bootstrap(models, args.workers, OUTPUT)
    collect()
