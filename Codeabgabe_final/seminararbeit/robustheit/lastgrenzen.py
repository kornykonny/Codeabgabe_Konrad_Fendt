"""Approved load-threshold sensitivity; read main study, write only separate results."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import multiprocessing

import numpy as np
import pandas as pd

from seminararbeit.zeitvergleich import modell, bootstrap as draw_cache
from seminararbeit.robustheit.gemeinsam import (
    read_json, stamp, fingerprint, protected_state, points, bootstrap_one,
)
from seminararbeit.zeitvergleich.kontraste import summarize_scalar
from seminararbeit.zeitvergleich.stichprobe import PROJECT, INDEX_NAMES, MAIN_PERIODS, PERIODS, LABELS, prepare
from seminararbeit.dateien import json_write, npz_write
from seminararbeit.statistik.lastgruppen import matlab_quantile, load_groups
from seminararbeit.pfade import sha256
from seminararbeit.statistik.quantilregression import fit_qr

from seminararbeit.pfade import LASTGRENZEN as OUT, ZEITVERGLEICH

BASE = ZEITVERGLEICH / 'ergebnisse'
THRESHOLDS = {'t15_85': (.15, .85), 't20_80': (.20, .80)}
B = draw_cache.REPETITIONS
Q = draw_cache.BOOTSTRAP_QUANTILE_NUMBERS
GROUPS = modell.GROUPS
VARIABLES = modell.VARIABLES


# Build the P15/P85 and P20/P80 variants on the same estimation samples (Section 4.4).
def prepare_models():
    """Replace P10/P90 with P15/P85 or P20/P80 on the same estimation sample."""
    OUT.mkdir(parents=True, exist_ok=True)
    protected = protected_state()
    baseline = {m['key']: m for m in read_json(BASE / 'modelle.json')}
    periods, calendars, _ = prepare(save=False)
    source_hashes, models = {}, []
    checked_base = 0
    for period in MAIN_PERIODS:
        for index in INDEX_NAMES:
            source = BASE / f'index_{period}_{index}.json'
            source_hashes[source.name] = sha256(source)
            frame = periods[period][index]
            n = len(calendars[period])
            original, X0, y, positions = modell.make_design(frame, period, index, 'nonlinear', n)
            key0 = original['key']
            assert original['fingerprint'] == baseline[key0]['fingerprint']
            with np.load(BASE / 'designs' / (key0 + '.npz')) as saved:
                np.testing.assert_array_equal(X0, saved['matrix'])
                np.testing.assert_array_equal(y, saved['outcome'])
                np.testing.assert_array_equal(positions, saved['calendar_positions'])
            checked_base += 1
            keep = frame.eligible_model_row.to_numpy()
            for variant, probabilities in THRESHOLDS.items():
                cuts = matlab_quantile(frame.loc[frame.complete_day, 'load_gw'].to_numpy(), probabilities)
                groups = load_groups(frame.load_gw.to_numpy(), cuts)[keep]
                X = X0.copy()
                fundamental_cols = []
                for variable in VARIABLES:
                    values = frame[variable].to_numpy()[keep]
                    for g, group in enumerate(GROUPS):
                        j = original['terms'].index(variable + '_' + group)
                        X[:, j] = values * (groups == g)
                        fundamental_cols.append(j)
                    block = [original['terms'].index(variable + '_' + group) for group in GROUPS]
                    np.testing.assert_allclose(X[:, block].sum(axis=1), values, atol=1e-12)
                unchanged = [j for j in range(X.shape[1]) if j not in fundamental_cols]
                np.testing.assert_array_equal(X[:, unchanged], X0[:, unchanged])
                assert np.isfinite(X).all() and np.linalg.matrix_rank(X) == X.shape[1]
                spec = dict(period=period, index=index, variant=variant,
                            terms=original['terms'], cuts=cuts.tolist(), dates=original['dates'])
                metadata = dict(**{k: v for k, v in original.items()
                                   if k not in ('key', 'fingerprint', 'cuts_gw', 'group_counts')},
                                key=key0 + '_' + variant, base_key=key0, variant=variant,
                                threshold_probabilities=list(probabilities), cuts_gw=cuts.tolist(),
                                group_counts={g: int((groups == i).sum()) for i, g in enumerate(GROUPS)},
                                fingerprint=fingerprint(X, y, positions, spec),
                                base_fingerprint=original['fingerprint'])
                npz_write(OUT / 'designs' / (metadata['key'] + '.npz'),
                          matrix=X, outcome=y, calendar_positions=positions)
                json_write(OUT / 'designs' / (metadata['key'] + '.json'), metadata)
                models.append(metadata)
    resamples = {}
    for period in MAIN_PERIODS:
        for q in Q:
            path = draw_cache.resample_path(period, q)
            with np.load(path) as a:
                starts = a['block_starts']
            assert starts.shape[0] >= B
            manifest = read_json(path.with_suffix('.json'))
            assert manifest['block_length'] == draw_cache.BLOCK_LENGTH and manifest['quantile'] == q / 10
            resamples[path.stem] = dict(path=path.relative_to(PROJECT).as_posix(), sha256=sha256(path))
    json_write(OUT / 'modelle.json', models)
    json_write(OUT / 'vorpruefung.json', dict(checked_utc=stamp(), status='passed',
               baseline_designs_reproduced=checked_base, variants=len(models),
               unchanged_outcomes_dates_controls_lags=True, source_index_hashes=source_hashes,
               resamples=resamples, reused_main_resamples=True, new_raw_data_queries=0,
               planned_point_fits=108, planned_bootstrap_fits=len(models) * len(Q) * B))
    assert protected_state() == protected
    print(json.dumps(dict(preflight='passed', baseline_designs=checked_base, variants=len(models))), flush=True)
    return models


def bootstrap(models, workers):
    tasks = [(m, q) for m in models for q in Q]
    tasks.sort(key=lambda x: (x[0]['variant'], x[1], x[0]['period'], x[0]['index']))
    context = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        jobs = [pool.submit(bootstrap_one, m, q, OUT) for m, q in tasks]
        for done, future in enumerate(as_completed(jobs), 1):
            result = future.result()
            json_write(OUT / 'laufstatus.json', dict(updated_utc=stamp(), phase='bootstrap',
                complete_jobs=done, total_jobs=len(tasks), latest=result))
            print(json.dumps(dict(complete_jobs=done, total_jobs=len(tasks), latest=result)), flush=True)


def target_values(points_map, metadata):
    targets = {}
    profiles = {}
    for model in metadata:
        key = model['key']
        point = np.asarray(points_map[key]['coefficients'])
        assert points_map[key]['fingerprint'] == model['fingerprint']
        draws = draw_cache.load_draws(model, OUT / draw_cache.BOOTSTRAP_DIRECTORY)
        profiles[key] = dict(**points_map[key], **draw_cache.percentile_profile(draws))
        for variable in ('wind_gw', 'solar_gw'):
            for group in GROUPS:
                j = model['terms'].index(variable + '_' + group)
                common = (model['variant'], model['period'], model['index'], variable, group)
                targets[common + ('median',)] = (point[4, j], draws[5][:, j])
                targets[common + ('spread',)] = (point[8, j] - point[0, j], draws[9][:, j] - draws[1][:, j])
    return targets, profiles


# Calculate and check the primary contrasts for alternative load cutoffs (Section 5.4 and Appendix B).
def collect_and_validate(models):
    """Compare median and spread coefficients under each cutoff variant and verify the inference."""
    protected = protected_state()
    jobs = len(models) * len(Q)
    points_map = read_json(OUT / 'punktschaetzungen.json')
    targets, profiles = target_values(points_map, models)
    singles, comparisons = [], []
    checked_intervals = 0

    def summary(point, draws):
        nonlocal checked_intervals
        result = summarize_scalar(point, draws)
        errors = draws - point
        for level in (.9, .95, .99):
            qlo, qhi = np.quantile(errors, [(1 - level) / 2, (1 + level) / 2], method='hazen')
            np.testing.assert_allclose(result['ci' + str(round(level * 100))], [point - qhi, point - qlo], atol=1e-10)
            checked_intervals += 1
        smaller_tail = min(np.count_nonzero(errors <= point), np.count_nonzero(errors >= point))
        expected_p = min(1., 2 * smaller_tail / B)
        assert abs(result['p_bootstrap'] - expected_p) < 1e-12
        return result

    for (variant, period, index, variable, group, goal), (point, draws) in targets.items():
        singles.append(dict(variant=variant, period=period, index=index, variable=variable,
                            group=group, target=goal, **summary(point, draws)))
    for variant in THRESHOLDS:
        for variable in ('wind_gw', 'solar_gw'):
            for group in GROUPS:
                for goal in ('median', 'spread'):
                    changes = {}
                    for index in INDEX_NAMES:
                        early, a = targets[(variant, 'early', index, variable, group, goal)]
                        late, b = targets[(variant, 'late', index, variable, group, goal)]
                        point, boot = late - early, b - a
                        changes[index] = (point, boot)
                        comparisons.append(dict(variant=variant, comparison='time_change',
                            index=index, variable=variable, group=group, target=goal,
                            early=float(early), late=float(late), **summary(point, boot)))
                    p, bp = changes['peak']
                    o, bo = changes['offpeak']
                    comparisons.append(dict(variant=variant, comparison='difference_of_time_changes',
                        index='peak_minus_offpeak', variable=variable, group=group, target=goal,
                        **summary(p - o, bp - bo)))
    assert len(singles) == 144 and len(comparisons) == 96
    json_write(OUT / 'robustheit_ergebnisse.json', dict(created_utc=stamp(),
        variants=THRESHOLDS, model_count=12, point_fits=108, bootstrap_fits=jobs * B,
        bootstrap_repetitions=B, bootstrap_selection='First 1,000 draws for each period and quantile',
        block_length_calendar_days=14, shared_main_resamples=True,
        inference='Supplementary unadjusted two-sided p-values and pointwise basic intervals; primary48 unchanged',
        models=profiles, within_period=singles, comparisons=comparisons))

    gaps, primal_gaps, fundamental_diffs = [], [], []
    for model in models:
        for diagnostic in points_map[model['key']]['diagnostics']:
            gaps.append(diagnostic['relative_objective_gap'])
            if 'primal_loss_gap' in diagnostic:
                primal_gaps.append(diagnostic['primal_loss_gap'])
                fundamental_diffs.append(diagnostic['primal_max_fundamental_difference'])
        for q in Q:
            status = read_json(OUT / draw_cache.BOOTSTRAP_DIRECTORY / (model['key'] + '_q' + str(q) + '.json'))
            gaps.append(status['max_relative_objective_gap'])
            with np.load(draw_cache.resample_path(model['period'], q)) as a:
                starts = a['block_starts']
            with np.load(OUT / 'designs' / (model['key'] + '.npz')) as a:
                positions = a['calendar_positions']
            for b in (0, B // 2, B - 1):
                sequence = np.concatenate([np.arange(s, s + 14) for s in starts[b].astype(int)])[:model['calendar_length']]
                weights = np.bincount(sequence, minlength=model['calendar_length'])[positions]
                assert status['effective_rows_min'] <= weights.sum() <= status['effective_rows_max']
    assert protected_state() == protected
    assert len(primal_gaps) == 36
    validation = dict(checked_utc=stamp(), status='passed', point_fits=108,
        independent_primal_point_checks=36, bootstrap_jobs=jobs, bootstrap_fits=jobs * B,
        supplementary_within_period_targets=144, supplementary_contrasts=96,
        intervals_independently_checked=checked_intervals,
        max_relative_objective_gap=max(gaps), max_primal_loss_gap=max(primal_gaps),
        max_primal_fundamental_difference=max(fundamental_diffs),
        protected_source_files_unchanged=len(protected), main_resamples_reused=True,
        statistical_primary_family_modified=False)
    json_write(OUT / 'validierung.json', validation)
    json_write(OUT / 'laufstatus.json', dict(updated_utc=stamp(), phase='complete', complete_jobs=jobs, total_jobs=jobs))
    print(json.dumps(validation), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('preflight', 'run', 'collect'))
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args(argv)
    if args.stage in ('preflight', 'run'):
        models = prepare_models()
        if args.stage == 'preflight':
            return
        points(models, OUT, VARIABLES)
        bootstrap(models, args.workers)
    else:
        models = read_json(OUT / 'modelle.json')
    collect_and_validate(models)


if __name__ == '__main__':
    main()
