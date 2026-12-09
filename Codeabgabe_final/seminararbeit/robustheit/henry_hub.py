"""Approved Henry Hub sensitivity with unchanged main samples and shared resamples."""
from __future__ import annotations
import argparse
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import date, timedelta
import json
import multiprocessing
import numpy as np

from seminararbeit.zeitvergleich import modell, bootstrap as draw_cache
from seminararbeit.zeitvergleich.kontraste import summarize_scalar
from seminararbeit.robustheit import gemeinsam as engine
from seminararbeit.zeitvergleich.stichprobe import PROJECT, INDEX_NAMES, MAIN_PERIODS, prepare
from seminararbeit.dateien import json_write, npz_write
from seminararbeit.statistik.lastgruppen import load_groups
from seminararbeit.pfade import sha256

from seminararbeit.pfade import HENRY_HUB as OUT, ZEITVERGLEICH

BASE = ZEITVERGLEICH / 'ergebnisse'
SOURCE = PROJECT / 'daten/fred'
B, Q = draw_cache.REPETITIONS, draw_cache.BOOTSTRAP_QUANTILE_NUMBERS


GAS_VARIABLES = modell.VARIABLES + ('gas_lag_eur_mmbtu',)


def observations(filename, variable):
    path = SOURCE / filename
    provenance = engine.read_json(path.with_name(path.name + '_nachweis.json'))
    assert sha256(path) == provenance['sha256']
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    date_key = 'observation_date' if 'observation_date' in rows[0] else 'DATE'
    observed = [(row[date_key], float(row[variable])) for row in rows
                if row[variable] not in ('', '.', 'NaN')]
    assert len(observed) == len({day for day, _ in observed})
    assert all(np.isfinite(value) and value > 0 for _, value in observed)
    return dict(observed), provenance


# Find the latest gas price or exchange rate dated on or before the preceding calendar day (Section 4.4).
def last_observed(series, target):
    """Find the latest available observation on or before the target date."""
    days = sorted(series)
    position = bisect_right(days, target) - 1
    if position < 0:
        raise ValueError('No preceding observation for ' + target)
    day = days[position]
    assert day <= target and (position == len(days) - 1 or days[position + 1] > target)
    return day, series[day]


# Add Henry Hub in EUR/MMBtu with a separate slope for each load group (Section 4.4).
def prepare_models():
    """Add the previously determined gas price in EUR/MMBtu to the baseline matrices."""
    decision = engine.read_json(SOURCE / 'KALENDERENTSCHEIDUNG.json')
    assert decision['calendar_rule_approved'] is True
    OUT.mkdir(parents=True, exist_ok=True)
    protected = engine.protected_state()
    gas, gas_source = observations('henry_hub_dhhngsp_2018_2025.csv', 'DHHNGSP')
    fx, fx_source = observations('fred_dexuseu_2018_2025.csv', 'DEXUSEU')
    # Calendar boundary check: a large later value must not enter the previous-day lookup.
    sample = {'2023-01-05': 2., '2023-01-06': 3., '2023-01-09': 100.}
    assert last_observed(sample, '2023-01-08') == ('2023-01-06', 3.)
    assert last_observed(sample, '2023-01-06') == ('2023-01-06', 3.)
    periods, calendars, _ = prepare(save=False)
    baseline = {m['key']: m for m in engine.read_json(BASE / 'modelle.json')}
    models, calendar_rows, lookup = [], [], {}
    for period in MAIN_PERIODS:
        for stamp in calendars[period].index:
            current = stamp.date()
            previous = (current - timedelta(days=1)).isoformat()
            gas_day, usd = last_observed(gas, previous)
            fx_day, rate = last_observed(fx, previous)
            eur = usd / rate
            lookup[(period, current.isoformat())] = eur
            calendar_rows.append(dict(period=period, delivery_day=current.isoformat(),
                gas_observation_day=gas_day, fx_observation_day=fx_day,
                gas_usd_per_mmbtu=usd, usd_per_eur=rate, gas_lag_eur_per_mmbtu=eur))
        for index in INDEX_NAMES:
            frame = periods[period][index]
            for model_name in ('linear', 'nonlinear'):
                original, X0, y, positions = modell.make_design(
                    frame, period, index, model_name, len(calendars[period]))
                assert original['fingerprint'] == baseline[original['key']]['fingerprint']
                with np.load(BASE / 'designs' / (original['key'] + '.npz')) as saved:
                    np.testing.assert_array_equal(X0, saved['matrix'])
                    np.testing.assert_array_equal(y, saved['outcome'])
                    np.testing.assert_array_equal(positions, saved['calendar_positions'])
                values = np.array([lookup[(period, day)] for day in original['dates']])
                assert np.isfinite(values).all()
                if model_name == 'nonlinear':
                    keep = frame.eligible_model_row.to_numpy()
                    groups = load_groups(frame.load_gw.to_numpy(), original['cuts_gw'])[keep]
                    extra = np.column_stack([values * (groups == g) for g in range(3)])
                    extra_names = ['gas_lag_eur_mmbtu_' + g for g in modell.GROUPS]
                    np.testing.assert_allclose(extra.sum(axis=1), values, atol=1e-12)
                else:
                    extra, extra_names = values[:, None], ['gas_lag_eur_mmbtu']
                X = np.column_stack([X0, extra])
                assert np.linalg.matrix_rank(X) == X.shape[1]
                spec = dict(base_fingerprint=original['fingerprint'], terms=original['terms'] + extra_names,
                            source_hashes=[gas_source['sha256'], fx_source['sha256']], calendar=decision)
                model = dict(**{k: v for k, v in original.items() if k not in ('key', 'fingerprint', 'terms', 'regressors')},
                             key=original['key'] + '_henry_hub', base_key=original['key'],
                             terms=spec['terms'], regressors=X.shape[1],
                             base_fingerprint=original['fingerprint'],
                             fingerprint=engine.fingerprint(X, y, positions, spec))
                npz_write(OUT / 'designs' / (model['key'] + '.npz'), matrix=X, outcome=y, calendar_positions=positions)
                json_write(OUT / 'designs' / (model['key'] + '.json'), model)
                models.append(model)
    json_write(OUT / 'gas_kalenderzuordnung.json', calendar_rows)
    json_write(OUT / 'modelle.json', models)
    json_write(OUT / 'vorpruefung.json', dict(status='passed', checked_utc=engine.stamp(),
        baseline_designs_reproduced=12, unchanged_model_samples=True, observations_after_previous_calendar_day_used=0,
        data_sources=[gas_source, fx_source], calendar_decision=decision, gas_unit='EUR per million BTU',
        independent_reference_case_checks=2, new_model_count=12,
        planned_point_fits=108, planned_bootstrap_fits=len(models) * len(Q) * B))
    assert engine.protected_state() == protected
    print(json.dumps(dict(gas_preflight='passed', unchanged_samples=12, variants=12)), flush=True)
    return models


def run_bootstrap(models, workers):
    tasks = [(m, q) for m in models for q in Q]
    tasks.sort(key=lambda item: (item[0]['model'] != 'nonlinear', item[1], item[0]['period'], item[0]['index']))
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = [pool.submit(engine.bootstrap_one, m, q, OUT) for m, q in tasks]
        for done, future in enumerate(as_completed(futures), 1):
            result = future.result()
            json_write(OUT / 'laufstatus.json', dict(updated_utc=engine.stamp(), phase='bootstrap',
                        complete_jobs=done, total_jobs=len(tasks), latest=result))
            print(json.dumps(dict(complete_jobs=done, total_jobs=len(tasks), latest=result)), flush=True)


# Calculate and check the primary contrasts with the gas-price control (Section 5.4 and Appendix B).
def collect_and_validate(models):
    """Calculate the contrasts and verify the date alignment of the gas price and exchange rate."""
    protected = engine.protected_state()
    points = engine.read_json(OUT / 'punktschaetzungen.json')
    targets, singles, comparisons = {}, [], []
    gaps, primal, fundamental = [], [], []
    interval_checks = 0

    def summary(point, draws):
        nonlocal interval_checks
        result = summarize_scalar(point, draws)
        errors = draws - point
        for level in (.90, .95, .99):
            bounds = np.quantile(errors, [(1-level)/2, (1+level)/2], method='hazen')
            np.testing.assert_allclose(result['ci' + str(round(level*100))],
                                       [point - bounds[1], point - bounds[0]], atol=1e-10)
            interval_checks += 1
        smaller_tail = min(np.count_nonzero(errors <= point), np.count_nonzero(errors >= point))
        expected = min(1., 2 * smaller_tail / B)
        assert abs(result['p_bootstrap'] - expected) < 1e-12
        return result

    profiles = {}
    for model in models:
        key = model['key']
        point = np.asarray(points[key]['coefficients'])
        assert points[key]['fingerprint'] == model['fingerprint']
        draws = draw_cache.load_draws(model, OUT / draw_cache.BOOTSTRAP_DIRECTORY)
        profiles[key] = dict(**points[key], **draw_cache.percentile_profile(draws))
        for q in Q:
            status = engine.read_json(OUT / draw_cache.BOOTSTRAP_DIRECTORY / (key + '_q' + str(q) + '.json'))
            gaps.append(status['max_relative_objective_gap'])
        for d in points[key]['diagnostics']:
            gaps.append(d['relative_objective_gap'])
            if 'primal_loss_gap' in d:
                primal.append(d['primal_loss_gap'])
                fundamental.append(d['primal_max_fundamental_difference'])
        groups = modell.GROUPS if model['model'] == 'nonlinear' else ('all',)
        for variable in ('wind_gw', 'solar_gw'):
            for group in groups:
                term = variable + ('_' + group if group != 'all' else '')
                j = model['terms'].index(term)
                for goal, estimate, boot in (('median', point[4, j], draws[5][:, j]),
                                              ('spread', point[8, j]-point[0, j], draws[9][:, j]-draws[1][:, j])):
                    target = (model['period'], model['index'], model['model'], variable, group, goal)
                    targets[target] = (estimate, boot)
                    singles.append(dict(period=model['period'], index=model['index'], model=model['model'],
                        variable=variable, group=group, target=goal, **summary(estimate, boot)))
    for model_name in ('nonlinear', 'linear'):
        groups = modell.GROUPS if model_name == 'nonlinear' else ('all',)
        for variable in ('wind_gw', 'solar_gw'):
            for group in groups:
                for goal in ('median', 'spread'):
                    changes = {}
                    for index in INDEX_NAMES:
                        early, a = targets[('early', index, model_name, variable, group, goal)]
                        late, b = targets[('late', index, model_name, variable, group, goal)]
                        changes[index] = (late - early, b - a)
                        comparisons.append(dict(comparison='time_change', index=index, model=model_name,
                            variable=variable, group=group, target=goal, early=float(early), late=float(late),
                            **summary(late - early, b - a)))
                    peak, bp = changes['peak']
                    off, bo = changes['offpeak']
                    comparisons.append(dict(comparison='difference_of_time_changes', index='peak_minus_offpeak',
                        model=model_name, variable=variable, group=group, target=goal, **summary(peak-off, bp-bo)))
    assert len(singles) == 96 and len(comparisons) == 64 and len(primal) == 36
    jobs = len(models) * len(Q)
    json_write(OUT / 'gas_ergebnisse.json', dict(created_utc=engine.stamp(), bootstrap_repetitions=B,
        bootstrap_selection='First 1,000 draws for each period and quantile',
        block_length_calendar_days=14, common_main_resamples=True,
        inference='Supplementary unadjusted p-values and pointwise basic intervals; original primary48 unchanged',
        models=profiles, within_period=singles, comparisons=comparisons))
    assert engine.protected_state() == protected
    calendar = engine.read_json(OUT / 'gas_kalenderzuordnung.json')
    for row in calendar:
        prior = (date.fromisoformat(row['delivery_day']) - timedelta(days=1)).isoformat()
        assert row['gas_observation_day'] <= prior and row['fx_observation_day'] <= prior
        assert abs(row['gas_lag_eur_per_mmbtu'] - row['gas_usd_per_mmbtu']/row['usd_per_eur']) < 1e-12
    validation = dict(status='passed', checked_utc=engine.stamp(), point_fits=108,
        independent_primal_point_checks=36, bootstrap_jobs=jobs, bootstrap_fits=jobs * B,
        calendar_days_checked=len(calendar), supplementary_targets=96, supplementary_contrasts=64,
        intervals_independently_checked=interval_checks, max_relative_objective_gap=max(gaps),
        max_primal_loss_gap=max(primal), max_primal_fundamental_difference=max(fundamental),
        protected_source_files_unchanged=len(protected), unchanged_main_samples=True,
        primary_family_modified=False)
    json_write(OUT / 'validierung.json', validation)
    json_write(OUT / 'laufstatus.json', dict(phase='complete', complete_jobs=jobs, total_jobs=jobs,
                                          updated_utc=engine.stamp()))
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
        engine.points(models, OUT, GAS_VARIABLES)
        run_bootstrap(models, args.workers)
    else:
        models = engine.read_json(OUT / 'modelle.json')
    collect_and_validate(models)


if __name__ == '__main__':
    main()
