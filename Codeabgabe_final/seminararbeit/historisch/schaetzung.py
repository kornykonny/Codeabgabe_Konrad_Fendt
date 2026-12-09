"""Historical Maciejowska reconstruction; no manuscript edits or new-period fits."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
import json
import math
import multiprocessing
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd

from seminararbeit.pfade import ROOT as PROJECT
from seminararbeit.pfade import ROOT

HERE = ROOT / 'analyse/replikation_maciejowska2020'
OUTPUT = HERE / 'ergebnisse'
from seminararbeit.pfade import sha256
from seminararbeit.statistik.quantilregression import fit_qr

from seminararbeit.historisch.stichprobe import (
    TZ, START, END, VARIABLES, INDEX_NAMES, source_frame, aggregate_indices,
    design_matrix, design_metadata,
)
QUANTILES = np.arange(1, 10) / 10
MASTER_SEED = 20261129
SOURCE_CODE = PROJECT / 'daten/originalcode_quelle.json'


from seminararbeit.dateien import json_write, npz_write


from seminararbeit.statistik.lastgruppen import matlab_quantile




# Take the smaller share of draws with a positive or non-positive estimate (Section 4.4).
def original_tail(values):
    positive = np.mean(np.asarray(values) > 0, axis=0)
    return np.minimum(positive, 1 - positive)


def block_starts(n, repetitions, block_length, seed):
    rng = np.random.default_rng(seed)
    return rng.integers(0, n - block_length + 1, size=(repetitions, math.ceil(n / block_length)))


def block_counts(starts, n, block_length):
    positions = (np.asarray(starts)[:, None] + np.arange(block_length)).ravel()[:n]
    return np.bincount(positions, minlength=n)


# Estimate historical quantiles for the comparison in Section 5.4 and Appendix B (Section 4.4).
def estimate_points(designs, filename='punktschaetzungen.json'):
    points = {}
    for design in designs:
        started = time.monotonic()
        coefficients, diagnostics = [], []
        for tau in QUANTILES:
            fit = fit_qr(design.matrix, design.outcome, float(tau))
            if int(round(tau * 10)) in (1, 5, 9):
                independent = fit_qr(design.matrix, design.outcome, float(tau), primal=True)
                difference = abs(fit.info['check_loss'] - independent.info['check_loss'])
                if difference > 1e-6 * max(1, fit.info['check_loss']):
                    raise RuntimeError('Primal/dual disagreement in ' + design.key)
                fit.info['independent_primal_loss_gap'] = difference
                fit.info['independent_primal_max_beta_difference'] = float(np.max(np.abs(fit.beta - independent.beta)))
            coefficients.append(fit.beta.tolist())
            diagnostics.append(fit.info)
        points[design.key] = dict(**design_metadata(design), quantiles=QUANTILES.tolist(),
                                  coefficients=coefficients, diagnostics=diagnostics,
                                  elapsed_seconds=time.monotonic() - started)
        print(json.dumps(dict(point_estimates=design.key, observations=len(design.outcome),
                              seconds=round(time.monotonic() - started, 2))), flush=True)
    json_write(OUTPUT / filename, points)
    return points


# Draw bootstrap samples separately for each historical model, index, and quantile (Section 4.4).
def bootstrap_job(design, quantile_number, repetitions):
    """Draw new blocks of observations for each quantile in the historical replication."""
    tau = quantile_number / 10
    index_id = INDEX_NAMES.index(design.index_name) + 1
    model_id = 2 if design.model == 'nonlinear' else 1
    seed_components = [MASTER_SEED, index_id, model_id, quantile_number]
    if design.load_probabilities != (0.1, 0.9):
        seed_components.extend(int(round(p * 100)) for p in design.load_probabilities)
    seed = np.random.SeedSequence(seed_components)
    starts = block_starts(len(design.outcome), repetitions, design.block_length, seed)
    key = design.key + '_q' + str(quantile_number)
    path = OUTPUT / 'bootstrap' / (key + '.npz')
    status_path = OUTPUT / 'bootstrap' / (key + '.json')
    coefficients = np.full((repetitions, len(design.terms)), np.nan)
    completed = 0
    elapsed_before, max_gap = 0., 0.
    if path.is_file() and status_path.is_file():
        status = json.loads(status_path.read_text(encoding='utf-8'))
        if (status['fingerprint'] != design.fingerprint or status['repetitions'] != repetitions
                or status['seed_entropy'] != seed.entropy):
            raise RuntimeError('Existing bootstrap does not match approved design: ' + key)
        with np.load(path) as archive:
            coefficients[:len(archive['coefficients'])] = archive['coefficients']
            np.testing.assert_array_equal(starts, archive['block_starts'])
            completed = len(archive['coefficients'])
        elapsed_before = status['elapsed_seconds']
        max_gap = status['max_relative_objective_gap']
    if completed == repetitions:
        return dict(key=key, completed=completed, cached=True)
    start_time = time.monotonic()
    for iteration in range(completed, repetitions):
        weights = block_counts(starts[iteration], len(design.outcome), design.block_length)
        fit = fit_qr(design.matrix, design.outcome, tau, weights=weights)
        coefficients[iteration] = fit.beta
        max_gap = max(max_gap, fit.info['relative_objective_gap'])
        if (iteration + 1) % 50 == 0 or iteration + 1 == repetitions:
            npz_write(path, coefficients=coefficients[:iteration + 1], block_starts=starts)
            json_write(status_path, dict(key=key, fingerprint=design.fingerprint,
                       index=design.index_name, model=design.model, quantile=tau,
                       completed=iteration + 1, repetitions=repetitions,
                       seed_entropy=seed.entropy, block_length=design.block_length,
                       elapsed_seconds=elapsed_before + time.monotonic() - start_time,
                       max_relative_objective_gap=max_gap,
                       status='complete' if iteration + 1 == repetitions else 'running',
                       resampling='New independent block resamples per quantile as in original code'))
    return dict(key=key, completed=repetitions, cached=False)


def run_bootstrap(designs, repetitions, workers):
    tasks = [(design, q, repetitions) for design in designs for q in range(1, 10)]
    context = multiprocessing.get_context('spawn')
    finished = 0
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        futures = [pool.submit(bootstrap_job, *task) for task in tasks]
        for future in as_completed(futures):
            result = future.result()
            finished += 1
            print(json.dumps(dict(bootstrap_job=result, finished_jobs=finished,
                                  total_jobs=len(tasks))), flush=True)


# Assemble the reconstructed slopes and spread coefficients (Section 5.4 and Appendix B).
def assemble_results(designs, points, repetitions, filename='historische_ergebnisse.json'):
    results = {}
    for design in designs:
        point = np.asarray(points[design.key]['coefficients'])
        draws = []
        for q in range(1, 10):
            path = OUTPUT / 'bootstrap' / (design.key + '_q' + str(q) + '.npz')
            with np.load(path) as archive:
                beta = archive['coefficients']
                if beta.shape != (repetitions, len(design.terms)) or not np.isfinite(beta).all():
                    raise RuntimeError('Incomplete bootstrap: ' + path.name)
                draws.append(beta.copy())
        draws = np.asarray(draws)
        intervals = matlab_quantile(draws, [0.05, 0.95], axis=1)
        contrasts = {}
        for variable in VARIABLES:
            suffixes = ('_low', '_middle', '_high') if design.model == 'nonlinear' else ('',)
            for suffix in suffixes:
                term = variable + suffix
                j = design.terms.index(term)
                spreads = []
                for lower, upper in [(0, 8), (1, 7), (2, 6), (3, 5)]:
                    difference = draws[upper, :, j] - draws[lower, :, j]
                    spreads.append(dict(lower_quantile=float(QUANTILES[lower]), upper_quantile=float(QUANTILES[upper]),
                                        estimate=float(point[upper, j] - point[lower, j]),
                                        ci90=matlab_quantile(difference, [0.05, 0.95]).tolist(),
                                        original_code_tail_area=float(original_tail(difference))))
                contrasts[term] = spreads
        wind_solar = []
        for suffix in (('_low', '_middle', '_high') if design.model == 'nonlinear' else ('',)):
            wi, si = design.terms.index('wind_gw' + suffix), design.terms.index('solar_gw' + suffix)
            difference = draws[:, :, wi] - draws[:, :, si]
            wind_solar.append(dict(group=suffix.lstrip('_') or 'all',
                                   estimates=(point[:, wi] - point[:, si]).tolist(),
                                   ci90=matlab_quantile(difference, [0.05, 0.95], axis=1).T.tolist(),
                                   original_code_tail_areas=original_tail(difference.T).tolist()))
        results[design.key] = dict(**points[design.key], bootstrap_repetitions=repetitions,
                                   ci90_lower=intervals[0].tolist(), ci90_upper=intervals[1].tolist(),
                                   spread_contrasts=contrasts, wind_solar_contrasts=wind_solar)
    json_write(OUTPUT / filename, results)
    return results


def build_and_save():
    values, provenance = source_frame()
    frames, calendar, summaries = aggregate_indices(values)
    designs = [design_matrix(frames[index], index, nonlinear)
               for index in INDEX_NAMES for nonlinear in (False, True)]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, frame in frames.items():
        frame.to_json(OUTPUT / ('index_' + name + '.json'), orient='table', date_format='iso', double_precision=15, indent=2)
    calendar.to_json(OUTPUT / 'kalender.json', orient='table', date_format='iso', indent=2)
    provenance.update(checked_utc=datetime.now(timezone.utc).isoformat(),
                      data_start=START, data_end_exclusive=END, timezone=TZ,
                      historical_price_area='DE_AT_LU', historical_forecast_area='DE',
                      power_unit='GW = MW / 1000; physical-duration average',
                      native_power_scaling='No factor-of-four adjustment',
                      index_summaries=summaries, designs={d.key: design_metadata(d) for d in designs},
                      independent_bootstrap_per_quantile=True, master_seed=MASTER_SEED,
                      original_code_hashes=json.loads(
                          SOURCE_CODE.read_text(encoding='utf-8'))['sha256'],
                      reconstruction_code_sha256=sha256(Path(__file__)),
                      calendar_rule='National German holidays plus Monday before Tuesday holiday and Friday after Thursday holiday; includes national 2017-10-31; peak uses weekdays with neither flag; daily/offpeak all dates',
                      calendar_sources=[
                          dict(url='https://www.bundesbank.de/resource/blob/671010/004a37865a3c96af7ddc08e057c3833d/472B63F073F071307366337C94F8C870/zv-merkblatt-feiertage-data.pdf', page=4, section='Zusammenstellung der Feiertage/Bankfeiertage'),
                          dict(url='https://www.mi.niedersachsen.de/startseite/aktuelles/presseinformationen/reformationstag-ist-im-jahr-2017-ein-arbeitsfreier-gesetzlicher-feiertag--148206.html', section='Reformationstag ist im Jahr 2017 ein arbeitsfreier gesetzlicher Feiertag')],
                      inference_label='Original-code tail areas; no automatic significance stars or conventional two-sided p-value labels')
    json_write(OUTPUT / 'stichprobenprotokoll.json', provenance)
    for name, summary in summaries.items():
        print(json.dumps(dict(index=name, sample=summary)), flush=True)
    return designs, frames


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'points', 'bootstrap', 'assemble', 'robustness'])
    parser.add_argument('--repetitions', type=int, default=1000)
    parser.add_argument('--workers', type=int, default=min(6, os.cpu_count() or 1))
    args = parser.parse_args(argv)
    if args.repetitions != 1000:
        raise ValueError('Historical run uses the agreed 1000 replications')
    designs, frames = build_and_save()
    if args.stage == 'robustness':
        daily = frames['daily']
        alternatives = [design_matrix(daily, 'daily', True, probabilities)
                        for probabilities in ((0.15, 0.85), (0.2, 0.8))]
        points = estimate_points(alternatives, 'schwellen_punktschaetzungen.json')
        run_bootstrap(alternatives, args.repetitions, args.workers)
        assemble_results(alternatives, points, args.repetitions, 'schwellen_ergebnisse.json')
        return
    if args.stage == 'prepare':
        return
    if args.stage == 'points':
        estimate_points(designs)
        return
    points = json.loads((OUTPUT / 'punktschaetzungen.json').read_text(encoding='utf-8'))
    for design in designs:
        if points[design.key]['fingerprint'] != design.fingerprint:
            raise RuntimeError('Point estimates do not match the current design')
    if args.stage == 'bootstrap':
        run_bootstrap(designs, args.repetitions, args.workers)
    assemble_results(designs, points, args.repetitions)


if __name__ == '__main__':
    main()
