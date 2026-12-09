"""Shared calendar blocks, saved draws, and bootstrap fits."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import multiprocessing
import time

import numpy as np

from seminararbeit.dateien import json_write, npz_write
from seminararbeit.pfade import sha256
from seminararbeit.statistik.lastgruppen import matlab_quantile
from seminararbeit.statistik.quantilregression import fit_qr
from seminararbeit.zeitvergleich.stichprobe import MAIN_PERIODS, OUTPUT, PERIODS

BOOTSTRAP_QUANTILE_NUMBERS = tuple(range(1, 10))
POINT_CHECK_QUANTILE_NUMBERS = (1, 5, 9)
BOOTSTRAP_DIRECTORY = 'bootstrap_by_quantile'
MASTER_SEED = 2026112902
REPETITIONS = 1000
BLOCK_LENGTH = 14


def resample_path(period, q, output=OUTPUT):
    return output / 'resamples_by_quantile' / f'{period}_q{q}.npz'


# Draw blocks of 14 calendar days separately for each period and quantile (Section 4.3).
# All price windows and models share the same block starts within each period and quantile.
def ensure_resamples(models, output=OUTPUT, periods=MAIN_PERIODS):
    """Draw block starts by period and quantile and share them across models and price windows."""
    for period in periods:
        n = next(model['calendar_length'] for model in models if model['period'] == period)
        period_id = list(PERIODS).index(period) + 1
        for q in BOOTSTRAP_QUANTILE_NUMBERS:
            seed = np.random.SeedSequence([MASTER_SEED, period_id, BLOCK_LENGTH, q])
            rng = np.random.default_rng(seed)
            starts = rng.integers(0, n - BLOCK_LENGTH + 1,
                                  size=(REPETITIONS, math.ceil(n / BLOCK_LENGTH))).astype(np.uint16)
            path = resample_path(period, q, output)
            if path.exists():
                with np.load(path) as previous:
                    old = previous['block_starts'].copy()
                overlap = min(len(old), REPETITIONS)
                np.testing.assert_array_equal(old[:overlap], starts[:overlap])
                if len(old) >= REPETITIONS:
                    status = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
                    assert status['repetitions'] == len(old) and status['sha256'] == sha256(path)
                    continue
            npz_write(path, block_starts=starts)
            json_write(path.with_suffix('.json'), dict(period=period, quantile=q / 10, calendar_length=n,
                       repetitions=REPETITIONS, block_length=BLOCK_LENGTH,
                       seed_entropy=seed.entropy, sha256=sha256(path),
                       use='Shared across windows and models within this period and quantile'))


# Count repetitions by calendar day before mapping them to the index samples (Section 4.3).
def calendar_counts(starts, n, block_length):
    """Convert sampled block starts to repetition weights for each calendar day."""
    positions = (starts.astype(np.int64)[:, None] + np.arange(block_length)).ravel()[:n]
    return np.bincount(positions, minlength=n)


# For longer checkpoints, use the first 1,000 fits in their original order (Section 4.3).
def cached_bootstrap_prefix(path, model, q, resample_hash):
    """Verify provenance and retain consecutive draws from the start of the cache."""
    status = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    assert status['fingerprint'] == model['fingerprint']
    assert status['resample_sha256'] == resample_hash
    assert status['calendar_resample'] == model['period'] and status['quantile'] == q / 10
    if 'coefficients_sha256' in status:
        assert sha256(path) == status['coefficients_sha256']
    with np.load(path) as archive:
        beta = archive['coefficients']
    assert beta.shape == (status['completed'], len(model['terms']))
    assert status['completed'] <= status['repetitions']
    assert (status['status'] == 'complete') == (status['completed'] == status['repetitions'])
    prefix = beta[:REPETITIONS].copy()
    assert np.isfinite(prefix).all()
    return prefix, status


# Fit one model quantile per draw using day weights and fixed load cutoffs (Section 4.3).
def bootstrap_one(metadata, q, output=OUTPUT):
    """Fit a price quantile with the shared day weights for its period and save checkpoints."""
    key = metadata['key'] + '_q' + str(q)
    path = output / BOOTSTRAP_DIRECTORY / (key + '.npz')
    status_path = path.with_suffix('.json')
    schedule = resample_path(metadata['period'], q, output)
    resample_hash = sha256(schedule)
    with np.load(schedule) as archive:
        starts = archive['block_starts']
    with np.load(output / 'designs' / (metadata['key'] + '.npz')) as archive:
        matrix, outcome, positions = archive['matrix'], archive['outcome'], archive['calendar_positions']
    coefficients = np.full((REPETITIONS, len(metadata['terms'])), np.nan)
    completed, old_elapsed, max_gap = 0, 0., 0.
    effective_min, effective_max = 10**10, 0
    if path.exists() and status_path.exists():
        cached, old = cached_bootstrap_prefix(path, metadata, q, resample_hash)
        completed = len(cached)
        coefficients[:completed] = cached
        old_elapsed, max_gap = old['elapsed_seconds'], old['max_relative_objective_gap']
        effective_min, effective_max = old['effective_rows_min'], old['effective_rows_max']
    if completed == REPETITIONS:
        return dict(job=key, completed=completed, cached=True)
    began = time.monotonic()
    for iteration in range(completed, REPETITIONS):
        counts = calendar_counts(starts[iteration], metadata['calendar_length'], BLOCK_LENGTH)
        weights = counts[positions]
        fit = fit_qr(matrix, outcome, q / 10, weights=weights)
        coefficients[iteration] = fit.beta
        effective_min, effective_max = min(effective_min, int(weights.sum())), max(effective_max, int(weights.sum()))
        max_gap = max(max_gap, fit.info['relative_objective_gap'])
        if (iteration + 1) % 100 == 0 or iteration + 1 == REPETITIONS:
            npz_write(path, coefficients=coefficients[:iteration + 1])
            json_write(status_path, dict(job=key, fingerprint=metadata['fingerprint'],
                       completed=iteration + 1, repetitions=REPETITIONS, resample_sha256=resample_hash,
                       calendar_resample=metadata['period'], quantile=q / 10,
                       effective_rows_min=effective_min, effective_rows_max=effective_max,
                       max_relative_objective_gap=max_gap,
                       elapsed_seconds=old_elapsed + time.monotonic() - began,
                       status='complete' if iteration + 1 == REPETITIONS else 'running'))
    return dict(job=key, completed=REPETITIONS, cached=False)


def run_bootstrap(models, workers, output=OUTPUT):
    tasks = [(model, q) for model in models for q in BOOTSTRAP_QUANTILE_NUMBERS]
    tasks.sort(key=lambda item: (item[0]['model'] != 'nonlinear', item[1], item[0]['index'], item[0]['period']))
    context = multiprocessing.get_context('spawn')
    done = 0
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        futures = [pool.submit(bootstrap_one, *task, output) for task in tasks]
        for future in as_completed(futures):
            item = future.result()
            done += 1
            print(json.dumps(dict(completed_job=item, complete_jobs=done, total_jobs=len(tasks))), flush=True)


# Load verified coefficient draws for the primary and robustness contrasts (Section 4.3).
def load_draws(model, bootstrap_dir=OUTPUT / BOOTSTRAP_DIRECTORY, resample_output=OUTPUT):
    """Read the verified initial draws for each quantile."""
    draws = {}
    for q in BOOTSTRAP_QUANTILE_NUMBERS:
        resample_hash = sha256(resample_path(model['period'], q, resample_output))
        path = bootstrap_dir / (model['key'] + '_q' + str(q) + '.npz')
        beta, _ = cached_bootstrap_prefix(path, model, q, resample_hash)
        assert len(beta) == REPETITIONS
        draws[q] = beta
    return draws


def percentile_profile(draws):
    quantiles = BOOTSTRAP_QUANTILE_NUMBERS
    stacked = np.asarray([draws[q] for q in quantiles])
    lower, upper = matlab_quantile(stacked, [.05, .95], axis=1)
    return dict(bootstrap_quantiles=[q / 10 for q in quantiles],
                ci90_percentile_lower=lower.tolist(), ci90_percentile_upper=upper.tolist())
