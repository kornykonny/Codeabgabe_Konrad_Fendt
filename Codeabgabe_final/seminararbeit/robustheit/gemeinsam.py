"""Shared fitting routines for the load-cutoff and gas-price sensitivity checks.

Each model supplies its output path and variable names.
The bootstrap draws come from the main DE-LU comparison.
"""
import hashlib
import json
import time
from datetime import datetime, timezone

import numpy as np

from seminararbeit.dateien import json_write, npz_write
from seminararbeit.pfade import ROOT as PROJECT, sha256
from seminararbeit.statistik.quantilregression import fit_qr
from seminararbeit.zeitvergleich.bootstrap import (
    BLOCK_LENGTH, BOOTSTRAP_DIRECTORY, POINT_CHECK_QUANTILE_NUMBERS, REPETITIONS as B,
    cached_bootstrap_prefix, calendar_counts, resample_path,
)
from seminararbeit.zeitvergleich.stichprobe import OUTPUT as BASE


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def stamp():
    return datetime.now(timezone.utc).isoformat()


def fingerprint(matrix, y, positions, specification):
    h = hashlib.sha256()
    for array in (matrix, y, positions):
        h.update(np.ascontiguousarray(array).tobytes())
    h.update(json.dumps(specification, sort_keys=True).encode())
    return h.hexdigest()


def protected_state():
    """Record hashes of the baseline results and source code."""
    paths = list(BASE.rglob('*'))
    paths += list((PROJECT / 'analyse/replikation_maciejowska2020/ergebnisse').rglob('*'))
    paths += list((PROJECT / 'seminararbeit').rglob('*.py'))
    paths.append(PROJECT / 'daten/roh/entsoe_manifest.json')
    return {p.relative_to(PROJECT).as_posix(): sha256(p) for p in paths if p.is_file()}


def points(models, output, variables):
    """Fit nine quantiles per sensitivity model and check three objective values against the primal formulation."""
    target = output / 'punktschaetzungen.json'
    cached = read_json(target) if target.exists() else {}
    for model in models:
        key = model['key']
        if key in cached:
            assert cached[key]['fingerprint'] == model['fingerprint']
            continue
        with np.load(output / 'designs' / (key + '.npz')) as a:
            X, y = a['matrix'], a['outcome']
        beta, diagnostics = [], []
        for q in range(1, 10):
            fitted = fit_qr(X, y, q / 10)
            if q in POINT_CHECK_QUANTILE_NUMBERS:
                primal = fit_qr(X, y, q / 10, primal=True)
                gap = abs(primal.info['check_loss'] - fitted.info['check_loss'])
                assert gap <= 1e-6 * max(1, fitted.info['check_loss'])
                fundamental = [j for j, term in enumerate(model['terms'])
                               if term.startswith(variables)]
                fitted.info.update(primal_loss_gap=gap,
                    primal_max_fundamental_difference=float(np.max(np.abs(
                        primal.beta[fundamental] - fitted.beta[fundamental]))),
                    primal_max_beta_difference=float(np.max(np.abs(primal.beta - fitted.beta))))
            beta.append(fitted.beta.tolist())
            diagnostics.append(fitted.info)
        cached[key] = dict(**model, quantiles=(np.arange(1, 10) / 10).tolist(),
                           coefficients=beta, diagnostics=diagnostics)
        json_write(target, cached)
        print(json.dumps(dict(point_model=key, quantile_fits=9)), flush=True)
    return cached


# Reuse the main model’s block starts by period and quantile in the sensitivity checks (Sections 4.3–4.4).
def bootstrap_one(model, q, output):
    """Fit the sensitivity model using the same calendar-block draws as the main comparison."""
    key = model['key'] + '_q' + str(q)
    path = output / BOOTSTRAP_DIRECTORY / (key + '.npz')
    status_path = path.with_suffix('.json')
    schedule = resample_path(model['period'], q)
    resample_hash = sha256(schedule)
    with np.load(schedule) as a:
        starts = a['block_starts']
    with np.load(output / 'designs' / (model['key'] + '.npz')) as a:
        X, y, positions = a['matrix'], a['outcome'], a['calendar_positions']
    beta = np.full((B, len(model['terms'])), np.nan)
    completed, old_elapsed, max_gap, effective_min, effective_max = 0, 0., 0., 10**10, 0
    if path.exists() and status_path.exists():
        cached, old = cached_bootstrap_prefix(path, model, q, resample_hash)
        completed = len(cached)
        beta[:completed] = cached
        old_elapsed, max_gap = old['elapsed_seconds'], old['max_relative_objective_gap']
        effective_min, effective_max = old['effective_rows_min'], old['effective_rows_max']
    if completed == B:
        return dict(job=key, completed=B, cached=True)
    began = time.monotonic()
    for b in range(completed, B):
        weights = calendar_counts(starts[b], model['calendar_length'], BLOCK_LENGTH)[positions]
        fitted = fit_qr(X, y, q / 10, weights=weights)
        beta[b] = fitted.beta
        max_gap = max(max_gap, fitted.info['relative_objective_gap'])
        effective_min, effective_max = min(effective_min, int(weights.sum())), max(effective_max, int(weights.sum()))
        if (b + 1) % 250 == 0 or b + 1 == B:
            npz_write(path, coefficients=beta[:b + 1])
            json_write(status_path, dict(job=key, fingerprint=model['fingerprint'],
                resample_sha256=resample_hash, calendar_resample=model['period'], quantile=q / 10,
                completed=b + 1, repetitions=B, effective_rows_min=effective_min,
                effective_rows_max=effective_max, max_relative_objective_gap=max_gap,
                elapsed_seconds=old_elapsed + time.monotonic() - began,
                status='complete' if b + 1 == B else 'running'))
    return dict(job=key, completed=B, cached=False)
