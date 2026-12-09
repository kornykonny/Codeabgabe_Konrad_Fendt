"""Run point estimation, bootstrap estimation, and inference for the DE-LU comparison."""

import argparse
import json

import numpy as np

from seminararbeit.dateien import json_write
from seminararbeit.statistik.quantilregression import fit_qr
from seminararbeit.zeitvergleich.bootstrap import POINT_CHECK_QUANTILE_NUMBERS, ensure_resamples, run_bootstrap
from seminararbeit.zeitvergleich.kontraste import collect_results
from seminararbeit.zeitvergleich.modell import QUANTILES, build_inputs
from seminararbeit.zeitvergleich.stichprobe import MAIN_PERIODS, OUTPUT


# Estimate Q10 through Q90 by period, index, and model for the Chapter 5 contrasts (Section 4.1).
def point_fits(models):
    result = {}
    for metadata in models:
        with np.load(OUTPUT / 'designs' / (metadata['key'] + '.npz')) as archive:
            matrix, outcome = archive['matrix'], archive['outcome']
        coefficients, diagnostics = [], []
        for q in range(1, 10):
            fit = fit_qr(matrix, outcome, q / 10)
            if q in POINT_CHECK_QUANTILE_NUMBERS:
                independent = fit_qr(matrix, outcome, q / 10, primal=True)
                gap = abs(independent.info['check_loss'] - fit.info['check_loss'])
                assert gap <= 1e-6 * max(1, fit.info['check_loss'])
                fit.info['primal_loss_gap'] = gap
                fit.info['primal_max_beta_difference'] = float(np.max(np.abs(fit.beta - independent.beta)))
            coefficients.append(fit.beta.tolist())
            diagnostics.append(fit.info)
        result[metadata['key']] = dict(**metadata, quantiles=QUANTILES.tolist(),
                                       coefficients=coefficients, diagnostics=diagnostics)
        print(json.dumps(dict(point_model=metadata['key'], observations=metadata['observations'], quantile_fits=9)), flush=True)
    json_write(OUTPUT / 'punktschaetzungen.json', result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('points', 'bootstrap', 'collect'))
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args(argv)
    if args.stage == 'points':
        models = build_inputs()
        point_fits(models)
        return
    models = [m for m in json.loads((OUTPUT / 'modelle.json').read_text(encoding='utf-8'))
              if m['period'] in MAIN_PERIODS]
    points = json.loads((OUTPUT / 'punktschaetzungen.json').read_text(encoding='utf-8'))
    assert all(points[m['key']]['fingerprint'] == m['fingerprint'] for m in models)
    if args.stage == 'bootstrap':
        ensure_resamples(models)
        run_bootstrap(models, args.workers)
    collect_results()

if __name__ == '__main__':
    main()
