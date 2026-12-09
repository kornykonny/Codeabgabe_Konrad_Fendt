"""Linear and load-dependent regression matrices for the DE-LU comparison."""
import hashlib
import json

import numpy as np

from seminararbeit.dateien import json_write, npz_write
from seminararbeit.statistik.lastgruppen import load_groups, matlab_quantile
from seminararbeit.zeitvergleich.bootstrap import ensure_resamples
from seminararbeit.zeitvergleich.stichprobe import INDEX_NAMES, OUTPUT, PERIODS, prepare

QUANTILES = np.arange(1, 10) / 10
VARIABLES = ('load_gw', 'wind_gw', 'solar_gw')
GROUPS = ('low', 'middle', 'high')


# Build columns for calendar controls, forecasts, and price lags (Section 4.1 (eq:quantile-model)).
def make_design(frame, period, index, model, calendar_length):
    """Build the design, load cutoffs, and fingerprint for one period, window, and model."""
    terms, arrays = ['constant'], [np.ones(len(frame))]
    if index != 'peak':
        for name, values in [('monday', frame.weekday == 0), ('saturday', frame.weekday == 5),
                             ('sunday', frame.weekday == 6), ('holiday', frame.holiday_dummy)]:
            terms.append(name)
            arrays.append(values.to_numpy(float))
    # Determine P10 and P90 from complete windows before applying the lag exclusions (Section 4.1).
    cuts = matlab_quantile(frame.loc[frame.complete_day, 'load_gw'].to_numpy(), [.1, .9])
    groups = load_groups(frame.load_gw.to_numpy(), cuts)
    for variable in VARIABLES:
        if model == 'nonlinear':
            for group_id, group in enumerate(GROUPS):
                terms.append(variable + '_' + group)
                arrays.append(frame[variable].to_numpy() * (groups == group_id))
        else:
            terms.append(variable)
            arrays.append(frame[variable].to_numpy())
    lags = 5 if index == 'peak' else 7
    for lag in range(1, lags + 1):
        terms.append('price_lag_' + str(lag))
        arrays.append(frame['price_lag_' + str(lag)].to_numpy())
    keep = frame.eligible_model_row.to_numpy()
    matrix = np.column_stack(arrays)[keep]
    outcome = frame.price_eur_mwh.to_numpy()[keep]
    positions = frame.calendar_position.to_numpy()[keep].astype(np.int64)
    dates = frame.index[keep].strftime('%Y-%m-%d').tolist()
    assert np.isfinite(matrix).all() and np.isfinite(outcome).all()
    assert np.all(np.diff(positions) > 0)
    digest = hashlib.sha256()
    for array in (matrix, outcome, positions):
        digest.update(np.ascontiguousarray(array).tobytes())
    digest.update(json.dumps(dict(period=period, index=index, model=model, terms=terms,
                                 cuts=cuts.tolist(), dates=dates), sort_keys=True).encode())
    key = f'{period}_{index}_{model}'
    metadata = dict(key=key, period=period, index=index, model=model, terms=terms,
                    observations=len(outcome), regressors=len(terms), lags=lags,
                    calendar_length=calendar_length, fingerprint=digest.hexdigest(),
                    cuts_gw=cuts.tolist(), cutoffs_fixed_conditionally=True,
                    dates=dates, group_counts={group: int((groups[keep] == i).sum()) for i, group in enumerate(GROUPS)})
    return metadata, matrix, outcome, positions


# Save the design matrices and prepare the block draws (Sections 4.1 and 4.3).
def build_inputs():
    """Save the 12 design matrices and their shared calendar draws."""
    periods, calendars, _ = prepare()
    models = []
    for period in PERIODS:
        for index in INDEX_NAMES:
            for model in ('linear', 'nonlinear'):
                metadata, matrix, outcome, positions = make_design(periods[period][index], period, index, model, len(calendars[period]))
                path = OUTPUT / 'designs' / (metadata['key'] + '.npz')
                npz_write(path, matrix=matrix, outcome=outcome, calendar_positions=positions)
                json_write(path.with_suffix('.json'), metadata)
                models.append(metadata)
    json_write(OUTPUT / 'modelle.json', models)
    ensure_resamples(models)
    return models
