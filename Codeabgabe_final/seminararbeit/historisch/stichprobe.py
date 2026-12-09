"""Historical raw data, price windows, and regression matrices."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json

import numpy as np
import pandas as pd

from seminararbeit.pfade import ROOT as PROJECT
from seminararbeit.daten.kalender import calendar_frame
from seminararbeit.daten.entsoe_xml import decode_file, combine_observations
from seminararbeit.statistik.lastgruppen import matlab_quantile, load_groups
from seminararbeit.pfade import sha256

TZ = 'Europe/Berlin'
START, END = '2015-01-05', '2018-01-30'
INDEX_NAMES = ('daily', 'peak', 'offpeak')
VARIABLES = ('load_gw', 'wind_gw', 'solar_gw')


# Combine DE-AT-LU prices with German load, wind, and solar forecasts (Sections 3.1 and 4.4).
def source_frame():
    """Combine only the approved DE forecasts and historical BZ prices."""
    parts = defaultdict(list)
    metadata, files = [], []
    inventory = json.loads((PROJECT / 'daten/roh/entsoe_manifest.json').read_text(encoding='utf-8'))['files']
    price_paths = sorted((PROJECT / 'daten/roh/de_at_lu_2015_2018').glob('*_price_*.xml'))
    if len(price_paths) != 4:
        raise RuntimeError('Expected four historical annual price cache files')
    sources = [(path, 'price', '10Y1001A1001A63L', inventory[path.relative_to(PROJECT).as_posix()])
               for path in price_paths]
    audit_dir = PROJECT / 'daten/historische_prognosen'
    countries = json.loads((audit_dir / 'manifest.json').read_text(encoding='utf-8'))
    if len(countries) != 8 or any(item['result'] != 'observations' for item in countries):
        raise RuntimeError('Incomplete approved Germany forecast cache')
    sources.extend((audit_dir / item['file'], item['kind'], item['eic'], item['sha256'])
                   for item in countries)
    for path, kind, eic, expected_hash in sources:
        actual_hash = sha256(path)
        if actual_hash != expected_hash:
            raise RuntimeError('Raw hash mismatch: ' + path.name)
        decoded, rows = decode_file(path, kind, eic)
        for variable, series in decoded.items():
            parts[variable].extend(series)
        metadata.extend(rows)
        files.append(dict(file=path.relative_to(PROJECT).as_posix(), sha256=actual_hash, kind=kind, eic=eic))
    raw, conflicts = combine_observations(parts)
    if any(item['conflicting_quarters'] for item in conflicts):
        raise RuntimeError('Conflicting overlapping raw observations')
    expected = pd.date_range(pd.Timestamp(START, tz=TZ), pd.Timestamp(END, tz=TZ),
                             freq='15min', inclusive='left').tz_convert('UTC')
    raw = raw.reindex(expected)
    columns = ['price_eur_mwh', 'load_mw', 'wind_onshore_mw', 'wind_offshore_mw', 'solar_mw']
    raw = raw.reindex(columns=columns)
    missing = raw.isna().sum()
    if missing.any():
        raise RuntimeError('Missing required quarters in approved sample: ' + str(missing.to_dict()))
    values = pd.DataFrame(dict(price_eur_mwh=raw.price_eur_mwh, load_gw=raw.load_mw / 1000,
                               wind_gw=(raw.wind_onshore_mw + raw.wind_offshore_mw) / 1000,
                               solar_gw=raw.solar_mw / 1000))
    return values, dict(files=files, decoded_metadata=metadata, overlap_conflicts=conflicts,
                        physical_quarters=len(raw), missing_quarters=missing.to_dict())


# Build historical Daily, Peak, and Off-peak samples using the delivery windows in Section 3.2 (Section 4.4).
def aggregate_indices(values):
    """Build historical daily windows from complete sets of physical quarter-hours."""
    local = values.index.tz_convert(TZ)
    keys = local.tz_localize(None).normalize()
    calendar = calendar_frame(pd.date_range(START, pd.Timestamp(END) - pd.Timedelta(days=1)))
    peak = (local.hour >= 9) & (local.hour < 21)
    frames, summaries = {}, {}
    for name, mask in [('daily', np.ones(len(values), dtype=bool)), ('peak', peak), ('offpeak', ~peak)]:
        subset = values.loc[mask]
        grouped = subset.groupby(keys[mask])
        frame = grouped.mean()
        frame = frame.mask(subset.isna().groupby(keys[mask]).any())
        frame.index.name = 'date'
        frame['physical_quarters'] = grouped.size()
        frame = frame.join(calendar)
        before = len(frame)
        if name == 'peak':
            frame = frame.loc[frame.working_day].copy()
        if frame[list(values.columns)].isna().any().any():
            raise RuntimeError('Incomplete aggregate in ' + name)
        frames[name] = frame
        summaries[name] = dict(days_before_calendar=before, days_after_calendar=len(frame),
                               physical_quarter_counts={str(key): int(val) for key, val in frame.physical_quarters.value_counts().sort_index().items()},
                               first_date=frame.index[0].strftime('%Y-%m-%d'), last_date=frame.index[-1].strftime('%Y-%m-%d'),
                               weekend_rows=int((frame.weekday >= 5).sum()),
                               holiday_dummy_rows=int(frame.holiday_dummy.sum()))
    return frames, calendar, summaries


@dataclass
class Design:
    index_name: str
    model: str
    matrix: np.ndarray
    outcome: np.ndarray
    terms: list[str]
    dates: list[str]
    cuts: list[float]
    groups: np.ndarray
    source_count: int
    block_length: int
    lags: int
    load_probabilities: tuple = (0.1, 0.9)

    @property
    def key(self):
        base = self.index_name + '_' + self.model
        if self.load_probabilities != (0.1, 0.9):
            base += '_t' + '_'.join(str(int(round(p * 100))) for p in self.load_probabilities)
        return base

    @property
    def fingerprint(self):
        digest = hashlib.sha256()
        digest.update(np.ascontiguousarray(self.matrix, dtype='<f8').tobytes())
        digest.update(np.ascontiguousarray(self.outcome, dtype='<f8').tobytes())
        digest.update(json.dumps(dict(terms=self.terms, dates=self.dates, cuts=self.cuts,
                                     lags=self.lags, block=self.block_length), sort_keys=True).encode())
        return digest.hexdigest()


# Build the historical design with calendar controls, price lags, and load groups where applicable (Section 4.4).
def design_matrix(frame, index_name, nonlinear, load_probabilities=(0.1, 0.9)):
    """Build the historical design using a complete price-lag sequence for each index."""
    p = 5 if index_name == 'peak' else 7
    terms = ['constant']
    arrays = [np.ones(len(frame))]
    if index_name != 'peak':
        for term, values in [('monday', frame.weekday == 0), ('saturday', frame.weekday == 5),
                             ('sunday', frame.weekday == 6), ('holiday', frame.holiday_dummy)]:
            terms.append(term)
            arrays.append(values.to_numpy(dtype=float))
    cuts = matlab_quantile(frame.load_gw.to_numpy(), load_probabilities).tolist()
    groups = load_groups(frame.load_gw.to_numpy(), cuts)
    for variable in VARIABLES:
        if nonlinear:
            for group, label in enumerate(('low', 'middle', 'high')):
                terms.append(variable + '_' + label)
                arrays.append(frame[variable].to_numpy() * (groups == group))
        else:
            terms.append(variable)
            arrays.append(frame[variable].to_numpy())
    for lag in range(1, p + 1):
        terms.append('price_lag_' + str(lag))
        arrays.append(frame.price_eur_mwh.shift(lag).to_numpy())
    matrix = np.column_stack(arrays)[p:]
    outcome = frame.price_eur_mwh.to_numpy()[p:]
    if not np.isfinite(matrix).all() or not np.isfinite(outcome).all():
        raise RuntimeError('Non-finite estimation matrix')
    return Design(index_name=index_name, model='nonlinear' if nonlinear else 'linear',
                  matrix=matrix, outcome=outcome, terms=terms,
                  dates=frame.index[p:].strftime('%Y-%m-%d').tolist(), cuts=cuts,
                  groups=groups[p:], source_count=len(frame), block_length=10 if index_name == 'peak' else 14,
                  lags=p, load_probabilities=tuple(load_probabilities))


def design_metadata(design):
    return dict(fingerprint=design.fingerprint, index=design.index_name, model=design.model,
                observations=len(design.outcome), regressors=len(design.terms), terms=design.terms,
                first_date=design.dates[0], last_date=design.dates[-1], lags=design.lags,
                block_length=design.block_length, source_days_before_lags=design.source_count,
                load_cutoffs_before_lags=design.cuts,
                load_threshold_probabilities=list(design.load_probabilities),
                group_counts_after_lags={label: int((design.groups == group).sum())
                                         for group, label in enumerate(('low', 'middle', 'high'))},
                quantile_method='MATLAB exact/default equivalent to NumPy hazen',
                cutoff_ties='lower threshold -> middle; upper threshold -> high')
