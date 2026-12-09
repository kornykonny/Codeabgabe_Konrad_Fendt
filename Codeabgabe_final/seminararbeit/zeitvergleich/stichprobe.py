"""Prepare approved DE-LU period/window samples without estimating models."""
from __future__ import annotations

from datetime import datetime, timezone
import json

import numpy as np
import pandas as pd

from seminararbeit.pfade import ROOT as PROJECT, ZEITVERGLEICH as HERE, sha256
from seminararbeit.daten.abdeckung import load, FOLDERS, REPAIR
from seminararbeit.dateien import json_write, npz_write
from seminararbeit.daten.kalender import calendar_frame
from seminararbeit.statistik.lastgruppen import matlab_quantile

OUTPUT = HERE / 'ergebnisse'
PERIODS = {'early': ('2019-01-01', '2022-01-01'), 'late': ('2023-01-01', '2026-01-01')}
LABELS = {'early': '2019–2021', 'late': '2023–2025'}
MAIN_PERIODS = tuple(PERIODS)
VALUE_COLUMNS = ['price_eur_mwh', 'load_gw', 'wind_gw', 'solar_gw']
INDEX_NAMES = ('daily', 'peak', 'offpeak')


# Shared data for the market chronology and the DE-LU period comparison (Section 3.1).
def approved_raw_data():
    """Read the verified cache, combine onshore and offshore wind, and convert MW to GW."""
    inventory = json.loads((PROJECT / 'daten/roh/entsoe_manifest.json').read_text(encoding='utf-8'))
    paths = []
    for name in FOLDERS['DE_LU']:
        paths.extend(sorted((PROJECT / 'daten/roh' / name).glob('*.xml')))
    paths.extend(sorted(REPAIR.glob('DE_LU_*.xml')))
    hashes = []
    for path in paths:
        rel = path.relative_to(PROJECT).as_posix()
        actual = sha256(path)
        if inventory['files'].get(rel) != actual:
            raise RuntimeError('Raw inventory mismatch: ' + rel)
        hashes.append(dict(file=rel, sha256=actual))
    raw, conflicts, repaired = load('DE_LU')
    if any(item['conflicting_quarters'] for item in conflicts):
        raise RuntimeError('Conflicting DE-LU observations require review')
    values = pd.DataFrame(dict(price_eur_mwh=raw.price_eur_mwh,
                               load_gw=raw.load_mw / 1000,
                               wind_gw=(raw.wind_onshore_mw + raw.wind_offshore_mw) / 1000,
                               solar_gw=raw.solar_mw / 1000))
    return values, dict(files=hashes, overlap_conflicts=conflicts,
                        repaired_variable_quarters=repaired, raw_manifest_sha256=sha256(PROJECT / 'daten/roh/entsoe_manifest.json'))


# Build Daily, Peak, and Off-peak by delivery date (Section 3.2 (sec:data-price-indices)).
# Use the full calendar for each index when constructing price lags.
def aggregate_period(values, start, end):
    """Build price windows and lags in Berlin time before excluding incomplete model rows."""
    local = values.index.tz_convert('Europe/Berlin')
    values = values.loc[(local >= pd.Timestamp(start, tz='Europe/Berlin')) &
                        (local < pd.Timestamp(end, tz='Europe/Berlin'))]
    local = values.index.tz_convert('Europe/Berlin')
    days = local.tz_localize(None).normalize()
    dates = pd.date_range(start, pd.Timestamp(end) - pd.Timedelta(days=1))
    calendar = calendar_frame(dates)
    peak = (local.hour >= 9) & (local.hour < 21)
    frames = {}
    for name, mask in [('daily', np.ones(len(values), dtype=bool)), ('peak', peak), ('offpeak', ~peak)]:
        selected = values.loc[mask]
        grouped = selected.groupby(days[mask])
        frame = grouped.mean().mask(selected.isna().groupby(days[mask]).any())
        frame.index.name = 'date'
        frame['physical_quarters'] = grouped.size()
        frame = frame.join(calendar)
        if name == 'peak':
            frame = frame.loc[frame.working_day].copy()
        complete = frame[VALUE_COLUMNS].notna().all(axis=1)
        frame['complete_day'] = complete
        lags = 5 if name == 'peak' else 7
        lag_complete = pd.concat([frame.price_eur_mwh.shift(lag) for lag in range(1, lags + 1)], axis=1).notna().all(axis=1)
        frame['eligible_model_row'] = complete & lag_complete
        # Price lags are formed before excluding contemporary forecast gaps.
        for lag in range(1, lags + 1):
            frame['price_lag_' + str(lag)] = frame.price_eur_mwh.shift(lag)
        frame['calendar_position'] = dates.get_indexer(frame.index)
        frames[name] = frame
    return frames, calendar


# Document complete windows, exclusions due to lags, and load cutoffs (Section 3.2 and Appendix A).
def describe_period(name, frames):
    details = {}
    for index, frame in frames.items():
        complete = frame.loc[frame.complete_day]
        eligible = frame.loc[frame.eligible_model_row]
        cuts = matlab_quantile(complete.load_gw.to_numpy(), [.1, .9])
        details[index] = dict(index_days=len(frame), complete_days=int(frame.complete_day.sum()),
                              excluded_incomplete_dates=frame.index[~frame.complete_day].strftime('%Y-%m-%d').tolist(),
                              eligible_model_rows=len(eligible),
                              first_model_date=eligible.index[0].strftime('%Y-%m-%d'),
                              last_model_date=eligible.index[-1].strftime('%Y-%m-%d'),
                              lags=5 if index == 'peak' else 7,
                              load_cutoffs_gw=cuts.tolist(),
                              power_means_gw=complete[['load_gw', 'wind_gw', 'solar_gw']].mean().to_dict(),
                              price_mean_eur_mwh=float(complete.price_eur_mwh.mean()),
                              weekend_model_rows=int((eligible.weekday >= 5).sum()),
                              physical_quarter_counts={str(key): int(val) for key, val in frame.physical_quarters.value_counts().sort_index().items()})
    return dict(period=name, label=LABELS[name], start=PERIODS[name][0], end_exclusive=PERIODS[name][1], indices=details)


# Index_*.json supplies the sample counts and forecast means (Section 3.6 (tab:data-overview)).
def prepare(save=True):
    """Build and audit both period samples from the same raw data snapshot."""
    values, source = approved_raw_data()
    periods, summaries, calendars = {}, {}, {}
    for name, (start, end) in PERIODS.items():
        frames, calendar = aggregate_period(values, start, end)
        periods[name], calendars[name] = frames, calendar
        summaries[name] = describe_period(name, frames)
        if save:
            for index, frame in frames.items():
                target = OUTPUT / f'index_{name}_{index}.json'
                target.parent.mkdir(parents=True, exist_ok=True)
                frame.to_json(target, orient='table', date_format='iso', double_precision=15, indent=2)
    report = dict(prepared_utc=datetime.now(timezone.utc).isoformat(), source=source,
                  area='DE_LU', eic='10Y1001A1001A82H', timezone='Europe/Berlin',
                  periods=summaries,
                  missing_rule='User approved: exclude incomplete day/window averages; no imputation. Preserve complete price series for calendar/index-specific lags.',
                  threshold_rule='10/90 load percentiles of jointly complete contemporary observations within each period/index, before lag burn-in; fixed during bootstrap, conditional inference for these empirical thresholds.',
                  bootstrap_rule='Non-circular 14-calendar-day blocks, drawn independently for each period and quantile and shared across indices and models.',
                  historical_outputs_modified=False, model_fits=0)
    if save:
        json_write(OUTPUT / 'datenpruefung.json', report)
    for name, summary in summaries.items():
        print(json.dumps(dict(period=name, rows={index: info['eligible_model_rows'] for index, info in summary['indices'].items()},
                              excluded={index: info['excluded_incomplete_dates'] for index, info in summary['indices'].items()})), flush=True)
    return periods, calendars, report


if __name__ == '__main__':
    prepare()
