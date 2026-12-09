"""Descriptive source audit only; no model estimation or sample selection."""
from collections import defaultdict
from datetime import datetime, timezone
import json

import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis

from seminararbeit.pfade import ROOT as PROJECT
HERE = PROJECT / 'daten/historische_prognosen'
from seminararbeit.daten.abdeckung import load
from seminararbeit.daten.entsoe_xml import decode_file, combine_observations

PUBLISHED = {
    'price_eur_mwh': dict(mean=31.60, median=31.61, min=-47.46, max=101.82, std=11.27, skew=-0.026, kurtosis=9.345),
    'load_gw': dict(mean=218.22, median=222.34, min=139.53, max=265.60, std=23.94, skew=-0.54, kurtosis=2.668),
    'wind_gw': dict(mean=39.68, median=31.74, min=3.87, max=136.69, std=29.01, skew=1.142, kurtosis=3.656),
    'solar_gw': dict(mean=16.20, median=15.76, min=0.95, max=39.65, std=10.39, skew=0.225, kurtosis=1.794),
}


def describe(series):
    values = series.dropna().to_numpy()
    return dict(n=len(values), mean=float(np.mean(values)), median=float(np.median(values)),
                min=float(np.min(values)), max=float(np.max(values)), std=float(np.std(values, ddof=1)),
                skew=float(skew(values, bias=False)), kurtosis=float(kurtosis(values, fisher=False, bias=False)))


def daily_stats(frame, start, zone='Europe/Berlin'):
    local = frame.index.tz_convert(zone)
    keep = (local >= pd.Timestamp(start, tz=zone)) & (local < pd.Timestamp('2018-01-30', tz=zone))
    frame = frame.loc[keep].copy()
    local = frame.index.tz_convert(zone)
    values = pd.DataFrame(dict(price_eur_mwh=frame.price_eur_mwh,
                               load_gw=frame.load_mw / 1000,
                               wind_gw=(frame.wind_onshore_mw + frame.wind_offshore_mw) / 1000,
                               solar_gw=frame.solar_mw / 1000))
    days = pd.Index(local.strftime('%Y-%m-%d'), name='date')
    daily = values.groupby(days).mean()
    missing = values.isna().groupby(days).any()
    daily = daily.mask(missing)
    return dict(start_inclusive=start, end_inclusive='2018-01-29', timezone=zone,
                days=len(daily), incomplete_days_by_variable=missing.sum().to_dict(),
                variablewise={name: describe(daily[name]) for name in daily},
                joint_complete_days=int(daily.notna().all(axis=1).sum()),
                jointly_complete={name: describe(daily.dropna()[name]) for name in daily})


def load_de_country(price_frame):
    outcomes = json.loads((HERE / 'manifest.json').read_text(encoding='utf-8'))
    assert len(outcomes) == 8 and all(item.get('result') == 'observations' for item in outcomes)
    parts = defaultdict(list)
    rows = []
    for item in outcomes:
        path = HERE / item['file']
        observations, decoded_rows = decode_file(path, item['kind'], item['eic'])
        for variable, series in observations.items():
            parts[variable].extend(series)
        rows.extend(decoded_rows)
    frame, conflicts = combine_observations(parts)
    frame = frame.reindex(price_frame.index)
    frame['price_eur_mwh'] = price_frame.price_eur_mwh
    return frame.reindex(columns=price_frame.columns), conflicts, rows


def factor_diagnostic(summaries):
    result = []
    for area, stats in summaries.items():
        for variable in ('load_gw', 'wind_gw', 'solar_gw'):
            native = stats['variablewise'][variable]
            table = PUBLISHED[variable]
            result.append(dict(area=area, variable=variable,
                published_mean=table['mean'], measured_gw_mean=native['mean'],
                ratio_published_mean_to_measured_gw=table['mean'] / native['mean'],
                diagnostic_table_divided_by_four={key: table[key] / 4 for key in ('mean', 'median', 'min', 'max', 'std')},
                difference_native_minus_table_divided_by_four={key: native[key] - table[key] / 4 for key in ('mean', 'median', 'min', 'max', 'std')}))
    return result


# Numerical evidence for the historical comparison of forecast sources (Appendix A (tab:data-historical-forecast-means)).
def main():
    frame, conflicts, filled = load('DE_AT_LU')
    report = dict(checked_utc=datetime.now(timezone.utc).isoformat(), model_fits=0,
                  published_daily_table2_page3=PUBLISHED,
                  convention='Power in GW = MW/1000; arithmetic mean of equally long physical 15-minute intervals per Berlin calendar day; missing native positions preserved; variable-specific complete days; no lag burn-in or holiday filter',
                  overlap_conflicts=conflicts, repaired_variable_quarters=filled,
                  historical_de_at_lu=[daily_stats(frame, '2015-01-01'), daily_stats(frame, '2015-01-05')])
    if (HERE / 'manifest.json').is_file():
        country, country_conflicts, rows = load_de_country(frame)
        report['historical_de_country'] = [daily_stats(country, '2015-01-01'), daily_stats(country, '2015-01-05')]
        report['de_country_overlap_conflicts'] = country_conflicts
        report['de_country_decoded_metadata'] = rows
        report['factor_four_diagnostic_only'] = factor_diagnostic(dict(
            DE_AT_LU=report['historical_de_at_lu'][0], DE_country=report['historical_de_country'][0]))
        report['factor_diagnostic_caution'] = 'Comparison of a suspected table scaling only; no source values, model units or geographic choice changed. A numerical match does not prove the original preprocessing.'
    (PROJECT / 'befunde').mkdir(exist_ok=True)
    (PROJECT / 'befunde/daily_source_comparison.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    for name in ('historical_de_at_lu', 'historical_de_country'):
        for item in report.get(name, []):
            print(name, item['start_inclusive'], 'days', item['days'], 'incomplete', item['incomplete_days_by_variable'])
            for variable, stat in item['variablewise'].items():
                print(variable, json.dumps({key: round(val, 5) if isinstance(val, float) else val for key, val in stat.items()}))


if __name__ == '__main__':
    main()
