"""Export the 18 numbered manuscript tables as CSV files."""

import csv
import json
from decimal import Decimal

from seminararbeit.pfade import HENRY_HUB, HISTORISCH, LASTGRENZEN, ROOT, ZEITVERGLEICH, sha256
from seminararbeit.robustheit.ohne_q4_2021 import OUTPUT as TRUNCATED

RESULTS = ZEITVERGLEICH / 'ergebnisse'
HISTORICAL = HISTORISCH / 'ergebnisse'
TABLES = ROOT / 'outputs/tables'
INDICES = {'daily': 'Daily', 'peak': 'Peak', 'offpeak': 'Off-peak'}
WINDOW = 'peak_minus_offpeak'
VARIABLES = {'wind_gw': 'Wind', 'solar_gw': 'Solar'}
PERIODS = {'early': '2019–2021', 'late': '2023–2025'}
GROUPS = ('low', 'middle', 'high')
MEASURES = ('median', 'spread')
SENSITIVITIES = ('P15/P85', 'P20/P80', 'Henry Hub', 'without Q4 2021')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(name, columns, rows):
    TABLES.mkdir(parents=True, exist_ok=True)
    with (TABLES / f'table_{name}.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(columns)
        writer.writerows(rows)


def one(rows, **keys):
    selected, = (row for row in rows if all(row.get(key) == value for key, value in keys.items()))
    return selected


def rounded(values, digits):
    return tuple(f'{value:.{digits}f}' for value in values)


def inference_columns(*labels):
    return tuple(f'{label} {stat}' for label in labels
                 for stat in ('estimate', '90% CI lower', '90% CI upper', 'p'))


def inference_cells(*rows):
    return tuple(cell for row in rows for cell in
                 (*rounded((row['estimate'], *row['ci90']), 3), f"{row['p_bootstrap']:.4f}"))


def export_descriptive_tables():
    directory = ZEITVERGLEICH / 'eda/output'
    market = read(directory / 'market_evidence.json')
    appendix = read(directory / 'appendix_values.json')
    forecasts = ('load_gw', 'wind_gw', 'solar_gw')
    forecast_columns = ('Load (GW)', 'Wind (GW)', 'Solar (GW)')
    write('1_annual_market', ('Year', 'Price P10 (EUR/MWh)', 'Median price (EUR/MWh)',
                             'Price P90 (EUR/MWh)', *forecast_columns, 'Residual load (GW)'),
          ((year, *rounded((row[key] for key in ('p10', 'p50', 'p90', *forecasts, 'residual_gw')), 1))
           for year, row in market['annual'].items()))

    def samples():
        for index, label in INDICES.items():
            for period, years in PERIODS.items():
                key = f'{period}_{index}'
                yield (label, years), appendix['sample'][key], appendix['price_moments'][key]

    write('2_estimation_samples', ('Index', 'Period', 'Days', *forecast_columns),
          ((*identifiers, row['n'], *rounded((row['statistics'][variable]['mean'] for variable in forecasts), 2))
           for identifiers, row, _ in samples()))
    moments = ('mean', 'variance', 'sd', 'skewness_adjusted', 'excess_kurtosis_adjusted')
    write('A1_price_moments', ('Index', 'Period', 'Days', 'Mean (EUR/MWh)', 'Variance ((EUR/MWh)^2)',
                              'SD (EUR/MWh)', 'Skewness', 'Excess kurtosis'),
          ((*identifiers, row['n'], *rounded((row[key] for key in moments), 2))
           for identifiers, _, row in samples()))
    write('A2_load_groups', ('Index', 'Period', 'P10 (GW)', 'P90 (GW)', 'Low N', 'Middle N', 'High N'),
          ((*identifiers, *rounded(row['load_cutoffs_gw'], 2), *(row['group_counts'][group] for group in GROUPS))
           for identifiers, row, _ in samples()))

    history = read(ROOT / 'befunde/daily_source_comparison.json')
    write('A3_historical_forecast_means', ('Series', 'Published', 'Published / 4', 'Germany (GW)', 'DE-AT-LU (GW)'),
          ((item['variable'].removesuffix('_gw').title(), *rounded((
              item['published_mean'], Decimal(str(item['published_mean'])) / 4, item['measured_gw_mean'],
              history['historical_de_at_lu'][0]['variablewise'][item['variable']]['mean']), 2))
           for item in history['factor_four_diagnostic_only'] if item['area'] == 'DE_country'))
    write('A4_matched_peak_offpeak', ('Year', 'Peak mean (EUR/MWh)', 'Off-peak mean (EUR/MWh)',
                                    'Peak minus Off-peak (EUR/MWh)', 'Peak higher (%)'),
          ((year, *rounded((row['peak'], row['offpeak']), 2), f"{row['difference']:+.2f}", f"{row['peak_higher']:.1f}")
           for year, row in appendix['matched_peak_offpeak'].items()))

    renewable_columns = read(ROOT / 'daten/erneuerbare_de_jahreswerte.json')
    annual_renewables = (dict(zip(renewable_columns, values, strict=True))
                         for values in zip(*renewable_columns.values(), strict=True))
    write('A5_renewable_energy_and_weather', ('Year', 'Wind capacity (GW)', 'Wind generation (TWh)',
                                            'Wind speed (m/s)', 'PV capacity (GW)', 'PV generation (TWh)',
                                            'Solar irradiation (kWh/m^2)'),
          ((row['year'], *rounded(((row['onshore_capacity_mw'] + row['offshore_capacity_mw']) / 1000,
                                    (row['onshore_generation_gwh'] + row['offshore_generation_gwh']) / 1000,
                                    row['land_wind_speed_mps'], row['pv_capacity_mw'] / 1000,
                                    row['pv_generation_gwh'] / 1000), 1), row['irradiation_kwh_per_m2'])
           for row in annual_renewables))


def contrast_keys(index, variable, target, group):
    return dict(index=index, variable=variable, target=target, group=group)


def export_primary_tables(primary, single):
    columns = inference_columns(*VARIABLES.values())
    write('3_period_contrasts', ('Index', 'Measure', 'Load', *columns),
          ((label, target.title(), group.title(), *inference_cells(*(
              one(primary, **contrast_keys(index, variable, target, group)) for variable in VARIABLES)))
           for index, label in INDICES.items() for target in MEASURES for group in GROUPS))
    write('B3_window_contrasts', ('Measure', 'Load', *columns),
          ((target.title(), group.title(), *inference_cells(*(
              one(primary, **contrast_keys(WINDOW, variable, target, group)) for variable in VARIABLES)))
           for target in MEASURES for group in GROUPS))

    for number, target in enumerate(MEASURES, start=1):
        write(f'B{number}_within_period_{target}', ('Index', 'Source', 'Load', *inference_columns(*PERIODS.values())),
              ((label, source, group.title(), *inference_cells(*(
                  one(single, period=period, **contrast_keys(index, variable, target, group)) for period in PERIODS)))
               for index, label in INDICES.items() for variable, source in VARIABLES.items() for group in GROUPS))


def export_historical_tables():
    published = read(HISTORICAL / 'original_tabellen_4_6.json')
    reconstructed = read(HISTORICAL / 'historische_ergebnisse.json')
    for number, target in enumerate(MEASURES, start=4):
        rows = []
        for index, label in INDICES.items():
            model = reconstructed[f'{index}_nonlinear']
            median = model['quantiles'].index(.5)
            for variable, source in VARIABLES.items():
                for group in GROUPS:
                    term = f'{variable}_{group}'
                    if target == 'median':
                        original = published['table4'][index][term][median]
                        estimate = model['coefficients'][median][model['terms'].index(term)]
                    else:
                        original = published['table6'][index][term]
                        estimate = one(model['spread_contrasts'][term], lower_quantile=.1, upper_quantile=.9)['estimate']
                    rows.append((label, source, group.title(), *rounded((original, 4 * original, estimate), 3)))
        write(f'B{number}_historical_{target}', ('Index', 'Source', 'Load', 'Published',
                                               'Published × 4', 'Reconstruction'), rows)


def export_sensitivity_tables(primary):
    cutoffs = read(LASTGRENZEN / 'robustheit_ergebnisse.json')['comparisons']
    gas = read(HENRY_HUB / 'gas_ergebnisse.json')['comparisons']
    truncated = read(TRUNCATED / 'zeitvergleich_ergebnisse.json')['comparisons']
    assert len(truncated) == 48

    def variants(keys):
        return (one(cutoffs, variant='t15_85', **keys), one(cutoffs, variant='t20_80', **keys),
                one(gas, model='nonlinear', **keys), one(truncated, **keys))

    sensitivity_tables = (
        ('B6_wind_period_sensitivity', 'Index', [(label, index, 'wind_gw') for index, label in INDICES.items()]),
        ('B7_solar_period_sensitivity', 'Index', [(label, index, 'solar_gw') for index, label in INDICES.items()]),
        ('B8_window_sensitivity', 'Source', [(source, WINDOW, variable) for variable, source in VARIABLES.items()]),
    )
    for name, first_column, sections in sensitivity_tables:
        write(name, (first_column, 'Measure', 'Load', *inference_columns(*SENSITIVITIES[:3])),
              ((label, target.title(), group.title(), *inference_cells(*variants(
                  contrast_keys(index, variable, target, group))[:3]))
               for label, index, variable in sections for target in MEASURES for group in GROUPS))
    write('B9_sensitivity_without_q4_2021', ('Contrast', 'Measure', 'Load', *inference_columns(*VARIABLES.values())),
          ((label, target.title(), group.title(), *inference_cells(*(
              one(truncated, **contrast_keys(index, variable, target, group)) for variable in VARIABLES)))
           for index, label in {**INDICES, WINDOW: 'Window'}.items() for target in MEASURES for group in GROUPS))

    summary = []
    for variable, source in VARIABLES.items():
        for target in MEASURES:
            selected = []
            for index in INDICES:
                for group in GROUPS:
                    keys = contrast_keys(index, variable, target, group)
                    if one(primary, **keys)['ci90'][1] < 0:
                        selected.append((index, group, variants(keys)))
            robust = [(index, group) for index, group, rows in selected if all(row['ci90'][1] < 0 for row in rows)]
            if robust:
                if len(robust) == len(INDICES) * len(GROUPS):
                    label = 'all nine contrasts'
                elif robust == [('daily', 'middle'), ('peak', 'low'), ('peak', 'middle')]:
                    label = 'middle-load Daily and low- and middle-load Peak'
                else:
                    label = ', '.join(f'{group}-load {INDICES[index]}' for index, group in robust)
                summary.append((f'{source} {target}, {label}', 'Yes', ''))
            for index, group, rows in selected:
                if (index, group) in robust:
                    continue
                failures = [name for name, row in zip(SENSITIVITIES, rows, strict=True) if row['ci90'][1] >= 0]
                summary.append((f'{source} {target}, {group}-load {INDICES[index]}', 'No', ', '.join(failures)))
    summary.sort(key=lambda row: row[1] == 'No')
    write('4_robustness_summary', ('Time contrast', 'Robust', 'Checks with intervals including zero'), summary)


def export_tables(results):
    primary = [row for row in results['comparisons'] if row['model'] == 'nonlinear']
    within_period = read(RESULTS / 'einzelzeitraeume.json')
    assert within_period['source_sha256'] == sha256(RESULTS / 'zeitvergleich_ergebnisse.json')
    assert within_period['bootstrap_repetitions'] == results['bootstrap_repetitions']
    assert len(primary) == 48 and len(within_period['rows']) == 72
    export_descriptive_tables()
    export_primary_tables(primary, within_period['rows'])
    export_historical_tables()
    export_sensitivity_tables(primary)
    export_table_notes()


def export_table_notes():
    import pandas as pd

    market = read(ZEITVERGLEICH / 'eda/output/market_evidence.json')
    history = read(ROOT / 'befunde/daily_source_comparison.json')['historical_de_country'][0]['variablewise']
    model = read(HISTORICAL / 'historische_ergebnisse.json')['offpeak_nonlinear']
    frame = pd.read_json(HISTORICAL / 'index_offpeak.json', orient='table').iloc[model['lags']:]
    high_solar = frame.loc[frame['load_gw'] >= model['load_cutoffs_before_lags'][1], 'solar_gw']
    lines = (
        '# Numerical notes to the tables', '',
        f"Table 1 uses {market['price_days']:,} complete price days and "
        f"{market['joint_days']:,} days with complete prices and forecasts.", '',
        f"Table A.3 uses {history['load_gw']['n']:,} complete load days, "
        f"{history['wind_gw']['n']:,} complete wind days, and {history['solar_gw']['n']:,} complete solar days.", '',
        f'Table B.5 reports a mean of {high_solar.mean():.3f} GW, a standard deviation of '
        f'{high_solar.std():.3f} GW, and {len(high_solar)} days for high-load Off-peak solar.', '',
    )
    (TABLES / 'notes.md').write_text('\n'.join(lines), encoding='utf-8')
