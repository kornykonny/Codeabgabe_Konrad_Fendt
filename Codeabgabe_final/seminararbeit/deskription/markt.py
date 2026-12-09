"""Reproduce the market evidence and figures in Chapters 2 and 3 and Appendix A."""
from __future__ import annotations

import math

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, StrMethodFormatter
import numpy as np
import pandas as pd

from seminararbeit.deskription.grundlagen import (
    COLORS, FIGURES, OUT, PROJECT, RESULTS, manual_hazen, plot_style,
    write_json,
)
from seminararbeit.zeitvergleich.stichprobe import (
    PERIODS, VALUE_COLUMNS, approved_raw_data, calendar_frame, matlab_quantile,
)

PRICE, LOAD, WIND, SOLAR = VALUE_COLUMNS
RESIDUAL = 'residual_gw'
FORECASTS = [LOAD, WIND, SOLAR, RESIDUAL]
TZ = 'Europe/Berlin'
YEARS = range(2019, 2026)
LABELS = {'early': '2019–2021', 'late': '2023–2025'}
STYLES = {'early': '-', 'late': '--'}
GRID = '#E1E5E8'
INK = '#26323A'
CRISIS = '#F3E9DF'
TRANSITION = '#888A87'


# Aggregate daily and hourly observations for the chronology, profiles, and negative prices (Sections 3.3–3.5).
def build_intervals(quarters):
    """Keep local dates and aggregate hours in UTC to retain both autumn hours."""
    local = quarters.index.tz_convert(TZ)
    dates = local.tz_localize(None).normalize()
    days = quarters.groupby(dates)
    daily = days.mean().mask(days.count().ne(days.size(), axis=0))
    daily.index.name = 'date'
    assert len(daily) == 2557 and days.size().isin([92, 96, 100]).all()

    hours = quarters.resample('h')
    hourly = hours.mean().mask(hours.count().ne(4))
    assert hours.size().eq(4).all()
    switch = pd.Timestamp('2025-10-01', tz=TZ).tz_convert('UTC')
    varying = hours[PRICE].max().ne(hours[PRICE].min()) & hourly[PRICE].notna()
    assert not varying.loc[varying.index < switch].any()
    assert varying.loc[varying.index >= switch].any()
    hourly_local = hourly.index.tz_convert(TZ)
    hourly_dates = hourly_local.tz_localize(None).normalize()
    hourly['date'] = hourly_dates
    hourly['hour'] = hourly_local.hour
    hourly['working_day'] = calendar_frame(daily.index).working_day.loc[hourly_dates].to_numpy()
    for frame in (daily, hourly):
        frame[RESIDUAL] = frame[LOAD] - frame[WIND] - frame[SOLAR]
    return daily, hourly


def quantiles(prices):
    probabilities = [.1, .5, .9]
    estimated = matlab_quantile(prices.to_numpy(), probabilities)
    np.testing.assert_allclose(estimated, manual_hazen(prices, probabilities), atol=1e-10)
    return dict(zip(('p10', 'p50', 'p90'), estimated.tolist()))


def negative_share(prices):
    count = int((prices < 0).sum())
    return dict(hours=len(prices), negative_hours=count, percent=100 * count / len(prices))


# Compile monthly and annual statistics for 2019–2025, including 2022 (Sections 3.3 and 3.5).
def chronology(daily, hourly):
    monthly = {
        str(month): dict(n=len(group), **quantiles(group))
        for month, group in daily[PRICE].dropna().groupby(daily.index.to_period('M'))
    }
    assert len(monthly) == 84
    annual = {}
    for year in YEARS:
        days = daily.loc[daily.index.year == year]
        prices = days[PRICE].dropna()
        joint = days.dropna(subset=VALUE_COLUMNS)
        hours = hourly.loc[hourly.date.dt.year == year, PRICE].dropna()
        negative = negative_share(hours)
        annual[year] = dict(
            days=len(prices), joint_days=len(joint), **quantiles(prices),
            **joint[FORECASTS].mean().to_dict(), negative=negative,
        )
        assert len(days) * 24 == int((hourly.date.dt.year == year).sum())
        np.testing.assert_allclose(
            annual[year][RESIDUAL],
            annual[year][LOAD] - annual[year][WIND] - annual[year][SOLAR],
            atol=1e-10,
        )
    return monthly, annual


# Calculate hourly profiles and negative-price shares for both estimation periods (Sections 3.4–3.5).
def period_profiles(hourly):
    profiles, negatives = {}, {}
    for key in LABELS:
        start, end = map(pd.Timestamp, PERIODS[key])
        selected = hourly.loc[(hourly.date >= start) & (hourly.date < end)]
        price_groups = selected.dropna(subset=[PRICE]).groupby('hour')[PRICE]
        negatives[key] = [negative_share(prices) for _, prices in price_groups]
        assert sum(row['negative_hours'] for row in negatives[key]) == int((selected[PRICE] < 0).sum())

        joint = selected.dropna(subset=VALUE_COLUMNS)
        profiles[key] = {}
        for working, rows in joint.groupby('working_day'):
            by_hour = rows.groupby('hour')
            profile = by_hour[[WIND, SOLAR, RESIDUAL]].mean()
            profile[PRICE] = by_hour[PRICE].median()
            profile['n'] = by_hour.size()
            assert profile.index.tolist() == list(range(24))
            profiles[key]['working' if working else 'other'] = profile.to_dict(orient='list')
    return profiles, negatives


def validate_aggregates(quarters, daily, hourly):
    """Check joins and the two time aggregations against independent calculations."""
    for period in LABELS:
        saved = pd.read_json(RESULTS / f'index_{period}_daily.json', orient='table')
        np.testing.assert_allclose(
            daily.loc[saved.index, VALUE_COLUMNS], saved[VALUE_COLUMNS],
            rtol=1e-12, atol=1e-10, equal_nan=True,
        )
    blocks = quarters[PRICE].to_numpy().reshape(-1, 4)
    complete = np.isfinite(blocks).all(axis=1)
    np.testing.assert_array_equal(hourly[PRICE].notna(), complete)
    price_check = np.fromiter(
        (math.fsum(block) / 4 for block in blocks[complete]), dtype=float,
    )
    np.testing.assert_allclose(hourly.loc[complete, PRICE], price_check, atol=1e-10)
    np.testing.assert_array_equal(hourly.loc[complete, PRICE] < 0, price_check < 0)
    counts = hourly.groupby('date').size()
    assert counts.isin([23, 24, 25]).all()
    assert counts.eq(23).sum() == counts.eq(25).sum() == len(YEARS)


def style_axis(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color=GRID, linewidth=.55)
    ax.set_axisbelow(True)


def save(fig, stem):
    FIGURES.mkdir(parents=True, exist_ok=True)
    metadata = {'CreationDate': None} if plt.rcParams['savefig.format'] == 'pdf' else {'Date': None}
    fig.savefig(FIGURES / (stem + '.' + plt.rcParams['savefig.format']), metadata=metadata)
    plt.close(fig)


# Plot the monthly median and P10–P90 range of Daily prices (Section 3.3 (fig:data-market-chronology)).
def plot_chronology(monthly):
    values = pd.DataFrame.from_dict(monthly, orient='index')
    months = pd.to_datetime(values.index) + pd.Timedelta(days=14)
    fig, ax = plt.subplots(figsize=(6.55, 2.65), layout='constrained')
    ax.axvspan(pd.Timestamp('2022-01-01'), pd.Timestamp('2023-01-01'), color=CRISIS)
    ax.fill_between(months, values.p10, values.p90, color='#BCD1DF', label='Empirical P10–P90')
    ax.plot(months, values.p50, color=COLORS['early'], linewidth=1.6, label='Monthly median')
    ax.axhline(0, color='#78838A', linewidth=.55)
    ax.set(xlim=(pd.Timestamp('2019-01-01'), pd.Timestamp('2025-12-31')), ylabel='EUR/MWh')
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.legend(loc='upper left', frameon=False, ncol=2)
    style_axis(ax)
    save(fig, 'market_chronology')


# Plot price and forecast profiles by local delivery hour (Section 3.4 (fig:data-hourly-profiles)).
def plot_profiles(profiles):
    variables = [(PRICE, 'Price median\n(EUR/MWh)'), (RESIDUAL, 'Residual load\n(GW)'),
                 (WIND, 'Wind forecast\n(GW)'), (SOLAR, 'Solar forecast\n(GW)')]
    fig, axes = plt.subplots(4, 2, figsize=(6.55, 4.1), sharex=True, sharey='row')
    fig.subplots_adjust(left=.22, right=.985, bottom=.13, top=.86, hspace=.32, wspace=.10)
    for col, (day, title) in enumerate((('working', 'Working days'),
                                        ('other', 'Non-working days'))):
        axes[0, col].set_title(title, fontsize=9.5, pad=5)
        for row, (variable, name) in enumerate(variables):
            ax = axes[row, col]
            ax.axvspan(9, 21, color='#EEF1F2')
            for key, label in LABELS.items():
                ax.plot(range(24), profiles[key][day][variable], STYLES[key],
                        color=COLORS[key], label=label, linewidth=1.35)
            if col == 0:
                ax.set_ylabel(name, rotation=0, ha='right', va='center', fontsize=8.5)
                ax.yaxis.set_label_coords(-.18, .5)
            style_axis(ax)
            ax.set(xlim=(0, 23.2), xticks=[0, 3, 6, 9, 12, 15, 18, 21])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.56, .995), ncol=2, frameon=False)
    fig.supxlabel('Local delivery hour (start)', fontsize=9, y=.025)
    save(fig, 'market_hourly_profiles')


# Plot the share of negative-price hours by year and time of day (Section 3.5 (fig:data-negative-hours)).
def plot_negative(annual, negatives):
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.55, 2.65), layout='constrained')
    shares = [annual[year]['negative']['percent'] for year in YEARS]
    colors = [COLORS['early']] * 3 + [TRANSITION] + [COLORS['late']] * 3
    bars = left.bar(list(YEARS), shares, color=colors, width=.68)
    left.bar_label(bars, fmt='%.1f', fontsize=7, padding=2)
    left.set(xticks=list(YEARS), xticklabels=[str(year)[2:] for year in YEARS],
             xlabel='Calendar year (20xx)', ylabel='Negative prices (%)',
             ylim=(0, 1.15 * max(shares)))
    left.set_title('Annual share', loc='left', fontsize=9.5)
    for key, label in LABELS.items():
        right.plot(range(24), [row['percent'] for row in negatives[key]], STYLES[key],
                   color=COLORS[key], label=label, linewidth=1.55)
    right.set(xlim=(0, 23), ylim=(0, None), xticks=[0, 4, 8, 12, 16, 20, 23],
              xlabel='Local delivery hour (start)')
    right.set_title('Share by delivery hour', loc='left', fontsize=9.5)
    right.legend(loc='upper left', frameon=False, fontsize=8)
    style_axis(left)
    style_axis(right)
    save(fig, 'market_negative_prices')


# Plot capacity, generation, and weather by technology (Appendix A (fig:data-renewable-capacity-weather)).
def plot_renewable_evidence(annual):
    years = annual['year']
    headings = ('Installed capacity (GW)', 'Gross generation (TWh)', 'Weather')
    panels = (
        (annual['onshore_capacity_mw'] / 1000, (51, 70), (52, 60, 68), '{x:.0f}'),
        (annual['onshore_generation_gwh'] / 1000, (88, 122), (90, 100, 110, 120), '{x:.0f}'),
        (annual['land_wind_speed_mps'], (5.16, 6.20), (5.2, 5.6, 6.0), '{x:.1f}'),
        (annual['offshore_capacity_mw'] / 1000, (7.1, 10.1), (7.5, 8.5, 9.5), '{x:.1f}'),
        (annual['offshore_generation_gwh'] / 1000, (23, 28), (24, 26, 28), '{x:.0f}'),
        (annual['offshore_wind_speed_mps'], (8.48, 9.52), (8.6, 9.0, 9.4), '{x:.1f}'),
        (annual['pv_capacity_mw'] / 1000, (43, 125), (50, 75, 100, 125), '{x:.0f}'),
        (annual['pv_generation_gwh'] / 1000, (40, 97), (40, 60, 80), '{x:.0f}'),
        (annual['irradiation_kwh_per_m2'], (1079, 1242), (1100, 1150, 1200), '{x:,.0f}'),
    )
    fig, axes = plt.subplots(3, 3, figsize=(6.55, 4.60), sharex=True)
    fig.subplots_adjust(left=.205, right=.965, bottom=.125, top=.815, hspace=.48, wspace=.39)
    for ax, heading in zip(axes[0], headings, strict=True):
        position = ax.get_position()
        fig.text((position.x0 + position.x1) / 2, .90, heading, ha='center', fontsize=9.5)
    for ax, name in zip(axes[:, 0], ('Onshore wind', 'Offshore wind', 'Solar PV'), strict=True):
        ax.set_ylabel(name, rotation=0, ha='right', va='center', fontsize=9)
        ax.yaxis.set_label_coords(-.30, .5)

    before = years <= 2021
    transition = years.between(2021, 2023)
    crisis = years == 2022
    after = years >= 2023
    markers = dict(marker='o', markersize=2.8)
    for ax, (values, limits, ticks, fmt) in zip(axes.flat, panels, strict=True):
        ax.set(xlim=(2018.75, 2025.25), ylim=limits, xticks=years,
               xticklabels=[str(year)[2:] for year in years])
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(StrMethodFormatter(fmt))
        ax.plot(years[transition], values[transition], color=TRANSITION, linewidth=.8)
        ax.plot(years[before], values[before], STYLES['early'], color=COLORS['early'],
                label=LABELS['early'], linewidth=1.35, **markers)
        ax.plot(years[crisis], values[crisis], linestyle='none', color=TRANSITION,
                label='2022', **markers)
        ax.plot(years[after], values[after], STYLES['late'], color=COLORS['late'],
                label=LABELS['late'], linewidth=1.35, **markers)
        style_axis(ax)

    axes[0, 2].set_title('Wind speed at 100 m (m/s)', fontsize=8.5, pad=4)
    axes[2, 2].set_title('Global irradiation (kWh/m²)', fontsize=8.5, pad=4)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.585, .995), ncol=3, frameon=False)
    fig.supxlabel('Calendar year (20xx)', x=.585, y=.025, fontsize=9)
    save(fig, 'renewable_capacity_generation_weather')


# Plot renewable capacity, generation, and weather from official annual figures (Section 3.3 and Appendix A).
def build_renewable_evidence():
    annual = pd.read_json(PROJECT / 'daten/erneuerbare_de_jahreswerte.json')
    if annual['year'].tolist() != list(YEARS):
        raise ValueError('Expected German renewable energy observations for 2019–2025')
    plot_style()
    plot_renewable_evidence(annual)


# Draw the stylised merit order (Section 2.1 (fig:merit-order-mechanisms)).
def plot_merit_order():
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.55, 2.1), sharey=True, layout='constrained')
    threshold = .68
    quantities = np.array([0, threshold, 1])
    supply = np.array([.15, .45, .90])
    higher = supply + np.array([0, .17, .24])
    early, late = COLORS['early'], COLORS['late']
    r1, r0 = .53, .84
    left.plot(quantities, supply, color=early)
    for x, label in ((r1, r'$R_1$'), (r0, r'$R_0$')):
        y = np.interp(x, quantities, supply)
        left.plot([0, x, x], [y, y, 0], ':', color=early, linewidth=.85)
        left.scatter(x, y, color=early, s=17, zorder=3)
        left.text(x, -.025, label, ha='center', va='top')
    left.annotate('', xy=(r1, .13), xytext=(r0, .13),
                  arrowprops={'arrowstyle': '->', 'color': INK, 'linewidth': .8})
    left.text(.045, .48, 'Lower-cost offers', fontsize=8)
    left.annotate('Higher-cost offers', xy=(.94, np.interp(.94, quantities, supply)),
                  xytext=(.63, 1.07), ha='center', fontsize=8,
                  arrowprops={'arrowstyle': '-', 'color': INK, 'linewidth': .65})
    left.set_title('(a) Lower residual load', loc='left', fontsize=10)
    left.set_ylabel('Price')

    right.plot(quantities, supply, color=early, label='Initial supply')
    right.plot(quantities, higher, '--', color=late, label='Higher-cost supply')
    x = r0
    for curve, color in ((supply, early), (higher, late)):
        y = np.interp(x, quantities, curve)
        right.hlines(y, 0, x, color=color, linestyle=':', linewidth=.85)
        right.scatter(x, y, color=color, s=17, zorder=3)
    right.vlines(x, 0, np.interp(x, quantities, higher), color='#66727A', linestyle=':', linewidth=.85)
    right.text(x, -.025, r'$R$', ha='center', va='top')
    right.set_title('(b) Higher marginal costs', loc='left', fontsize=10)
    right.legend(loc='upper left', frameon=False, fontsize=8)
    breakpoint_style = dict(marker='D', s=32, facecolors='white', linewidths=1.15, zorder=4)
    for ax, upper_curve in ((left, supply), (right, higher)):
        ax.vlines(threshold, 0, upper_curve[1], color='#66727A', linestyle=':', linewidth=.7)
        ax.scatter(threshold, supply[1], edgecolors=early, **breakpoint_style)
        ax.text(threshold, -.025, r'$R^\ast$', ha='center', va='top')
    right.scatter(threshold, higher[1], edgecolors=late, **breakpoint_style)
    for ax in (left, right):
        ax.spines[['top', 'right']].set_visible(False)
        ax.set(xlim=(0, 1.025), ylim=(0, 1.19), xticks=[], yticks=[], xlabel='Residual load')
        ax.xaxis.labelpad = 12
    save(fig, 'merit_order_mechanisms')


def main():
    quarters, source = approved_raw_data()
    daily, hourly = build_intervals(quarters)
    validate_aggregates(quarters, daily, hourly)
    monthly, annual = chronology(daily, hourly)
    profiles, negatives = period_profiles(hourly)
    write_json(OUT / 'market_evidence.json', dict(
        source=source,
        annual=annual, monthly=monthly, hourly_profiles=profiles, hourly_negative=negatives,
        price_days=int(daily[PRICE].notna().sum()),
        joint_days=int(daily[VALUE_COLUMNS].notna().all(axis=1).sum()),
        price_hours=int(hourly[PRICE].notna().sum()),
        joint_hours=int(hourly[VALUE_COLUMNS].notna().all(axis=1).sum()),
        timezone=TZ,
        price_rule='Complete price days/hours, physical-time weights, no lag trim.',
        forecasts_rule='Annual means of jointly complete day averages. Hourly profiles on jointly complete hours.',
        negative_rule='Strictly negative physical-hour mean, pooled over observed hours by bin.',
        model_fits=0,
    ))
    plot_style()
    plot_chronology(monthly)
    plot_profiles(profiles)
    plot_negative(annual, negatives)
    plot_merit_order()
    build_renewable_evidence()
    print(f'Described {len(daily)} dates and {len(hourly)} physical hours. No new fits.')


if __name__ == '__main__':
    main()
