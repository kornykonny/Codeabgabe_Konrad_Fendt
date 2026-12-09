"""Descriptive moments and the empirical price distribution."""
import math
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy import stats
from seminararbeit.deskription.grundlagen import PERIODS, INDICES, LABELS, COLORS, save_figure


# Summarise price distributions by index and period (Appendix A (tab:data-price-moments)).
def moment_values(values):
    values = np.asarray(values, dtype=float)
    assert np.isfinite(values).all() and len(values) > 3
    n = len(values)
    mean = math.fsum(values) / n
    central = {power: math.fsum((float(value) - mean)**power for value in values) / n
               for power in (2, 3, 4)}
    m2, m3, m4 = (central[power] for power in (2, 3, 4))
    assert m2 > 0
    variance = n / (n-1) * m2
    g1 = m3 / m2**1.5
    g2 = m4 / m2**2 - 3
    adjusted_skewness = math.sqrt(n*(n-1)) / (n-2) * g1
    adjusted_excess = (n-1) / ((n-2)*(n-3)) * ((n+1)*g2 + 6)
    np.testing.assert_allclose([variance, adjusted_skewness, adjusted_excess],
                               [np.var(values, ddof=1), stats.skew(values, bias=False, nan_policy='raise'),
                                stats.kurtosis(values, fisher=True, bias=False, nan_policy='raise')],
                               atol=1e-10, rtol=1e-12)
    return dict(n=n, mean=mean, variance=variance, sd=math.sqrt(variance),
                skewness_adjusted=adjusted_skewness, excess_kurtosis_adjusted=adjusted_excess,
                pearson_kurtosis_adjusted=adjusted_excess + 3,
                central_moment_2=m2, central_moment_3=m3, central_moment_4=m4,
                skewness_unadjusted=g1, excess_kurtosis_unadjusted=g2)


def empirical_cdf(values):
    unique, counts = np.unique(np.asarray(values, dtype=float), return_counts=True)
    cumulative = np.cumsum(counts) / len(values) * 100
    assert np.all(np.diff(unique) > 0) and np.all(np.diff(cumulative) > 0)
    assert cumulative[-1] == 100
    # Check both jumps and an independent grid against direct indicator counts.
    thresholds = np.unique(np.r_[unique, [0, 50, 100, 150, 200]])
    ordered = np.sort(values)
    right = np.searchsorted(ordered, thresholds, side='right') / len(values) * 100
    direct = np.array([np.count_nonzero(values <= threshold) / len(values) * 100 for threshold in thresholds])
    np.testing.assert_array_equal(right, direct)
    return dict(price_eur_mwh=unique.tolist(), cumulative_percent=cumulative.tolist(),
                counts=counts.tolist(), n=len(values),
                at_thresholds={str(threshold): float(np.count_nonzero(values <= threshold) / len(values) * 100)
                               for threshold in (0, 50, 100, 150, 200)})


# Plot the empirical price distributions for the three indices (Appendix A (fig:data-price-cdfs)).
def cdf_figure(cdfs):
    low = math.floor(min(min(item['price_eur_mwh']) for item in cdfs.values()) / 100) * 100
    high = math.ceil(max(max(item['price_eur_mwh']) for item in cdfs.values()) / 100) * 100
    fig = plt.figure(figsize=(160 / 25.4, 111 / 25.4))
    for row, (bottom, limits) in enumerate(((.56, (-60, 200)), (.15, (low, high)))):
        for column, index in enumerate(INDICES):
            ax = fig.add_axes([.09 + column*.305, bottom, .275, .30])
            for period in PERIODS:
                values = cdfs[period + '_' + index]
                xs = np.r_[low, values['price_eur_mwh'], high]
                ys = np.r_[0., values['cumulative_percent'], 100.]
                ax.step(xs, ys, where='post', color=COLORS[period], lw=1.05,
                        linestyle='-' if period == 'early' else (0, (4, 2)))
            ax.set_xlim(*limits)
            ax.set_ylim(0, 100)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.set_xticks([0, 50, 100, 150, 200] if row == 0 else [0, 200, 400, 600])
            if column:
                ax.set_yticklabels([])
            ax.tick_params(axis='both', labelsize=7.6, length=2.5, width=.5, pad=2)
            ax.axvline(0, color='#DADADA', lw=.45, zorder=0)
            for side in ('top', 'right'):
                ax.spines[side].set_visible(False)
            for side in ('left', 'bottom'):
                ax.spines[side].set_color('#AAAAAA')
            if row == 0:
                ax.set_title(LABELS[index], fontsize=9.5, loc='left', pad=7)
    fig.text(.09, .925, 'Detail: −60 to 200 EUR/MWh', color='#555555', fontsize=8)
    fig.text(.09, .49, 'Complete observed price range', color='#555555', fontsize=8)
    fig.text(.012, .505, 'Empirical cumulative share (%)', rotation=90,
             fontsize=8.5, va='center')
    fig.text(.535, .035, 'Price (EUR/MWh)', ha='center', fontsize=9)
    handles = [Line2D([], [], color=COLORS[period], lw=1.2,
                      linestyle='-' if period == 'early' else (0, (4, 2)), label=LABELS[period]) for period in PERIODS]
    fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(.985, 1.005),
               ncol=2, frameon=False, fontsize=8.5, columnspacing=1.3)
    save_figure(fig, 'price_empirical_cdfs')
    return dict(detail_range_eur_mwh=[-60, 200], full_range_eur_mwh=[low, high],
                full_sample_denominator_both_views=True)
