"""Period and window contrasts shown in the paper."""

COLORS = {'early': '#2563a5', 'late': '#c65d1c'}

def plot_manuscript_contrasts(results, target, destination):
    import matplotlib.pyplot as plt

    rows = {(row['variable'], row['index'], row['group']): row for row in results['comparisons']
            if row['model'] == 'nonlinear' and row['target'] == target}
    groups = ('low', 'middle', 'high')
    series = (
        ('daily', 'Daily', 'o', '#333333'),
        ('peak', 'Peak', 's', COLORS['early']),
        ('offpeak', 'Off-peak', '^', COLORS['late']),
    )
    if target == 'spread':
        series += (('peak_minus_offpeak', 'Window contrast', 'D', '#754895'),)
        scales = ((-4.1, 2.4, [-4, -3, -2, -1, 0, 1, 2]),
                  (-15, 8, [-15, -10, -5, 0, 5]))
        offsets = (-.30, -.10, .10, .30)
        height = 2.48
        filename = 'spread_contrasts'
    else:
        scales = ((-5, 4, [-4, -2, 0, 2, 4]),) * 2
        offsets = (-.20, 0, .20)
        height = 2.20
        filename = 'median_period_contrasts'

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(6.3, height), layout='constrained')
    panels = (('wind_gw', 'A. Wind'), ('solar_gw', 'B. Solar'))
    for ax, (variable, title), (left, right, ticks) in zip(axes, panels, scales, strict=True):
        ax.set_title(title, loc='left', fontsize=9.5, pad=9)
        ax.axvline(0, color='#606060', linewidth=.85)
        ax.grid(axis='x', color='#dedede', linewidth=.55)
        ax.set_axisbelow(True)
        ax.set_xticks(ticks)
        ax.set_xlim(left, right)
        ax.tick_params(axis='both', labelsize=9, length=0)
        ax.spines[['left', 'top', 'right']].set_visible(False)
        ax.spines['bottom'].set_color('#999999')

        for (index, label, marker, color), offset in zip(series, offsets, strict=True):
            ax.plot([], [], linestyle='none', marker=marker, markersize=4, color=color, label=label)
            for position, group in enumerate(groups):
                row = rows[variable, index, group]
                y = position + offset
                lower, upper = row['ci90']
                if upper < left or lower > right:
                    edge, direction = (left, '<') if upper < left else (right, '>')
                    ax.plot(edge, y, marker=direction, color=color, markersize=4, clip_on=False)
                    continue
                ax.hlines(y, max(lower, left), min(upper, right), linewidth=1.3, color=color)
                if lower < left:
                    ax.plot(left, y, marker='<', color=color, markersize=4, clip_on=False)
                if upper > right:
                    ax.plot(right, y, marker='>', color=color, markersize=4, clip_on=False)
                if left <= row['estimate'] <= right:
                    ax.plot(row['estimate'], y, marker=marker, color=color, markersize=4)

    axes[0].set_yticks(range(len(groups)), ['Low load', 'Middle load', 'High load'])
    axes[0].set_ylim(2.53, -.53)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', frameon=False, ncol=len(series),
               fontsize=8.5, handletextpad=.35, handlelength=1, columnspacing=1)
    fig.supxlabel(f'Change in {target} slope (EUR/MWh per GW)', fontsize=9)
    path = destination / (filename + '.' + plt.rcParams['savefig.format'])
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {'Date': None} if path.suffix == '.svg' else None
    fig.savefig(path, metadata=metadata)
    plt.close(fig)
