"""Calculate the descriptive statistics reported in Appendix A."""
from seminararbeit.deskription.grundlagen import load_samples, write_json, OUT
from seminararbeit.deskription.preisverteilung import moment_values
from seminararbeit.deskription.markt import PRICE, build_intervals
from seminararbeit.zeitvergleich.stichprobe import approved_raw_data

# Save the figures underlying the data tables in Appendix A.
def main():
    summaries, samples, inputs, checks = load_samples()
    # Compare both windows on the same working days (Appendix A).
    quarterly, _ = approved_raw_data()
    _, hourly = build_intervals(quarterly)
    work = hourly.loc[hourly['working_day']].copy()
    work['peak'] = work['hour'].between(9, 20)
    groups = work.groupby(['date', 'peak'])[PRICE]
    prices = groups.mean().where(groups.count() == groups.size()).unstack().dropna()
    prices.columns = ['offpeak', 'peak']
    prices['difference'] = prices['peak'] - prices['offpeak']
    prices['peak_higher'] = prices['difference'] > 0
    annual = prices.groupby(prices.index.year).mean()
    annual['peak_higher'] *= 100
    write_json(OUT / 'appendix_values.json', dict(
        sample=summaries, price_moments={key: moment_values(frame[PRICE].to_numpy())
                                        for key, frame in samples.items()},
        matched_peak_offpeak={str(year): values for year, values in annual.to_dict('index').items()},
        input_hashes=inputs, checks=checks))
    print(annual.round(3).to_string())

if __name__ == '__main__':
    main()
