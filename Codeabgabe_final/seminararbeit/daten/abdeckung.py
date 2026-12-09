"""Audit coverage of the local ENTSO-E snapshots."""
from datetime import datetime, timezone
from collections import defaultdict
import argparse
import json

import numpy as np
import pandas as pd

from seminararbeit.pfade import ROOT
from seminararbeit.daten.entsoe_xml import decode_file, combine_observations
from seminararbeit.pfade import save_json

AREAS = {'DE_AT_LU': '10Y1001A1001A63L', 'DE_LU': '10Y1001A1001A82H'}
VARIABLES=('price_eur_mwh','load_mw','wind_onshore_mw','wind_offshore_mw','solar_mw')
PRODUCTS={'price':('price_eur_mwh',),'load_forecast':('load_mw',),
          'generation_forecast':('wind_onshore_mw','wind_offshore_mw','solar_mw')}
RANGES={'DE_AT_LU':('2015-01-01','2018-01-30'), 'DE_LU':('2019-01-01','2026-01-01')}
FOLDERS={'DE_AT_LU':('de_at_lu_2015_2018',),'DE_LU':('de_lu_2018_2021','de_lu_2022_2025')}
REPAIR=ROOT/'daten/roh/entsoe_api_repairs'


# Load prices and forecasts by bidding zone on the expected quarter-hour grid (Section 3.1).
def load(area):
    parts=defaultdict(list)
    for folder in FOLDERS[area]:
        for path in sorted((ROOT/'daten/roh'/folder).glob('*.xml')):
            kind=next(kind for kind in PRODUCTS if '_'+kind+'_' in path.name)
            decoded,_=decode_file(path,kind,AREAS[area])
            for variable,series in decoded.items(): parts[variable].extend(series)
    frame,conflicts=combine_observations(parts)
    for variable in VARIABLES:
        if variable not in frame: frame[variable]=np.nan
    start,end=RANGES[area]
    expected=pd.date_range(pd.Timestamp(start,tz='Europe/Berlin'),
                           pd.Timestamp(end,tz='Europe/Berlin'),freq='15min',inclusive='left').tz_convert('UTC')
    frame=frame.reindex(index=expected,columns=VARIABLES)
    filled=0
    if REPAIR.exists():
        for path in sorted(REPAIR.glob(area+'_*.xml')):
            kind=next(kind for kind in PRODUCTS if '_'+kind+'_' in path.name)
            decoded,_=decode_file(path,kind,AREAS[area])
            incoming,_=combine_observations(decoded)
            incoming=incoming.reindex(frame.index)
            for variable in incoming:
                target=frame[variable].isna() & incoming[variable].notna()
                filled += int(target.sum())
                frame.loc[target,variable]=incoming.loc[target,variable]
    return frame,conflicts,filled


# Verify raw data coverage by zone and product before forming price windows (Sections 3.1–3.2).
def audit():
    reports, missing = [], []
    for area in RANGES:
        frame,conflicts,filled=load(area)
        local=frame.index.tz_convert('Europe/Berlin')
        dates=pd.Index(local.strftime('%Y-%m-%d'),name='date')
        peak=(local.hour>=9)&(local.hour<21)
        missing_mask=frame.isna()
        gaps={variable:int(missing_mask[variable].sum()) for variable in VARIABLES}
        incomplete={}
        for name,mask in [('daily',np.ones(len(frame),dtype=bool)),('peak_hours',peak),('offpeak_hours',~peak)]:
            counts=missing_mask.loc[mask].groupby(dates[mask]).sum()
            incomplete[name]=int(counts.gt(0).any(axis=1).sum())
        for kind,variables in PRODUCTS.items():
            product_gaps=missing_mask[list(variables)].any(axis=1).groupby(dates).any()
            gap_dates=product_gaps.index[product_gaps].tolist()
            for day in gap_dates:
                counts=missing_mask.loc[dates==day,list(variables)].sum()
                missing.append(dict(area=area,date=day,kind=kind,
                                    **{variable:int(counts[variable]) for variable in variables}))
        reports.append(dict(area=area,start=RANGES[area][0],end_exclusive=RANGES[area][1],
                            expected_quarters=len(frame),missing_quarters=gaps,
                            incomplete_days=incomplete,existing_overlap_conflicts=conflicts,
                            repaired_variable_quarters=filled))
    result=dict(checked_utc=datetime.now(timezone.utc).isoformat(),
                ranges=reports,missing_dates=missing,
                definition='Physical 15-minute coverage; price-index calendars and price lags are not yet applied',
                repair_policy='Local repair snapshots fill gaps in the baseline observations',
                model_fits=0)
    save_json(ROOT / 'befunde/entsoe_coverage.json', result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    result = audit()
    print(json.dumps(result['ranges'], ensure_ascii=False), flush=True)


if __name__=='__main__':
    main()
