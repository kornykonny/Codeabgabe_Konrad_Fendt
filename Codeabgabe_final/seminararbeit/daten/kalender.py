"""German delivery calendar with national holidays and designated bridge days."""
from datetime import date, timedelta

import pandas as pd
from dateutil.easter import easter


def national_holidays(year):
    fixed = {(1, 1): "New Year's Day", (5, 1): 'Labour Day',
             (10, 3): 'German Unity Day', (12, 25): 'Christmas Day',
             (12, 26): 'Second Day of Christmas'}
    days = {date(year, month, day): name for (month, day), name in fixed.items()}
    sunday = easter(year)
    days.update({sunday + timedelta(days=offset): name for offset, name in
                 [(-2, 'Good Friday'), (1, 'Easter Monday'), (39, 'Ascension Day'),
                  (50, 'Whit Monday')]})
    if year == 2017:
        days[date(2017, 10, 31)] = 'Reformation Day (national holiday in 2017 only)'
    return days


# Identify Peak working days and build the regression calendar indicators (Sections 3.2 and 4.1).
def calendar_frame(dates):
    dates = pd.DatetimeIndex(dates)
    holidays = {}
    for year in range(int(dates.year.min()) - 1, int(dates.year.max()) + 2):
        holidays.update(national_holidays(year))
    bridges = {}
    for stamp, name in holidays.items():
        if stamp.weekday() in (1, 3):
            bridge = stamp + timedelta(days=-1 if stamp.weekday() == 1 else 1)
            if bridge not in holidays:
                bridges[bridge] = 'Before ' + name if stamp.weekday() == 1 else 'After ' + name
    result = pd.DataFrame(index=dates)
    result['weekday'] = dates.weekday
    result['holiday_name'] = [holidays.get(stamp.date(), '') for stamp in dates]
    result['bridge_reason'] = [bridges.get(stamp.date(), '') for stamp in dates]
    result['national_holiday'] = result.holiday_name.ne('')
    result['bridge_day'] = result.bridge_reason.ne('')
    result['holiday_dummy'] = result.national_holiday | result.bridge_day
    result['working_day'] = (result.weekday < 5) & ~result.holiday_dummy
    return result
