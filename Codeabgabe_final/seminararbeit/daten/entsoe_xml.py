"""Decode cached ENTSO-E interval observations, without imposing a study sample."""
from __future__ import annotations
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from seminararbeit.pfade import ROOT
VARIABLES = {"B16":"solar_mw", "B18":"wind_offshore_mw", "B19":"wind_onshore_mw"}
def requested_interval(path: Path):
    tokens = path.stem.split("_")[-2:]
    stamps = []
    for token in tokens:
        fmt = "%Y%m%dT%H%M" if "T" in token else "%Y%m%d%H%M"
        stamps.append(pd.to_datetime(token, format=fmt, utc=True))
    return tuple(stamps)


# Map ENTSO-E intervals to a common UTC quarter-hour grid (Sections 3.1–3.2).
def decode_file(path: Path, kind: str, expected_eic: str):
    """Return quarter-hour observations, preserving missing A01 positions."""
    root = ET.parse(path).getroot()
    for node in root.iter():
        node.tag = node.tag.rsplit("}", 1)[-1]
    if kind != "price":
        expected_type = "A65" if kind == "load_forecast" else "A69"
        if (root.findtext("type"), root.findtext("process.processType")) != (expected_type, "A01"):
            raise ValueError(f"Unexpected forecast product: {path.name}")
    lo, hi = requested_interval(path)
    observations, rows = {}, []
    for series in root.findall("TimeSeries"):
        sequence = series.findtext("classificationSequence_AttributeInstanceComponent.position")
        if kind == "price":
            if sequence not in (None, "1"):
                continue
            if sequence is None and (series.findtext("auction.type"), series.findtext("contract_MarketAgreement.type")) != ("A01", "A01"):
                raise ValueError(f"Ambiguous historical price auction: {path.name}")
            if (series.findtext("currency_Unit.name"), series.findtext("price_Measure_Unit.name")) != ("EUR", "MWH"):
                raise ValueError(f"Unexpected price unit: {path.name}")
            variable = "price_eur_mwh"
        else:
            variable = "load_mw" if kind == "load_forecast" else VARIABLES.get(series.findtext("MktPSRType/psrType"))
            if variable is None:
                continue
            if series.findtext("quantity_Measure_Unit.name") not in ("MAW", "MW"):
                raise ValueError(f"Unexpected power unit: {path.name}")
        domains = sorted({node.text for node in series if node.tag.endswith("Domain.mRID")})
        if not domains or any(domain != expected_eic for domain in domains):
            raise ValueError(f"Unexpected domain {domains}: {path.name}")
        curve = series.findtext("curveType", "A01")
        if curve not in ("A01", "A03"):
            raise ValueError(f"Unsupported curve {curve}")
        for period in series.findall("Period"):
            start = pd.Timestamp(period.findtext("timeInterval/start"))
            end = pd.Timestamp(period.findtext("timeInterval/end"))
            resolution = period.findtext("resolution")
            step = pd.Timedelta(resolution)
            if step not in [pd.Timedelta(minutes=m) for m in (15, 30, 60)]:
                raise ValueError(f"Unsupported interval {resolution}")
            if (end-start) % step:
                raise ValueError("Period length not divisible by native interval")
            native = np.full(int((end-start)/step), np.nan)
            seen = set()
            for point in period.findall("Point"):
                position = int(point.findtext("position"))-1
                if not 0 <= position < len(native) or position in seen:
                    raise ValueError(f"Invalid/duplicate position: {path.name}")
                seen.add(position)
                value = point.findtext("price.amount" if kind == "price" else "quantity")
                if value is not None:
                    native[position] = float(value)
            if curve == "A03":
                native = pd.Series(native).ffill().to_numpy()
            quarter_index = pd.date_range(start, end, freq="15min", inclusive="left")
            decoded = pd.Series(np.repeat(native, int(step/pd.Timedelta(minutes=15))),
                                index=quarter_index, name=variable)
            decoded = decoded.loc[(decoded.index >= lo) & (decoded.index < hi)]
            observations.setdefault(variable, []).append(decoded)
            rows.append(dict(file=path.relative_to(ROOT).as_posix(), kind=kind,
                             variable=variable, domain=expected_eic, resolution=resolution,
                             curve_type=curve, auction_sequence=sequence or "absent_A01_verified",
                             created_utc=root.findtext("createdDateTime"),
                             revision=root.findtext("revisionNumber"),
                             quarters=len(decoded), observed=int(decoded.notna().sum())))
    return observations, rows


# Merge overlapping XML observations and log conflicting values (Section 3.1).
def combine_observations(parts):
    combined, conflicts = {}, []
    for variable, series_list in parts.items():
        series = pd.concat(series_list).sort_index()
        grouped = series.groupby(level=0)
        conflicting = grouped.nunique(dropna=True).gt(1)
        combined[variable] = grouped.first().mask(conflicting)
        conflicts.append(dict(variable=variable, conflicting_quarters=int(conflicting.sum())))
    return pd.DataFrame(combined).sort_index(), conflicts
