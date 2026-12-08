"""Derived variables and auxiliary tables shared by the question notebooks.

Contents
--------
* Geography: great-circle distance to Seattle (Q3, Q6).
* Electric utilities: parsing the multi-utility strings and classifying each
  retail utility by ownership type (Q5, Q6).
* Market structure: Tesla / legacy / new-entrant groups and the
  Herfindahl-Hirschman Index (Q4).
* Auxiliary data: ACS 2017 county and tract tables, public charging stations
  (AFDC 2022) and USDA rural-urban codes (Q2, Q5, Q6).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

# ---------------------------------------------------------------------------
# Geography
# ---------------------------------------------------------------------------
SEATTLE_LATLON = (47.6062, -122.3321)  # downtown Seattle
EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat, lon, lat0: float = SEATTLE_LATLON[0],
                 lon0: float = SEATTLE_LATLON[1]):
    """Great-circle distance in km from (lat, lon) to (lat0, lon0).

    Works on scalars, NumPy arrays and pandas Series (vectorised).
    """
    lat, lon = np.radians(lat), np.radians(lon)
    lat0, lon0 = np.radians(lat0), np.radians(lon0)
    a = (np.sin((lat - lat0) / 2) ** 2
         + np.cos(lat) * np.cos(lat0) * np.sin((lon - lon0) / 2) ** 2)
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


# ---------------------------------------------------------------------------
# Electric utilities
# ---------------------------------------------------------------------------
# Bonneville Power Administration is a federal *wholesale* power marketer. It
# appears next to the retail utility in many strings, but it does not sell
# electricity to households, so it is removed before choosing a retail utility.
WHOLESALE_ONLY = {"BONNEVILLE POWER ADMINISTRATION"}
NO_UTILITY = {"NON WASHINGTON STATE ELECTRIC UTILITY",
              "NO KNOWN ELECTRIC UTILITY SERVICE"}
# City of Tacoma (Tacoma Power) is listed together with many unrelated
# territories (e.g. "PUGET SOUND ENERGY INC||CITY OF TACOMA - (WA)" for
# Bellevue addresses). Rule "primary" therefore drops it when another retail
# utility is present; the robustness rules in Q5 test this choice.
OVERLISTED = {"CITY OF TACOMA - (WA)"}

INVESTOR_OWNED = {"PUGET SOUND ENERGY INC", "AVISTA CORP", "PACIFICORP",
                  "PORTLAND GENERAL ELECTRIC CO"}
# Member-owned utilities whose names do not contain COOP / MUTUAL / ASSN.
COOPERATIVE_EXTRA = {"PENINSULA LIGHT COMPANY", "INLAND POWER & LIGHT COMPANY",
                     "LAKEVIEW LIGHT & POWER", "MODERN ELECTRIC WATER COMPANY",
                     "PARKLAND LIGHT & WATER COMPANY"}

UTILITY_TYPE_ORDER = ["IOU", "PUD", "Municipal", "Cooperative", "Other public"]


def split_utilities(value) -> list[str]:
    """'A||B|C' -> ['A', 'B', 'C'] (empty and missing values -> [])."""
    if value is None or (isinstance(value, float) and np.isnan(value)) \
            or value is pd.NA:
        return []
    return [part.strip() for part in re.split(r"\|+", str(value)) if part.strip()]


def retail_utilities(value) -> list[str]:
    """Utilities in the string, without the wholesale-only marketer."""
    return [u for u in split_utilities(value)
            if u not in WHOLESALE_ONLY and u not in NO_UTILITY]


def pick_utility(value, rule: str = "primary"):
    """Choose one retail utility from a (possibly multi-utility) string.

    rule
    ----
    * ``"primary"`` (default): drop wholesale and over-listed utilities when
      another one is present, then take the first remaining name.
    * ``"last"``: last retail name in the string.
    * ``"single_only"``: return a name only when exactly one retail utility is
      listed; ambiguous rows get NaN (strictest rule).
    """
    names = retail_utilities(value)
    if not names:
        return np.nan
    if rule == "single_only":
        return names[0] if len(names) == 1 else np.nan
    if rule == "last":
        return names[-1]
    if rule == "primary":
        preferred = [u for u in names if u not in OVERLISTED]
        return (preferred or names)[0]
    raise ValueError(f"unknown rule: {rule}")


def utility_type(name) -> str | float:
    """Ownership type of one retail utility name."""
    if not isinstance(name, str):
        return np.nan
    if name in INVESTOR_OWNED:
        return "IOU"
    if name.startswith("PUD"):
        return "PUD"
    if name.startswith(("CITY OF", "TOWN OF")):
        return "Municipal"
    if (name in COOPERATIVE_EXTRA
            or re.search(r"\bCOOP\b|MUTUAL|ELEC(TRIC)? ASSN", name)):
        return "Cooperative"
    if "IRRIGATION DISTRICT" in name:
        return "Other public"
    return np.nan


def add_utility_columns(frame: pd.DataFrame, rule: str = "primary",
                        source: str = "electric_utility") -> pd.DataFrame:
    """Add ``utility`` / ``utility_type`` / ``n_retail_utilities`` columns."""
    out = frame.copy()
    unique = pd.Series(out[source].dropna().unique())
    chosen = dict(zip(unique, unique.map(lambda v: pick_utility(v, rule))))
    counts = dict(zip(unique, unique.map(lambda v: len(retail_utilities(v)))))
    out["utility"] = out[source].map(chosen)
    out["utility_type"] = pd.Categorical(out["utility"].map(utility_type),
                                         categories=UTILITY_TYPE_ORDER)
    out["n_retail_utilities"] = out[source].map(counts).fillna(0).astype(int)
    return out


# ---------------------------------------------------------------------------
# Market structure (Q4)
# ---------------------------------------------------------------------------
# EV-native makers founded after 2000; every other make is "legacy".
NEW_ENTRANTS = {"RIVIAN", "LUCID", "POLESTAR", "FISKER", "VINFAST"}


def maker_group(make) -> str | float:
    """'Tesla', 'New entrant' or 'Legacy' from the make name."""
    if not isinstance(make, str):
        return np.nan
    if make == "TESLA":
        return "Tesla"
    return "New entrant" if make in NEW_ENTRANTS else "Legacy"


def hhi(counts) -> float:
    """Herfindahl-Hirschman Index on the 0-10,000 scale.

    HHI = sum of squared market shares in percent. Under the U.S. DOJ/FTC
    2023 guidelines, HHI > 1,800 means a highly concentrated market.
    """
    counts = np.asarray(counts, dtype=float)
    total = counts.sum()
    if total == 0:
        return np.nan
    shares = 100 * counts / total
    return float(np.sum(shares ** 2))


def model_year_cycle(year) -> str | float:
    """Group model years into product cycles used in Q1 / Q4."""
    bins = [(2010, 2014, "2011-2014"), (2015, 2017, "2015-2017"),
            (2018, 2020, "2018-2020"), (2021, 2022, "2021-2022"),
            (2023, 2024, "2023-2024")]
    for low, high, label in bins:
        if low <= year <= high:
            return label
    return np.nan


# ---------------------------------------------------------------------------
# Auxiliary tables (Q2, Q5, Q6)
# ---------------------------------------------------------------------------
ACS_COLUMNS = {"TotalPop": "population", "Income": "median_hh_income",
               "IncomePerCap": "income_per_capita", "Poverty": "poverty_pct",
               "Transit": "transit_pct", "WorkAtHome": "work_at_home_pct",
               "Drive": "drive_pct"}


def load_acs_county(path: Path | str = RAW_DIR / "acs2017_county_data.csv") -> pd.DataFrame:
    """ACS 2017 5-year county table for Washington (39 rows)."""
    acs = pd.read_csv(path)
    wa = acs[acs["State"] == "Washington"].copy()
    wa["county"] = wa["County"].str.replace(" County", "", regex=False)
    wa["county_fips"] = wa["CountyId"].astype(str).str.zfill(5)
    return wa[["county_fips", "county", *ACS_COLUMNS]].rename(columns=ACS_COLUMNS)


def load_acs_tract(path: Path | str = RAW_DIR / "acs2017_census_tract_data.csv") -> pd.DataFrame:
    """ACS 2017 5-year tract table for Washington (2010 tract boundaries)."""
    acs = pd.read_csv(path)
    wa = acs[acs["State"] == "Washington"].copy()
    wa["census_tract"] = wa["TractId"].astype(str).str.zfill(11)
    wa["county"] = wa["County"].str.replace(" County", "", regex=False)
    return wa[["census_tract", "county", *ACS_COLUMNS]].rename(columns=ACS_COLUMNS)


def load_rucc(path: Path | str = RAW_DIR / "wa_county_rucc.csv") -> pd.DataFrame:
    """USDA rural-urban continuum codes; codes 1-3 are metropolitan."""
    rucc = pd.read_csv(path, dtype={"county_fips": str})
    rucc["metro"] = np.where(rucc["rucc_2013"] <= 3, "Metro", "Nonmetro")
    return rucc.rename(columns={"County": "county"})


def load_public_ev_stations(path: Path | str = RAW_DIR / "afdc_fuel_stations_2022.csv",
                            open_before: str | None = None) -> pd.DataFrame:
    """Public, open electric charging stations in Washington (AFDC export).

    ``ports`` = Level 1 + Level 2 + DC fast connectors at the station.
    ``open_before`` (e.g. "2022-01-01") keeps stations opened before that date.
    """
    st = pd.read_csv(path, low_memory=False)
    keep = (st["State"].eq("WA") & st["Fuel Type Code"].eq("ELEC")
            & st["Access Code"].eq("public") & st["Status Code"].eq("E"))
    st = st.loc[keep].copy()
    st["open_date"] = pd.to_datetime(st["Open Date"], errors="coerce")
    if open_before is not None:
        st = st[st["open_date"] < pd.Timestamp(open_before)]
    port_cols = ["EV Level1 EVSE Num", "EV Level2 EVSE Num", "EV DC Fast Count"]
    st["ports"] = st[port_cols].fillna(0).sum(axis=1)
    st["dc_fast_ports"] = st["EV DC Fast Count"].fillna(0)
    st["postal_code"] = st["ZIP"].astype(str).str[:5]
    return st[["ID", "Station Name", "City", "postal_code", "Latitude",
               "Longitude", "open_date", "ports", "dc_fast_ports"]]


def zip_to_county(ev: pd.DataFrame) -> pd.Series:
    """Most frequent county for each WA ZIP code, learned from the EV table."""
    wa = ev[ev["in_wa"]].dropna(subset=["postal_code", "county"])
    return (wa.groupby("postal_code")["county"]
              .agg(lambda s: s.value_counts().index[0]))


__all__ = [
    "SEATTLE_LATLON", "haversine_km", "split_utilities", "retail_utilities",
    "pick_utility", "utility_type", "add_utility_columns", "UTILITY_TYPE_ORDER",
    "maker_group", "hhi", "model_year_cycle", "load_acs_county",
    "load_acs_tract", "load_rucc", "load_public_ev_stations", "zip_to_county",
]
