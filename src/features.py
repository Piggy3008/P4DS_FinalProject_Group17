"""Derived variables and auxiliary tables shared by the question notebooks.

Contents
--------
* Geography: great-circle distance to Seattle (Q3, Q6).
* Electric utilities: parsing the multi-utility strings and classifying each
  retail utility by ownership type (Q5, Q6).
* Market structure: Tesla / legacy / new-entrant groups and the
  Herfindahl-Hirschman Index (Q4).
* Auxiliary data: ACS 2024 5-year county and tract tables, public charging stations
  (AFDC 2022) and USDA rural-urban codes (Q2, Q5, Q6).
"""

from __future__ import annotations

import json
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
def _share(numerator, denominator):
    """100 * numerator / denominator, NaN when the denominator is 0."""
    denominator = denominator.replace(0, np.nan)
    return 100 * numerator / denominator


def _read_acs(path: Path | str) -> pd.DataFrame:
    """Turn a Census Reporter JSON file into one row per geography.

    Raw ACS cells are named by table + line, e.g. ``B19013001``. Derived
    columns (percentages) are computed here so every notebook uses the same
    definitions:

    * population          B01003 line 1
    * median_hh_income    B19013 line 1 (2024 dollars) and its margin of error
    * income_per_capita   B19301 line 1
    * poverty_pct         B17001 below poverty (line 2) / total (line 1)
    * drive_alone_pct     B08301 drove alone (3) / workers (1)
    * transit_pct         B08301 public transportation (10) / workers (1)
    * work_at_home_pct    B08301 worked from home (21) / workers (1)
    * bachelor_plus_pct   B15003 bachelor's, master's, professional, doctorate
                          (22-25) / population 25+ (1)
    * owner_occupied_pct  B25003 owner-occupied (2) / occupied housing units (1)
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = []
    for geo_id, tables in payload["data"].items():
        row = {"geo_id": geo_id, "name": payload["geography"][geo_id]["name"]}
        for table in tables.values():
            row.update(table["estimate"])
        row["median_hh_income_moe"] = tables["B19013"]["error"]["B19013001"]
        rows.append(row)
    raw = pd.DataFrame(rows)

    out = pd.DataFrame({
        "geo_id": raw["geo_id"],
        "name": raw["name"],
        "fips": raw["geo_id"].str.split("US").str[1],
        "population": raw["B01003001"],
        "median_hh_income": raw["B19013001"],
        "median_hh_income_moe": raw["median_hh_income_moe"],
        "income_per_capita": raw["B19301001"],
        "poverty_pct": _share(raw["B17001002"], raw["B17001001"]),
        "drive_alone_pct": _share(raw["B08301003"], raw["B08301001"]),
        "transit_pct": _share(raw["B08301010"], raw["B08301001"]),
        "work_at_home_pct": _share(raw["B08301021"], raw["B08301001"]),
        "bachelor_plus_pct": _share(raw[["B15003022", "B15003023", "B15003024",
                                         "B15003025"]].sum(axis=1), raw["B15003001"]),
        "owner_occupied_pct": _share(raw["B25003002"], raw["B25003001"]),
    })
    out.attrs["release"] = payload["release"]["name"]
    return out


ACS_VALUE_COLUMNS = ["population", "median_hh_income", "median_hh_income_moe",
                     "income_per_capita", "poverty_pct", "drive_alone_pct",
                     "transit_pct", "work_at_home_pct", "bachelor_plus_pct",
                     "owner_occupied_pct"]


def load_acs_county(path: Path | str = RAW_DIR / "acs2024_5yr_wa_county.json") -> pd.DataFrame:
    """ACS 2024 5-year (2020-2024) table for the 39 Washington counties."""
    acs = _read_acs(path)
    acs["county"] = acs["name"].str.replace(r" County, WA$", "", regex=True)
    acs = acs.rename(columns={"fips": "county_fips"})
    return acs[["county_fips", "county", *ACS_VALUE_COLUMNS]]


def load_acs_tract(path: Path | str = RAW_DIR / "acs2024_5yr_wa_tract.json") -> pd.DataFrame:
    """ACS 2024 5-year table for Washington census tracts (2020 boundaries)."""
    acs = _read_acs(path)
    acs = acs.rename(columns={"fips": "census_tract"})
    acs["county_fips"] = acs["census_tract"].str[:5]
    return acs[["census_tract", "county_fips", *ACS_VALUE_COLUMNS]]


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
