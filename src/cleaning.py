"""Load and clean the Washington EV Population dataset.

Design rules
------------
* The raw CSV is never modified. ``load_ev_raw`` reads it with explicit dtypes,
  and ``clean_ev`` returns a new DataFrame.
* ``clean_ev`` does not delete rows. It fixes types, renames columns and turns
  placeholder values into proper missing values, then adds flag columns.
  Question notebooks filter rows themselves and log every filter with
  ``RowLog`` so that row counts are always reported.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_EV_PATH = ROOT / "data" / "raw" / "Electric_Vehicle_Population_Data.csv"
PROCESSED_DIR = ROOT / "data" / "processed"

# Raw column name -> snake_case name used in every notebook.
COLUMN_MAP = {
    "VIN (1-10)": "vin_prefix",
    "County": "county",
    "City": "city",
    "State": "state",
    "Postal Code": "postal_code",
    "Model Year": "model_year",
    "Make": "make",
    "Model": "model",
    "Electric Vehicle Type": "ev_type_full",
    "Clean Alternative Fuel Vehicle (CAFV) Eligibility": "cafv_eligibility",
    "Electric Range": "electric_range",
    "Base MSRP": "base_msrp",
    "Legislative District": "legislative_district",
    "DOL Vehicle ID": "dol_vehicle_id",
    "Vehicle Location": "vehicle_location",
    "Electric Utility": "electric_utility",
    "2020 Census Tract": "census_tract_2020",
}

# Identifiers are read as text so that leading zeros and long numbers survive.
RAW_DTYPES = {
    "Postal Code": "string",
    "Legislative District": "Int64",
    "2020 Census Tract": "string",
    "DOL Vehicle ID": "int64",
}

EV_TYPE_SHORT = {
    "Battery Electric Vehicle (BEV)": "BEV",
    "Plug-in Hybrid Electric Vehicle (PHEV)": "PHEV",
}


@dataclass
class RowLog:
    """Record the row count after every step that changes the data.

    Example
    -------
    >>> log = RowLog()
    >>> log.add("raw file", df)
    >>> df = df[df["in_wa"]]
    >>> log.add("keep WA registrations", df)
    >>> log.table()
    """

    steps: list = field(default_factory=list)

    def add(self, step: str, frame: pd.DataFrame, note: str = "") -> pd.DataFrame:
        rows = len(frame)
        previous = self.steps[-1]["rows"] if self.steps else rows
        self.steps.append({"step": step, "rows": rows,
                           "change": rows - previous, "note": note})
        return frame

    def table(self) -> pd.DataFrame:
        return pd.DataFrame(self.steps)


def load_ev_raw(path: Path | str = RAW_EV_PATH) -> pd.DataFrame:
    """Read the raw EV CSV with identifier columns kept as text."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m src.data_sources` from the "
            "repository root to download the raw data.")
    frame = pd.read_csv(path, dtype=RAW_DTYPES)
    # Census tract and ZIP are written like "53033007800.0" in some exports.
    for col in ("Postal Code", "2020 Census Tract"):
        frame[col] = frame[col].str.replace(r"\.0$", "", regex=True)
    return frame


def parse_point(series: pd.Series) -> pd.DataFrame:
    """Split WKT strings 'POINT (lon lat)' into numeric longitude/latitude."""
    coords = series.str.extract(r"POINT \((?P<longitude>-?[\d.]+) (?P<latitude>-?[\d.]+)\)")
    return coords.astype(float)


def clean_ev(raw: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of the raw EV table (same number of rows).

    Steps
    -----
    1. Rename columns to snake_case.
    2. Strip spaces in text columns; keep original case (labels are already
       upper-case for make/model and title-case for places).
    3. Short vehicle type: ``ev_type`` in {"BEV", "PHEV"} and ``is_bev`` (0/1).
    4. Placeholders to missing values:
       * ``electric_range == 0`` means "range not yet researched by DOL", not a
         0-mile range -> ``electric_range_clean`` is NaN for those rows and
         ``range_unknown`` flags them.
       * ``base_msrp == 0`` means "not recorded" -> ``base_msrp_clean`` NaN.
    5. Parse ``vehicle_location`` into ``longitude`` and ``latitude``.
    6. ``in_wa`` flags vehicles registered to a Washington address.
    """
    df = raw.rename(columns=COLUMN_MAP).copy()

    text_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in text_cols:
        df[col] = df[col].astype("string").str.strip()

    df["ev_type"] = df["ev_type_full"].map(EV_TYPE_SHORT).astype("category")
    df["is_bev"] = (df["ev_type"] == "BEV").astype(int)

    df["range_unknown"] = df["electric_range"].eq(0)
    df["electric_range_clean"] = df["electric_range"].where(~df["range_unknown"])
    df["msrp_unknown"] = df["base_msrp"].eq(0)
    df["base_msrp_clean"] = df["base_msrp"].where(~df["msrp_unknown"])

    df[["longitude", "latitude"]] = parse_point(df["vehicle_location"])
    df["in_wa"] = df["state"].eq("WA")
    df["county_fips"] = df["census_tract_2020"].str[:5]
    return df


def load_ev_clean(path: Path | str = RAW_EV_PATH) -> pd.DataFrame:
    """Shortcut used by the question notebooks: raw file -> cleaned frame."""
    return clean_ev(load_ev_raw(path))


def missing_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Missing count and percentage per column, sorted from most missing."""
    counts = frame.isna().sum()
    return (pd.DataFrame({"missing": counts,
                          "missing_pct": 100 * counts / len(frame),
                          "dtype": frame.dtypes.astype(str)})
            .sort_values("missing", ascending=False))


def iqr_bounds(values: pd.Series, k: float = 1.5) -> tuple[float, float]:
    """Tukey fences (Q1 - k*IQR, Q3 + k*IQR) for outlier screening."""
    q1, q3 = values.quantile([0.25, 0.75])
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr


def zscore_outliers(values: pd.Series, threshold: float = 3.0) -> pd.Series:
    """Boolean mask of values with |z| > threshold (NaN stays False)."""
    z = (values - values.mean()) / values.std(ddof=0)
    return z.abs().gt(threshold) & values.notna()


def save_processed(frame: pd.DataFrame, name: str) -> Path:
    """Write a derived table to data/processed/<name>.csv and return its path."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = PROCESSED_DIR / f"{name}.csv"
    frame.to_csv(out, index=False)
    return out


__all__ = [
    "RAW_EV_PATH", "PROCESSED_DIR", "COLUMN_MAP", "RowLog", "load_ev_raw",
    "clean_ev", "load_ev_clean", "parse_point", "missing_summary",
    "iqr_bounds", "zscore_outliers", "save_processed",
]
