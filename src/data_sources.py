"""Download every raw file the project needs into ``data/raw/``.

Run from the repository root:

    python -m src.data_sources

Files already present are not downloaded again. Raw files are never modified
after download; notebooks read them and write derived tables to
``data/processed/``.

Sources
-------
1. Main dataset - Washington State EV Population Data (2024 Kaggle snapshot of
   the WA Department of Licensing release), ODbL v1.0.
   https://www.kaggle.com/datasets/utkarshx27/electric-vehicle-population-data
2. U.S. Census ACS 2017 5-year estimates at county and census-tract level
   (population, median household income, commuting...), CC0.
   https://www.kaggle.com/datasets/muonneutrino/us-census-demographic-data
3. Alternative Fuel Data Center (AFDC, U.S. DOE / NREL) station locations,
   export of July 2022, public domain (U.S. government work).
   https://www.kaggle.com/datasets/saketpradhan/electric-and-alternative-fuel-charging-stations
4. USDA ERS Rural-Urban Continuum Codes (RUCC) 1974-2023, as published by the
   NCI SEER program (PDF). Only Washington rows are extracted.
   https://seer.cancer.gov/seerstat/variables/countyattribs/ruralurban.html
"""

from __future__ import annotations

import re
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

EV_FILE = RAW_DIR / "Electric_Vehicle_Population_Data.csv"
ACS_COUNTY_FILE = RAW_DIR / "acs2017_county_data.csv"
ACS_TRACT_FILE = RAW_DIR / "acs2017_census_tract_data.csv"
STATIONS_FILE = RAW_DIR / "afdc_fuel_stations_2022.csv"
RUCC_PDF_FILE = RAW_DIR / "seer_rural_urban_continuum_codes.pdf"
RUCC_WA_FILE = RAW_DIR / "wa_county_rucc.csv"

RUCC_PDF_URL = (
    "https://seer.cancer.gov/seerstat/variables/countyattribs/"
    "Rural.Urban.Continuum.Codes.1974.1983.1993.2003.2013.2023.pdf"
)


def _kaggle_copy(slug: str, source_name: str, target: Path) -> None:
    """Download a Kaggle dataset with kagglehub and copy one file to data/raw."""
    if target.exists():
        print(f"[skip] {target.name} already exists")
        return
    import kagglehub  # imported lazily: only needed when downloading

    folder = Path(kagglehub.dataset_download(slug))
    shutil.copy(folder / source_name, target)
    print(f"[ok]   {target.name} <- kaggle:{slug}/{source_name}")


def _download(url: str, target: Path) -> None:
    if target.exists():
        print(f"[skip] {target.name} already exists")
        return
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        target.write_bytes(response.read())
    print(f"[ok]   {target.name} <- {url}")


def extract_wa_rucc(pdf_path: Path = RUCC_PDF_FILE,
                    out_path: Path = RUCC_WA_FILE) -> None:
    """Parse the SEER RUCC PDF and keep the 39 Washington counties.

    Each county appears in the PDF text as: FIPS, state, label, then six codes
    (1974, 1983, 1993, 2003, 2013, 2023).
    """
    if out_path.exists():
        print(f"[skip] {out_path.name} already exists")
        return
    import fitz  # PyMuPDF
    import pandas as pd

    with fitz.open(pdf_path) as doc:
        text = "\n".join(page.get_text() for page in doc)
    tokens = [line.strip() for line in text.splitlines() if line.strip()]

    rows = []
    for i, token in enumerate(tokens):
        if re.fullmatch(r"53\d{3}", token) and i + 8 < len(tokens) \
                and tokens[i + 1] == "WA":
            label = tokens[i + 2]
            codes = tokens[i + 3:i + 9]
            if not all(re.fullmatch(r"\d+", c) for c in codes):
                continue
            name = re.sub(r"^WA: | County.*$", "", label)
            rows.append({"county_fips": token, "County": name,
                         "rucc_2013": int(codes[4]), "rucc_2023": int(codes[5])})

    table = pd.DataFrame(rows)
    table = table[table["rucc_2023"] < 99]  # drop the 'Unknown' placeholder row
    if len(table) != 39:
        raise ValueError(f"Expected 39 WA counties, parsed {len(table)}")
    table.to_csv(out_path, index=False)
    print(f"[ok]   {out_path.name}: {len(table)} counties")


def download_all() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    _kaggle_copy("utkarshx27/electric-vehicle-population-data",
                 "Electric_Vehicle_Population_Data.csv", EV_FILE)
    _kaggle_copy("muonneutrino/us-census-demographic-data",
                 "acs2017_county_data.csv", ACS_COUNTY_FILE)
    _kaggle_copy("muonneutrino/us-census-demographic-data",
                 "acs2017_census_tract_data.csv", ACS_TRACT_FILE)
    _kaggle_copy("saketpradhan/electric-and-alternative-fuel-charging-stations",
                 "Electric and Alternative Fuel Charging Stations.csv",
                 STATIONS_FILE)
    _download(RUCC_PDF_URL, RUCC_PDF_FILE)
    extract_wa_rucc()


if __name__ == "__main__":
    download_all()
