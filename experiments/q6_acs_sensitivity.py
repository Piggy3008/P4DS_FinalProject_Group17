"""Q6 sensitivity check: does the ACS vintage change the result?

Re-runs the Q6 pipeline of notebooks/03_ml_question.ipynb (same features, folds,
grids, threshold rule and test split) with a chosen ACS 5-year release for the
tract socio-economic features and the county population used in ports_per_10k.

    python -m experiments.q6_acs_sensitivity --acs 2024   # reproduces the notebook
    python -m experiments.q6_acs_sensitivity --acs 2020   # ACS 2016-2020
    python -m experiments.q6_acs_sensitivity --acs 2019   # ACS 2015-2019
    python -m experiments.q6_acs_sensitivity --acs 2015   # ACS 2011-2015

ACS 2024 comes from the Census Reporter files the notebooks use. The older
releases come from an IPUMS NHGIS extract (Census API, Census FTP and Census
Reporter refuse them from Vietnam), saved under data/raw/nhgis/:
    nhgis0001_csv/nhgis0001_ds215_20155_{tract,county}.csv   ACS 2011-2015
    nhgis0001_csv/nhgis0001_ds244_20195_{tract,county}.csv   ACS 2015-2019
    nhgis0001_csv/nhgis0001_ds249_20205_{tract,county}.csv   ACS 2016-2020
    nhgis_tr2010_tr2020_53.csv   NHGIS 2010 -> 2020 tract crosswalk, Washington
ACS 2011-2015 and 2015-2019 are on 2010 tract boundaries and are moved to 2020
tracts with the crosswalk. Poverty uses C17002 (ratio of income to poverty
level, lines 2 + 3 = below 1.00), which has the same universe and threshold as
the B17001 split used for ACS 2024; NHGIS only offers B17001 for tracts in a
separate file.
IPUMS NHGIS, University of Minnesota, www.nhgis.org (doi:10.18128/D050.V21.0).
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(max(1, (os.cpu_count() or 2) - 1)))
warnings.filterwarnings("ignore", message="Could not find the number of physical cores")

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src import features as ft
from src.cleaning import load_ev_clean

SEED = 17
NHGIS = ROOT / "data" / "raw" / "nhgis"
NHGIS_FILES = {"2015": "nhgis0001_ds215_20155", "2019": "nhgis0001_ds244_20195",
               "2020": "nhgis0001_ds249_20205"}
TRACT_2010 = {"2015", "2019"}  # releases on 2010 tract boundaries

# Census cells needed (table_line); counts are interpolated, medians averaged
COUNT_CELLS = ["B01003_001", "C17002_001", "C17002_002", "C17002_003",
               "B08301_001", "B08301_003", "B08301_010", "B08301_021",
               "B15003_001", "B15003_022", "B15003_023", "B15003_024", "B15003_025",
               "B25003_001", "B25003_002"]
# NHGIS crosswalk weight per table: the share of a 2010 tract's universe in a 2020 tract
CELL_WEIGHT = {"B01003": "wt_pop", "C17002": "wt_pop", "B08301": "wt_adult",
               "B15003": "wt_adult", "B25003": "wt_hh"}


def read_nhgis(stem: str, level: str) -> pd.DataFrame:
    """One NHGIS CSV -> id, name and Census cells named like B19013_001."""
    folder = NHGIS / "nhgis0001_csv"
    book = (folder / f"{stem}_{level}_codebook.txt").read_text(encoding="utf-8", errors="replace")
    prefix = dict(re.findall(r"Source code:\s+(\w+)\s+NHGIS code:\s+(\w{4})", book))
    raw = pd.read_csv(folder / f"{stem}_{level}.csv", dtype=str, encoding="latin-1")
    out = pd.DataFrame({"id": raw["GEOID"].str.split("US").str[1], "name": raw["NAME_E"]})
    for table, code in prefix.items():
        for col in raw.columns:
            if col.startswith(code + "E"):
                out[f"{table}_{col[-3:]}"] = pd.to_numeric(raw[col], errors="coerce")
    return out


def tract2010_to_2020(cells: pd.DataFrame) -> pd.DataFrame:
    """Interpolate 2010-tract cells to 2020 tracts with the NHGIS crosswalk."""
    cw = pd.read_csv(NHGIS / "nhgis_tr2010_tr2020_53.csv",
                     dtype={"tr2010ge": str, "tr2020ge": str})
    cw = cw[cw["tr2020ge"].str.startswith("53")]
    m = cw.merge(cells, left_on="tr2010ge", right_on="id", how="left")
    out = pd.DataFrame(index=pd.Index(sorted(cw["tr2020ge"].unique()), name="id"))
    for col in COUNT_CELLS:
        w = m[CELL_WEIGHT[col[:6]]]
        out[col] = (m[col] * w).groupby(m["tr2020ge"]).sum(min_count=1)
    # Medians / per-capita values: mean of the source tracts, weighted by the
    # households (or people) each one sends to the 2020 tract
    for col, size, wt in [("B19013_001", "B25003_001", "wt_hh"),
                          ("B19301_001", "B01003_001", "wt_pop")]:
        w = m[wt] * m[size]
        ok = m[col].notna() & w.gt(0)
        num = (m.loc[ok, col] * w[ok]).groupby(m.loc[ok, "tr2020ge"]).sum()
        out[col] = num / w[ok].groupby(m.loc[ok, "tr2020ge"]).sum()
    print(f"crosswalk: {cells['id'].nunique()} tracts (2010) -> {len(out)} tracts (2020)")
    return out.reset_index()


def cells_to_features(c: pd.DataFrame) -> pd.DataFrame:
    share = ft._share
    return pd.DataFrame({
        "id": c["id"],
        "population": c["B01003_001"],
        "median_hh_income": c["B19013_001"],
        "income_per_capita": c["B19301_001"],
        "poverty_pct": share(c["C17002_002"] + c["C17002_003"], c["C17002_001"]),
        "drive_alone_pct": share(c["B08301_003"], c["B08301_001"]),
        "transit_pct": share(c["B08301_010"], c["B08301_001"]),
        "work_at_home_pct": share(c["B08301_021"], c["B08301_001"]),
        "bachelor_plus_pct": share(c[["B15003_022", "B15003_023", "B15003_024",
                                      "B15003_025"]].sum(axis=1, min_count=1), c["B15003_001"]),
        "owner_occupied_pct": share(c["B25003_002"], c["B25003_001"]),
    })


def load_nhgis(acs: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    stem = NHGIS_FILES[acs]
    tract = read_nhgis(stem, "tract")
    if acs in TRACT_2010:
        tract = tract2010_to_2020(tract)
    tract = cells_to_features(tract).rename(columns={"id": "census_tract"})
    county = read_nhgis(stem, "county")
    county = cells_to_features(county).assign(
        county=county["name"].str.replace(r" County, Washington$", "", regex=True))
    return tract, county


TRACT_COLS = ["median_hh_income", "income_per_capita", "poverty_pct", "bachelor_plus_pct",
              "owner_occupied_pct", "drive_alone_pct", "transit_pct", "work_at_home_pct"]
NUM = ["latitude", "longitude", "dist_seattle_km", *TRACT_COLS, "ports_per_10k", "dcfast_per_10k"]
CAT = ["county", "legislative_district", "utility_type", "metro"]
FEATURES = NUM + CAT
GROUPS = {"Geography": ["latitude", "longitude", "dist_seattle_km"],
          "Administrative": ["county", "legislative_district"],
          "Utility type": ["utility_type"], "Socio-economic": TRACT_COLS,
          "Charging": ["ports_per_10k", "dcfast_per_10k"], "Metro": ["metro"]}


def build_table(acs: str) -> pd.DataFrame:
    if acs == "2024":
        acs_tract, acs_county = ft.load_acs_tract(), ft.load_acs_county()
    else:
        acs_tract, acs_county = load_nhgis(acs)

    ev = load_ev_clean()
    df = ev[ev["in_wa"] & ev["model_year"].between(2011, 2024)].copy()
    df = ft.add_utility_columns(df, rule="primary")
    df["dist_seattle_km"] = ft.haversine_km(df["latitude"], df["longitude"])
    df["legislative_district"] = "LD" + df["legislative_district"].astype(str).str.zfill(2)

    n = len(df)
    df = df.merge(acs_tract[["census_tract", *TRACT_COLS]], left_on="census_tract_2020",
                  right_on="census_tract", how="left", validate="many_to_one", indicator=True)
    unmatched = df["_merge"].eq("left_only")
    print(f"ACS {acs} tracts: {len(acs_tract)} in file; {n:,} vehicles, "
          f"{unmatched.sum():,} unmatched ({100 * unmatched.mean():.2f}%), "
          f"{df.loc[unmatched, 'census_tract_2020'].nunique()} tract ids")
    df = df.drop(columns=["_merge", "census_tract"])

    stations = ft.load_public_ev_stations(open_before="2022-01-01")
    stations["county"] = stations["postal_code"].map(ft.zip_to_county(ev))
    ctx = (acs_county[["county", "population"]]
           .merge(stations.groupby("county")[["ports", "dc_fast_ports"]].sum(),
                  on="county", how="left", validate="one_to_one")
           .merge(ft.load_rucc()[["county", "metro"]], on="county", how="left",
                  validate="one_to_one"))
    assert len(ctx) == 39 and ctx["metro"].notna().all(), "county table does not match"
    ctx[["ports", "dc_fast_ports"]] = ctx[["ports", "dc_fast_ports"]].fillna(0)
    ctx["ports_per_10k"] = 1e4 * ctx["ports"] / ctx["population"]
    ctx["dcfast_per_10k"] = 1e4 * ctx["dc_fast_ports"] / ctx["population"]
    df = df.merge(ctx[["county", "ports_per_10k", "dcfast_per_10k", "metro"]], on="county",
                  how="left", validate="many_to_one")
    assert len(df) == n

    for col in CAT:
        df[col] = df[col].astype(object).where(df[col].notna(), np.nan)
    for col in NUM:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    return df


def make_logreg():
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), NUM),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CAT)])
    return Pipeline([("prep", prep), ("model", LogisticRegression(max_iter=3000))])


def make_hgb():
    prep = ColumnTransformer([
        ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                          ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value",
                                                     unknown_value=-1))]), CAT),
        ("num", "passthrough", NUM)])
    model = HistGradientBoostingClassifier(categorical_features=list(range(len(CAT))),
                                           max_iter=300, early_stopping=True,
                                           random_state=SEED)
    return Pipeline([("prep", prep), ("model", model)])


def best_threshold(y, proba, grid=np.round(np.arange(0.30, 0.96, 0.01), 2)):
    scores = [balanced_accuracy_score(y, (proba >= t).astype(int)) for t in grid]
    return float(grid[int(np.argmax(scores))])


def bootstrap_auc(y, p, n_boot=1000, seed=SEED):
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    stats = [roc_auc_score(y[i], p[i]) for i in
             (rng.integers(0, len(y), len(y)) for _ in range(n_boot))]
    return np.quantile(stats, [0.025, 0.975])


def main(acs: str) -> None:
    df = build_table(acs)
    train = df[df["model_year"] <= 2021].sort_values("model_year", kind="stable").reset_index(drop=True)
    test = df[df["model_year"] >= 2022].reset_index(drop=True)
    X_train, y_train, X_test, y_test = train[FEATURES], train["is_bev"], test[FEATURES], test["is_bev"]
    years = train["model_year"].to_numpy()
    folds = [(np.flatnonzero(years < y), np.flatnonzero(years == y)) for y in range(2018, 2022)]

    grids = {"Logistic regression": (make_logreg(), {"model__C": [0.001, 0.003, 0.01, 0.03, 0.1, 1, 10]}),
             "Gradient boosting": (make_hgb(), {"model__learning_rate": [0.05, 0.1],
                                                "model__max_leaf_nodes": [15, 31],
                                                "model__min_samples_leaf": [50, 200],
                                                "model__l2_regularization": [0.0, 1.0]})}
    rows = []
    for name, (pipe, grid) in grids.items():
        search = GridSearchCV(pipe, grid, scoring="roc_auc", cv=folds, n_jobs=1).fit(X_train, y_train)
        oof = pd.Series(np.nan, index=X_train.index)
        for tr, va in folds:
            fitted = clone(search.best_estimator_).fit(X_train.iloc[tr], y_train.iloc[tr])
            oof.iloc[va] = fitted.predict_proba(X_train.iloc[va])[:, 1]
        mask = oof.notna()
        thr = best_threshold(y_train[mask], oof[mask])
        best = search.best_estimator_
        p = best.predict_proba(X_test)[:, 1]
        low, high = bootstrap_auc(y_test, p)
        base = roc_auc_score(y_test, p)
        drop = {}
        rng = np.random.default_rng(SEED)
        for g, cols in GROUPS.items():
            d = []
            for _ in range(10):
                sh = X_test.copy()
                sh[cols] = X_test[cols].to_numpy()[rng.permutation(len(X_test))]
                d.append(base - roc_auc_score(y_test, best.predict_proba(sh)[:, 1]))
            drop[g] = np.mean(d)
        rows.append({"model": name, "best_params": search.best_params_,
                     "cv_auc": search.best_score_,
                     "cv_std": search.cv_results_["std_test_score"][search.best_index_],
                     "threshold": thr, "test_auc": base, "ci_low": low, "ci_high": high,
                     "test_bal_acc": balanced_accuracy_score(y_test, (p >= thr).astype(int)),
                     **{f"drop_{g}": v for g, v in drop.items()}})

    out = pd.DataFrame(rows).set_index("model")
    pd.set_option("display.width", 200, "display.max_columns", 30, "display.float_format", "{:.3f}".format)
    print(f"\n=== ACS {acs}: train {len(train):,}, test {len(test):,} ===")
    print(out.drop(columns="best_params").T)
    print("\nbest params:", out["best_params"].to_dict())
    path = ROOT / "experiments" / f"q6_acs{acs}_results.csv"
    out.to_csv(path)
    print(f"saved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--acs", default="2024", choices=["2024", "2020", "2019", "2015"])
    main(parser.parse_args().acs)
