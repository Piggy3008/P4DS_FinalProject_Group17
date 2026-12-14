# Experiments

Side checks that support a notebook but are too long to run inside it. Each one re-uses the notebook's pipeline and writes its results here.

## Q6: sensitivity to the ACS release (`q6_acs_sensitivity.py`)

**Question.** Q6 predicts BEV vs PHEV from place and area context with a time split (train on model years ≤ 2021, test on 2022–2024). The notebook uses ACS 2024 5-year data (survey years 2020–2024), which a planner at the start of 2022 could not have had. Does the result change with an ACS release that existed at prediction time?

**What the script does.** It rebuilds the Q6 modelling table with a chosen ACS release for the eight tract variables (`median_hh_income`, `income_per_capita`, `poverty_pct`, `bachelor_plus_pct`, `owner_occupied_pct`, `drive_alone_pct`, `transit_pct`, `work_at_home_pct`) and for the county population behind `ports_per_10k` / `dcfast_per_10k`. Everything else is the notebook's pipeline: the features, the year folds 2018–2021, the grids, the threshold rule (out-of-fold balanced accuracy), the test split and the bootstrap CIs. It also runs the group permutation importance on the test set.

```
python -m experiments.q6_acs_sensitivity --acs 2024   # reproduces notebook 03 exactly
python -m experiments.q6_acs_sensitivity --acs 2020   # ACS 2016-2020
python -m experiments.q6_acs_sensitivity --acs 2019   # ACS 2015-2019
python -m experiments.q6_acs_sensitivity --acs 2015   # ACS 2011-2015
```

Each run takes a few minutes and writes `q6_acs<release>_results.csv`.

### Data for the older releases

Getting the data took several attempts, recorded here so nobody repeats them:

| Source | Result |
|---|---|
| Census Reporter API (`acs2020_5yr`, `acs2021_5yr`, `acs2022_5yr`) | Refused: "release isn't supported". Only recent releases are served |
| `api.census.gov` (script and the user's own browser) | Blocked by Cloudflare ("Sorry, you have been blocked") from our network in Vietnam |
| `www2.census.gov` summary files | HTTP 403 |
| HUD "ACS 5YR Socioeconomic Estimate Data by Tract" (data.gov) | Compiled on 2010 tracts, no advantage |
| **IPUMS NHGIS** (free account) | **Used.** Extract `nhgis0001` |

The NHGIS extract holds tables B01003, B19013, B19301, C17002, B08301, B15003 and B25003 for Washington counties and tracts in three datasets: `2011_2015_ACS5a`, `2015_2019_ACS5a` and `2016_2020_ACS5a`. Save it as `data/raw/nhgis/nhgis0001_csv/` (git-ignored). The script reads the codebooks to map NHGIS column codes back to Census table and line numbers.

Points to know about the processing:

- **Tract boundaries.**
  - ACS releases take their boundaries from the last year of the period. ACS 2016–2020 is therefore on 2020 tracts, which are the tracts in the EV table.
  - ACS 2011–2015 and 2015–2019 are on 2010 tracts (1,458 in Washington). They are moved to the 1,784 tracts of 2020 with the NHGIS crosswalk `nhgis_tr2010_tr2020_53.csv` (from nhgis.org/geographic-crosswalks, saved in `data/raw/nhgis/`):
    - counts are allocated with the crosswalk weights (`wt_pop` for population and poverty, `wt_adult` for workers and education, `wt_hh` for housing tenure);
    - median household income is averaged with `wt_hh` × households;
    - per-capita income is averaged with `wt_pop` × population.
  - This is an approximation for medians, which is acceptable for a sensitivity check.
- **Poverty.** NHGIS offers B17001 for tracts only in a separate dataset (`ACS5b`), so the poverty share uses C17002: (lines 2 + 3) / line 1, i.e. the ratio of income to poverty level below 1.00. It has the same universe and threshold as B17001 line 2 / line 1.
- **Joins.** All four releases match 100% of the 177,418 vehicles and all 39 counties.
- **Values look sensible.** Across 2015 → 2019 → 2020, the mean tract median household income goes 64k → 78k → 82k (nominal dollars) and the share working from home goes 5.6% → 6.3% → 8.9%.

Citation: IPUMS NHGIS, University of Minnesota, www.nhgis.org; Schroeder et al., *IPUMS National Historical Geographic Information System: Version 21.0*, 2026, doi:10.18128/D050.V21.0.

### Results

| ACS 5-year release | Available at the start of 2022? | LogReg CV AUC | LogReg test AUC (95% CI) | GB CV AUC | GB test AUC (95% CI) | Chosen on CV |
|---|---|---|---|---|---|---|
| 2011–2015 | yes | 0.565 | 0.577 (0.572–0.582) | 0.564 | 0.619 (0.614–0.624) | LogReg |
| 2015–2019 | yes | 0.566 | 0.579 (0.574–0.584) | 0.563 | 0.602 (0.597–0.607) | LogReg |
| 2016–2020 | published March 2022 | 0.566 | 0.581 (0.576–0.586) | 0.564 | 0.619 (0.614–0.624) | LogReg |
| 2020–2024 (notebook) | no | 0.566 | 0.577 (0.572–0.582) | 0.563 | 0.626 (0.621–0.631) | LogReg |

Group permutation importance (drop in test AUC when the group is shuffled):

| Release | LogReg socio-economic | LogReg geography | LogReg administrative | LogReg charging | GB socio-economic | GB administrative | GB geography |
|---|---|---|---|---|---|---|---|
| 2011–2015 | 0.029 | 0.014 | 0.018 | −0.002 | 0.068 | 0.059 | 0.006 |
| 2015–2019 | 0.039 | 0.012 | 0.010 | −0.003 | 0.051 | 0.048 | 0.009 |
| 2016–2020 | 0.042 | 0.011 | 0.010 | −0.003 | 0.071 | 0.053 | 0.011 |
| 2020–2024 | 0.038 | 0.008 | 0.011 | −0.004 | 0.030 | 0.045 | 0.029 |

### What it means

- **The Q6 answer does not depend on the ACS release.**
  - Logistic regression, the model chosen on CV in every run, scores the same within noise.
  - Socio-economic context remains its most important group, and public charging and utility type add nothing.
  - Place characteristics are stable over time: the ranking of tracts by education and income barely moves between releases.
- **Gradient boosting is more sensitive.**
  - Its test AUC is highest with ACS 2024 (0.626), which is measured in the same years as the test vehicles. With ACS 2015–2019 it is 0.602, and the two CIs do not overlap. Part of its test advantage may therefore come from contemporaneous context data.
  - With ACS 2016–2020, the release closest to the prediction time, it still reaches 0.619.
  - With ACS 2024 the boosting model leans more on geography (0.029) and less on socio-economic variables (0.030) than with the older releases.
- **Why the notebook keeps ACS 2024.** It is the release shared with Q2 and Q5 (descriptive questions about the 2024 registration snapshot, where contemporaneous context is the right choice), and this check shows the Q6 conclusion is the same with releases a 2022 planner would have had. The check is summarised in notebook 03, Section 8.
