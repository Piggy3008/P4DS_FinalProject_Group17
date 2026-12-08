# Group 17 — WA-EV-Insights (CSC17104 Programming for Data Science)

We study the **Washington State Electric Vehicle Population** dataset. The project asks where electric vehicles (EVs) are adopted, which kind (battery-electric, BEV, or plug-in hybrid, PHEV), and why. We combine the vehicle registrations with census, charging-station and rural-urban data. Notebook 01 covers data collection and exploration. The 02 notebooks answer the analysis questions Q1–Q5. Notebook 03 answers the machine-learning question Q6.

## Team and ownership

| Member | Student ID | Questions | Shared work |
|---|---:|---|---|
| Nguyễn Trực Phúc | 24127109 | Q1, Q2 | Data card (Notebook 01 §1), `src/cleaning.py` |
| Nguyễn Thanh Toàn | 24127559 | Q3, Q4 | Auxiliary data and merges, `src/features.py` |
| Phạm Tấn Nhật Thịnh | 24127244 | Q5, Q6 (ML) | Data quality and EDA (Notebook 01 §2–3), `src/data_sources.py`, `src/stats_utils.py`, `src/viz.py` |

Task board: *(TODO: add the Google Sheets / Trello link)*

Each member works on their own branch (`phuc/…`, `toan/…`, `thinh/…`) and merges into `main` through a pull request after a group review.

## Repository structure

```text
README.md
environment.yml
LLM_USAGE.md
data/
  raw/                  # downloaded by src/data_sources.py, not committed
  processed/            # tables written by the notebooks, not committed
docs/
  CSC17104_2026_Final_Project.pdf   # project brief
notebooks/
  01_collection_exploration.ipynb
  02_analysis_q1_q2.ipynb
  02_analysis_q3_q4.ipynb
  02_analysis_q5.ipynb
  03_ml_question.ipynb  # Q6
src/
  data_sources.py       # download every raw file
  cleaning.py           # load + clean the EV table, RowLog for row counts
  features.py           # distance, utility parsing/types, HHI, auxiliary tables
  stats_utils.py        # bootstrap CIs, Wilson CI, effect sizes
  viz.py                # shared plot style and colours
slides.pdf              # TODO: final presentation
```

## Datasets

| Role | File in `data/raw/` | Grain | Source and license |
|---|---|---|---|
| Main | `Electric_Vehicle_Population_Data.csv` | One registered BEV/PHEV (177,866 rows × 17 columns) | [Kaggle – utkarshx27, 2024 snapshot](https://www.kaggle.com/datasets/utkarshx27/electric-vehicle-population-data) of the **WA Department of Licensing** release on [data.wa.gov (`f6w7-q2d2`)](https://data.wa.gov/d/f6w7-q2d2). ODbL v1.0 |
| Auxiliary | `acs2017_county_data.csv`, `acs2017_census_tract_data.csv` | One U.S. county / census tract | U.S. Census Bureau **ACS 2017 5-year** estimates, via [Kaggle – muonneutrino](https://www.kaggle.com/datasets/muonneutrino/us-census-demographic-data). CC0 |
| Auxiliary | `afdc_fuel_stations_2022.csv` | One alternative-fuel station (U.S. + Canada, July 2022) | U.S. DOE **Alternative Fuels Data Center** (NREL), via [Kaggle – saketpradhan](https://www.kaggle.com/datasets/saketpradhan/electric-and-alternative-fuel-charging-stations). U.S. public domain |
| Auxiliary | `seer_rural_urban_continuum_codes.pdf` → `wa_county_rucc.csv` | One county | USDA ERS **Rural-Urban Continuum Codes** 2013/2023, as published by [NCI SEER](https://seer.cancer.gov/seerstat/variables/countyattribs/ruralurban.html). U.S. public domain |

Key data-quality facts (details in Notebook 01):

- `Electric Range == 0` in 91,950 rows (51.7%). These are BEVs whose range DOL has not yet researched (100% of BEVs from model year 2022 on), not a real 0-mile range. They are treated as missing.
- `Base MSRP == 0` in 174,522 rows (98.1%), so MSRP is treated as unrecorded and not used.
- `Electric Utility` lists **several overlapping service territories** separated by `|` or `||`, for example `PUGET SOUND ENERGY INC||CITY OF TACOMA - (WA)`. The federal wholesaler Bonneville Power Administration appears in many strings. Q5 tests three attribution rules.
- 389 vehicles are registered outside Washington. They are excluded from the geographic questions.
- The census tables use **2010** tract boundaries, while the EV table uses **2020** tracts. About 69% of WA vehicles fall in a tract whose ID is unchanged, and every merge reports the unmatched keys.
- Auxiliary sources come from different years (ACS 2017, stations July 2022, EVs 2024). This timing gap is listed as a limitation.

### Existing public work

Public notebooks for this dataset on the [Kaggle Code tab](https://www.kaggle.com/datasets/utkarshx27/electric-vehicle-population-data/code), and analyses such as [*The Status of Electric Vehicles in Washington*](https://merjemmm.github.io/WA-EV-Analysis/), mostly show descriptive top-10 charts (top makes, top counties) and range histograms. Our questions differ in four ways:

- they normalise adoption by population and merge census, charging and rural-urban data (D1, D3);
- they control for confounders such as model year, income and metro status (D4);
- they report bootstrap confidence intervals and effect sizes (D5);
- they test how robust each conclusion is to the `Electric Range == 0` placeholder and to multi-utility strings (D6).

Q6 uses a time-based split with an explicit leakage list instead of a random split. *(TODO: list every Kaggle notebook the group actually read.)*

## Research questions

| ID | Question | Owner | Depth criteria |
|---|---|---|---|
| Q1 | How has the BEV share of EVs changed across model years 2011–2023, and how has the typical electric range changed over the model years DOL has researched (2011–2021)? How much of the range trend comes from **within-maker improvement** rather than from Tesla's growing share? | Phúc | D2, D4, D5, D6 |
| Q2 | At county level, are EV registrations per 1,000 residents more strongly associated with **median household income** or with **public charging ports per 10,000 residents**, and do these associations hold **within metro and nonmetro counties** separately? | Phúc | D1, D3, D4, D5, D6 |
| Q3 | Does the **PHEV share** of registered EVs rise with distance from downtown Seattle, and does the gradient remain after controlling for **model year** and **county income**? | Toàn | D1, D3, D4, D5 |
| Q4 | Within Washington's 49 legislative districts, how have **Tesla's share** and brand concentration (**HHI**) changed across model-year cycles, and are districts converging towards a more competitive EV market? | Toàn | D2, D3, D4, D5 |
| Q5 | Do EVs per 1,000 residents and the BEV share differ between areas served by **investor-owned utilities (IOU), public utility districts (PUD), municipal utilities and cooperatives**, after accounting for **income and metro status**? How sensitive is the answer to the rule used to attribute multi-utility records? | Thịnh | D1, D3, D4, D5, D6 |
| Q6 (ML) | Using only **where** a new EV is registered (location, district, utility type) and the **socio-economic and charging context** of that area, how well can we predict whether it is a **BEV rather than a PHEV**, and which context factors matter most? | Thịnh | Time-based split, ≥ 2 models + baseline, Pipeline, CV, error analysis, permutation importance |

**Q6 design summary.** The users are utilities and state planners who forecast the BEV/PHEV mix of new registrations, which drives demand for fast charging.

- **Train and test split by time:** the model trains on model years ≤ 2021 and is tested once on model years 2022–2024.
- **Columns excluded to avoid leakage:** Make, Model, Electric Range, Base MSRP, CAFV eligibility, VIN, DOL Vehicle ID. They describe the vehicle itself and almost determine its type.
- **Metrics:** ROC-AUC and balanced accuracy, because the classes are imbalanced (78% BEV).

## Key findings

*(To be filled in after the analysis.)*

## How to run

```bash
# 1. Create the environment
conda env create -f environment.yml
conda activate wa-ev-insights

# 2. Download all raw data into data/raw/ (needs internet; Kaggle public datasets)
python -m src.data_sources

# 3. Open JupyterLab and run the notebooks in order
python -m jupyter lab
```

Run order:

1. `notebooks/01_collection_exploration.ipynb`: data card, exploration, and writes `data/processed/ev_clean.csv`
2. `notebooks/02_analysis_q1_q2.ipynb`
3. `notebooks/02_analysis_q3_q4.ipynb`
4. `notebooks/02_analysis_q5.ipynb`
5. `notebooks/03_ml_question.ipynb`

To run everything headless: `jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb`.

## License and attribution

The EV data © Washington State Department of Licensing is used under the ODbL v1.0. Census, AFDC and USDA data are U.S. government works. All LLM assistance is recorded in `LLM_USAGE.md`.
