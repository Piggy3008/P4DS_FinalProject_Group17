# Group 17 — WA-EV-Insights (CSC17104 Programming for Data Science)

We study the **Washington State Electric Vehicle Population** dataset. The project asks where electric vehicles (EVs) are adopted, which kind (battery-electric, BEV, or plug-in hybrid, PHEV), and why. We combine the vehicle registrations with census, charging-station and rural-urban data. Notebook 01 covers data collection and exploration. The 02 notebooks answer the analysis questions Q1–Q5. Notebook 03 answers the machine-learning question Q6.

## Team and ownership

| Member | Student ID | Questions | Shared work |
|---|---:|---|---|
| Nguyễn Trực Phúc | 24127109 | Q1, Q2 | Data card (Notebook 01 §1), `src/cleaning.py` |
| Nguyễn Thanh Toàn | 24127559 | Q3, Q4 | Auxiliary data and merges, `src/features.py` |
| Phạm Tấn Nhật Thịnh | 24127244 | Q5, Q6 (ML) | Data quality and EDA (Notebook 01 §2–3), `src/data_sources.py`, `src/stats_utils.py`, `src/viz.py` |

**Task breakdown.** Each member owns the questions, notebook sections and `src/` modules listed above, and writes the analysis, figures and conclusions for their own questions. Shared phases were split as follows:

| Phase | Work | Owner |
|---|---|---|
| Data collection | Choice of dataset, data card (source, license, collection method, motivation) | Phúc |
| Auxiliary data | Census, charging-station and rural-urban sources, merge keys and merge checks | Toàn, Thịnh |
| Exploration | Data-quality checks, EDA, summary and preprocessing plan (Notebook 01 §2–3) | Thịnh |
| Analysis | Q1–Q2 / Q3–Q4 / Q5–Q6 | Phúc / Toàn / Thịnh |
| Review | Each pull request into `main` is reviewed by another member | All |
| Presentation | Slides for one's own questions; summary slide together | All |

Progress is tracked through the GitHub pull requests of this repository.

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
figures/                # PNG figures saved by the notebooks
slides.pdf              # final presentation
```

## Datasets

| Role | File in `data/raw/` | Grain | Source and license |
|---|---|---|---|
| Main | `Electric_Vehicle_Population_Data.csv` | One registered BEV/PHEV (177,866 rows × 17 columns) | [Kaggle – utkarshx27, 2024 snapshot](https://www.kaggle.com/datasets/utkarshx27/electric-vehicle-population-data) of the **WA Department of Licensing** release on [data.wa.gov (`f6w7-q2d2`)](https://data.wa.gov/d/f6w7-q2d2). ODbL v1.0 |
| Auxiliary | `acs2024_5yr_wa_county.json`, `acs2024_5yr_wa_tract.json` | One WA county (39) / 2020 census tract (1,784) | U.S. Census Bureau **American Community Survey 2024 5-year** estimates (2020–2024), retrieved from the [Census Reporter API](https://censusreporter.org/). Tables B01003, B19013, B19301, B17001, B08301, B15003, B25003. U.S. public domain |
| Auxiliary | `afdc_fuel_stations_2022.csv` | One alternative-fuel station (U.S. + Canada, July 2022) | U.S. DOE **Alternative Fuels Data Center** (NREL), via [Kaggle – saketpradhan](https://www.kaggle.com/datasets/saketpradhan/electric-and-alternative-fuel-charging-stations). U.S. public domain |
| Auxiliary | `seer_rural_urban_continuum_codes.pdf` → `wa_county_rucc.csv` | One county | USDA ERS **Rural-Urban Continuum Codes** 2023 (2013 also kept), as published by [NCI SEER](https://seer.cancer.gov/seerstat/variables/countyattribs/ruralurban.html). U.S. public domain |

Key data-quality facts (details in Notebook 01):

- `Electric Range == 0` in 91,950 rows (51.7%). These are BEVs whose range DOL has not yet researched (100% of BEVs from model year 2022 on), not a real 0-mile range. They are treated as missing.
- `Base MSRP == 0` in 174,522 rows (98.1%), so MSRP is treated as unrecorded and not used.
- `Electric Utility` lists **several overlapping service territories** separated by `|` or `||`, for example `PUGET SOUND ENERGY INC||CITY OF TACOMA - (WA)`. The federal wholesaler Bonneville Power Administration appears in many strings. The field is also wrong in places: 95% of Snohomish County EVs are tagged Puget Sound Energy, although Snohomish PUD supplies the whole county. Q5 compares five attribution rules, including one that corrects these checked errors.
- 389 vehicles are registered outside Washington. They are excluded from the geographic questions.
- Two census tracts next to Seattle–Tacoma airport hold 3,280 EVs (up to 491 per 1,000 residents, 29% BEV). These are rental-fleet registrations, not resident adoption, and Q5 sets them aside.
- The ACS 2024 tables use the same **2020** tract boundaries as the EV table, so **100% of WA vehicles** match a census tract and all 39 counties match.
- The charging-station export stops in **July 2022**, while the EV snapshot is from 2024. Station density is therefore a slightly older measure of each area's infrastructure. This is listed as a limitation.

### Why auxiliary datasets?

The main file answers **where** EVs are registered and **which kind** they are. It cannot answer **why**, because it has no information about the places themselves. It only counts EVs: it has no population, no income, no charging stations and no urban/rural label. Each auxiliary source fills one specific gap that a question needs:

| Auxiliary source | Gap in the main file | Questions | Why this source |
|---|---|---|---|
| **ACS 2024 5-year** (U.S. Census Bureau) | No denominator for an *adoption rate*. King County holds 52% of WA's EVs, but it is also the most populous county. No income, education, housing or commuting data | Q2, Q3, Q5, Q6 | Official survey; covers the same years as the EV snapshot (2020–2024); uses the same 2020 tract IDs, so the join is exact |
| **AFDC public stations** (U.S. DOE / NREL) | No charging infrastructure at all | Q2, Q6 | The national reference list of public chargers, with location, opening date and port counts |
| **USDA Rural-Urban Continuum Codes** | No urban/rural classification, needed as a confounder (D4) | Q2, Q5 | Official federal classification, so the group does not invent its own population threshold |
| **Utility-type table** (built by the team in `src/features.py`) | Only utility names, no ownership type | Q5, Q6 | Rules are written in code (`PUD…` → PUD, `CITY OF…` → Municipal, named IOUs, cooperatives) and can be checked |

Every merge reports row counts before and after and the unmatched keys (Notebook 01, §2.6).

### Existing public work

Public notebooks for this dataset on the [Kaggle Code tab](https://www.kaggle.com/datasets/utkarshx27/electric-vehicle-population-data/code), and analyses such as [*The Status of Electric Vehicles in Washington*](https://merjemmm.github.io/WA-EV-Analysis/), mostly show descriptive top-10 charts (top makes, top counties) and range histograms. Our questions differ in four ways:

- they normalise adoption by population and merge census, charging and rural-urban data (D1, D3);
- they control for confounders such as model year, income and metro status (D4);
- they report bootstrap confidence intervals and effect sizes (D5);
- they test how robust each conclusion is to the `Electric Range == 0` placeholder and to multi-utility strings (D6).

Q6 uses a time-based split with an explicit leakage list instead of a random split. The public work we read is listed under [References](#references) (section B).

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
- **Cross-validation:** expanding-window folds on whole model years (validate on 2018, 2019, 2020, 2021), training set only.
- **Models:** majority-class baseline, logistic regression and histogram gradient boosting, each in one scikit-learn `Pipeline`.
- **Metrics:** ROC-AUC and balanced accuracy, because the classes are imbalanced (73% BEV in train, 83% in test).

## Key findings

- **Q1.** 
  - BEV share shifted from a volatile 47–90% in early model years (2011–2017) to a steady 80–88% from 2019–2023 (rising from 69.5% in 2018 to 87.5% in 2023 alongside Tesla's Model 3/Y surge). 
  - Over the years DOL researched, typical BEV range quadrupled from a median of 73 miles in 2011 to 291 miles in 2020, while PHEV range stayed flat at 19–38 miles. The apparent drop to 222 miles in 2021 is only a reporting cutoff—DOL stopped recording range for 96.3% of 2021 BEVs and 100% from 2022 on.
  - Between 2012 and 2020, within-maker improvement drove 59.3%, while Tesla's growing share accounted for the remaining 40.7%; non-Tesla BEV median range climbed from 73 to 258 miles, while Tesla moved from 265 to 291 miles.

- **Q2.** At the county level (n = 39), EVs per 1,000 residents are much more strongly associated with median household income (Spearman ρ = 0.69 [0.49, 0.82], p < 0.001) than with public charging ports per 10,000 residents (ρ = 0.49 [0.19, 0.74], p = 0.001).
  - Within metro counties (n = 19): Both are positive, but income is stronger (ρ = 0.89 [0.68, 0.97] vs. ρ = 0.66 [0.25, 0.87] for ports).
  - Within nonmetro counties (n = 20): Income still tracks adoption (ρ = 0.52 [0.09, 0.78], p = 0.020), while charging density weakens and is no longer statistically significant (ρ = 0.34 [-0.21, 0.77], p = 0.148).
  - Controlling for metro status via partial correlation keeps the same gap (income ρ = 0.74, ports ρ = 0.51).

  The result holds across all robustness checks: excluding King County barely changes either correlation (income ρ = 0.67, ports ρ = 0.47), restricting to pre-2022 stations leaves the port correlation unchanged (ρ = 0.49), and replicating across 1,766 census tracts confirms the strong income link (ρ = 0.74 [0.71, 0.77], p < 0.001).

- **Q3.** PHEVs account for 19.6% of EV registrations within 50 km of downtown Seattle and 27.2% at 50 km or more. After adjusting for model year and county income, PHEV odds are 4.4% higher per additional 50 km (odds ratio 1.044, 95% county-clustered CI 1.014–1.075). Excluding two fleet-heavy tracts near the airport gives a similar odds ratio of 1.039 (1.004–1.076).

- **Q4.** Across Washington's 49 legislative districts, median Tesla share among plug-in EVs rose from 13.0% for model years 2011–2014 to 50.0% for 2018–2020, then fell to 43.5% for 2023. From 2011–2014 to 2023, median HHI moved from 2,317 to 2,219 (paired Wilcoxon p = 0.496) and its IQR widened from 269 to 916 points. Among BEVs, median HHI fell from 4,725 to 2,904 and fell in 43 of 49 paired districts. The 2024 model-year data are shown separately.

- **Q5.** Raw adoption differs a lot by utility ownership type: municipal areas (Seattle, Tacoma) have a median of 25 EVs per 1,000 residents, IOU areas 15, PUD areas 13 and cooperative areas 11. Most of this gap goes with income and education. IOU tracts with the same income and metro status are the comparison:
  - PUD areas have 14% fewer EVs per resident (rate ratio 0.86 [0.80, 0.92]).
  - Cooperative areas have 19% fewer (0.81 [0.71, 0.91]).
  - Municipal areas have 9% more (1.09 [1.01, 1.18]).
  - Doubling income goes with 3.2× as many EVs per resident.
  - Once education is also held fixed, the PUD gap disappears and municipal areas fall below IOU areas.

  The BEV share is almost the same everywhere (77.8–80.0% after standardising for income, metro status and model year). The answer is very sensitive to how the multi-utility field is parsed: the rule decides whether 63% or 52% of EVs count as IOU customers and changes the effect size (Kruskal–Wallis ε²) four-fold, from 0.05 to 0.22. Only "PUD areas adopt less than comparable IOU areas" holds under every rule; the cooperative gap holds under three of the five rules (all five once education is added).

- **Q6.** Place and area context predict BEV vs PHEV only slightly better than chance: test ROC-AUC 0.58 for the model chosen on CV (logistic regression; gradient boosting 0.63), against 0.50 for the baseline. Even a perfect tract-level predictor would reach only 0.70. Education and income matter most; public charging density and utility type add nothing. Most errors are PHEV SUVs (Jeep Wrangler 4xe, BMW X5, RAV4 Prime) bought in the same areas as BEVs, so the mix is driven by the vehicle market more than by place.

## Summary and reflection

### Most important insights

1. **Who lives in a place matters more than what is built there.** Income and education are the strongest correlates of EV adoption in every question that measures them: at county level income tracks EVs per resident more closely than public charging ports do (Q2); doubling tract income goes with 3.2× as many EVs per resident (Q5); and education and income lead the permutation importance in Q6, while charging density and utility type add nothing. More public chargers alone are unlikely to close the adoption gap between areas.
2. **Where an EV is registered says little about which kind it is.** The BEV share hardly differs between utility types (77.8–80.0% after standardising, Q5) and rises only slowly with distance from Seattle (PHEV odds +4.4% per 50 km after adjustment, Q3). Place-only features predict BEV vs PHEV barely better than chance (test ROC-AUC 0.58, ceiling about 0.70, Q6). This does not depend on using ACS 2024, which a planner at the start of 2022 could not have had: with the ACS 2011–2015, 2015–2019 or 2016–2020 releases, the model chosen on CV is still logistic regression and its test AUC stays at 0.577–0.581 (`experiments/README.md`).
3. **The EV market changed more than the places did.** Tesla took about half of each district's registrations by 2018–2020 before falling back (Q4); the BEV share jumped to 80–88% once the Model 3 arrived (Q1); and 41% of the 2012–2020 gain in BEV range came from Tesla's growing share rather than from better batteries (Q1). The Q6 test error is driven by new PHEV SUVs, not by places.
4. **Data handling choices can change a conclusion.** The `Electric Range == 0` placeholder creates a fake fall in 2021 BEV range (Q1), and the rule used to read the multi-utility field decides whether 63% or 52% of EVs count as IOU customers and changes the Q5 effect size (ε²) four-fold, from 0.05 to 0.22. Every question therefore reports at least one robustness check, and we only state the conclusions that survive them.

**Most surprising finding.** We expected charging infrastructure and utility type to explain much of the BEV/PHEV mix. They explain almost nothing once income and education are known: a model that knows everything about a vehicle's location still cannot tell a BEV from a PHEV much better than a coin flip, because both are bought side by side in the same neighbourhoods.

### Limitations

- **Data.** The file is a stock of vehicles registered in April 2024, not a record of new sales, so older model years are under-represented (scrapped or moved vehicles) and model year 2024 is partial. `Electric Range` is unresearched for most BEVs from 2021 on and `Base MSRP` is almost always 0. `Electric Utility` lists overlapping service territories and is wrong in at least two checked places. Locations are ZIP centroids, and the charging-station export stops in July 2022.
- **Methods.** All results are associations from cross-sectional data, not causal effects. Area-level income and education describe neighbourhoods, not individual buyers (ecological fallacy). County-level tests rest on only 39 counties, and confidence intervals that resample vehicles in Q6 are somewhat too narrow because vehicles in the same tract share their features.
- **Scope.** Only Washington State and only plug-in vehicles: we cannot compare EV owners with buyers of petrol cars, and we have no data on home charging, prices or dealer supply.

### Future work

- Use the current data.wa.gov release and earlier snapshots to follow registrations over time (new registrations per year) instead of one stock snapshot.
- Add home-charging proxies (share of single-family, owner-occupied homes), vehicle prices, and the number of BEV and PHEV models on sale each year, which Q6 suggests drive the mix.
- Obtain an authoritative utility service-area map to replace the `Electric Utility` field in Q5.
- Use rural-urban commuting area (RUCA) codes at tract level, a tract-cluster bootstrap for Q6, and spatial models that allow for neighbouring areas.

### Individual reflection

**Nguyễn Trực Phúc (Q1, Q2).**
- *Difficulties and how I handled them.*
  - **The `Electric Range == 0` break.** `Electric Range` suddenly drops to zero for recent model years, and I had to keep this from distorting the trend. I checked the missing share by model year and vehicle type, then ran three robustness treatments side by side (`drop_zeros`, `my_le_2020`, `carry_forward`).
  - **Tesla versus better batteries.** I needed a way to separate the effect of Tesla selling well from the effect of every maker's batteries improving. I used a Kitagawa decomposition over 2012–2020, the period with enough researched range data.
- *What I learned.*
  - Find out why data are missing before plotting. A raw median would have suggested that EV range fell in 2021, when the real cause was the missing `Electric Range` values.
  - Control for confounders before drawing a conclusion or suggesting a policy. Then test the result by removing outliers and checking it at a finer level. For example, I dropped King County and repeated the analysis at tract level to see whether the overall pattern changed.
  - Working as a team, helping each other and using GitHub.
- *Limitations.*
  - **Missing range data.** 96.3% of 2021 BEVs and 100% of 2022–2023 BEVs have `Electric Range = 0`. Carrying values forward from earlier years cannot work for models first launched in 2022–2023.
  - **Charging-station data.** The AFDC data stop in July 2022, almost two years before the EV snapshot. In addition, 27 Washington stations (68 ports) could not be mapped to a county through their ZIP code.
  - **Washington only.** The results are tied to the state's particular conditions: cheap hydropower, its own incentive policies, and population concentrated around Seattle. They may not carry over to other US states.
- *Future work.*
  - Join EPA FuelEconomy.gov specifications by make, model and model year to recover the real range of BEVs from 2021 onwards.
  - Update the AFDC station data to 2024–2025.
  - Use time-series analysis to test whether new chargers near where people live actually lead nearby residents to buy EVs.
- *LLM use.*
  - I used Gemini to work out how to handle the `Electric Range == 0` values: checking the missing share by year and vehicle type, and running the three robustness treatments.
  - I also used Gemini to implement the Kitagawa decomposition and the bootstrap confidence intervals for Spearman's ρ.
  - I re-ran the whole notebook myself and checked the numbers against `scipy.stats`. A review with Gemini caught a labelling error in Q1.2.3, where a mean had been called a median.
  - Details are in `LLM_USAGE.md`.

**Nguyễn Thanh Toàn (Q3, Q4).**
- *Approach.*
  - **Q3.** I computed each vehicle's distance to downtown Seattle from its registered coordinates and joined county median household income (ACS 2024) by county code. I then compared the PHEV share across distance bands. A logistic regression with continuous distance gives the odds ratio per additional 50 km. That odds ratio falls from 1.110 in the crude model to 1.044 after adjusting for model year and county income. The association stays positive but becomes weaker.
  - **Q4.** For each legislative district and model-year group I computed the Tesla share and the HHI (the sum of squared percentage shares of all makes). The median HHI describes a typical district and the IQR measures how much districts differ. A paired Wilcoxon test compares each district's HHI between 2011–2014 and 2023. I repeated the analysis for BEVs only.
- *Difficulties and how I handled them.*
  - **Scope.** The raw table has 177,866 rows. I removed 389 vehicles registered outside Washington and 59 vehicles older than model year 2011, and recorded the row count after each filter with `RowLog`.
  - **Q3: missing coordinates and join checks.** Of the remaining 177,418 rows, 4 have no `Vehicle Location`. I dropped them because their distance to Seattle cannot be computed, which leaves 177,414 rows. For the income join I used county FIPS codes. I checked that each code appears only once in the ACS table, and compared row counts before and after the join. All 177,414 rows matched, and the join kept the row count unchanged.
  - **Q4: district and model-year checks.** I checked that legislative district codes lie in 1–49 and looked for empty make values. Neither check removed rows from the Washington sample. Q4 keeps the four rows without coordinates, because they still have the district and make needed for the HHI. Model year 2024 has only 7,072 registrations against 57,520 for 2023. Because 2024 is only partly recorded, I show it separately and use 2023 as the end point of the paired test.
  - **Q4: reading the indicators.** The Tesla share, the median HHI and the IQR move in different directions, which makes it easy to claim too much.
- *What I learned.*
  - **Q3.** Fitting models on the same sample shows how an estimate changes as variables are added. Stratified tables reveal a problem that the overall result can hide: low-income counties have no data close to Seattle.
  - **Q4.** The concentration in a typical district is different from how similar districts are to each other. The median HHI can fall while the IQR rises. A question about convergence therefore has to look directly at the spread, alongside the paired change in HHI by district.
- *Limitations and future work.*
  - **Q3.** County median income only describes the context where a vehicle is registered, and straight-line distance only measures closeness to Seattle. Low-income counties have no vehicles within 50 km, so the near-versus-far comparison in that group lacks data. Next steps would be to use road travel time, add urbanisation and access to charging, and check how the association changes with distance.
  - **Q4.** The analysis uses a single registration snapshot. The make-up of older model-year groups may reflect vehicles that were retired or moved to another district. HHI here measures concentration of registered vehicles by make. Next steps would be to collect new registrations or sales by year, align district boundaries across periods, and check the results with model-year groups of equal length.
- *LLM use.* Recorded in `LLM_USAGE.md`.

**Phạm Tấn Nhật Thịnh (Q5, Q6).**
- *Difficulties.*
  - **Q5: the `Electric Utility` field.** Many rows list several utilities separated by `|` and `||`. Compared with tract data, these utilities' service areas overlap in many places, which made the field hard to analyse. I changed approach and grouped utilities by who owns them (investor-owned, cooperative and so on). I then tried several attribution rules (`primary`, `last`, `corrected`) to see whether any pattern held. The results turned out to be very sensitive to the rule, so few interesting conclusions survived.
  - **Q5: wrong records.** I also found records that look wrong. For example, Tacoma's electric utility does not serve Bellevue, yet it is listed for vehicles there. Public sources also show that Snohomish PUD supplies electricity to the whole of Snohomish County, while PSE supplies only natural gas there. The unordered, messy lists made the field even harder to use.
  - **Q6: a weak result.** The biggest difficulty in Q6 was the weak score (test AUC 0.58). We did not add leaking features such as make or model to push the score up. Instead, we computed a ceiling for any place-only model and used error analysis to show that the limit lies in the data, because BEVs and PHEVs are registered in the same areas.
  - **How the ceiling was computed.** I gave each vehicle the actual BEV share of its tract during the test period. This is the best prediction possible from location alone, and its AUC is still only 0.70. However good a model is, it cannot pass about 0.70 using place alone. My model's 0.58 captures about 38% of the improvement that is possible.
  - **Other Q6 difficulties.**
    - Preventing leakage over time: train/test split and CV by model year, and only charging stations opened before 2022.
    - Imbalanced classes and a BEV share that changes by year: AUC as the metric and the threshold chosen on CV.
    - Keeping the CV-based model-selection rule even though gradient boosting did better on the test set.
    - Re-checking the model with older ACS releases. These were blocked from Vietnam, so we obtained them through IPUMS NHGIS. The result hardly changed.
- *What I learned.*
  - A data field has to be checked before it is trusted, as the utility labels in Q5 showed.
  - In Q6, a high score is worth nothing if it comes from information that would not be available at prediction time.
  - The data split has to match how the model would be used in practice: split by year, for the main data and for every auxiliary source.
  - A weak model can still answer a question clearly if we show how far any model could go and where it goes wrong.
  - Following the rules set before looking at the test set, and not claiming more than was measured, matter more than the numbers themselves.
- *LLM use.* I used Claude Code to help plan, draft and review code and notebooks; each use, and what I checked or changed, is recorded in `LLM_USAGE.md`.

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

## References

### A. Data sources

1. Washington State Department of Licensing (2024). *Electric Vehicle Population Data* [dataset]. data.wa.gov, `f6w7-q2d2`. https://data.wa.gov/d/f6w7-q2d2 (catalog entry: https://catalog.data.gov/dataset/electric-vehicle-population-data). Licensed under ODbL v1.0.
2. utkarshx27 (2024). *Electric Vehicle Population Data 2024*, version 2 (5 April 2024) [Kaggle dataset]. https://www.kaggle.com/datasets/utkarshx27/electric-vehicle-population-data
3. U.S. Census Bureau (2025). *American Community Survey 2020–2024 5-year estimates*, tables B01003, B19013, B19301, B17001, B08301, B15003, B25003. Retrieved through the Census Reporter API (release `acs2024_5yr`). https://censusreporter.org/
4. U.S. Census Bureau. *What are the population thresholds for the American Community Survey?* https://www.census.gov/help/topics/faq.what-are-the-population-thresholds-for-the-acs.html
5. U.S. Department of Energy, Alternative Fuels Data Center / National Renewable Energy Laboratory (2022). *Alternative fuel stations*, July 2022 export, via the Kaggle mirror by saketpradhan. https://www.kaggle.com/datasets/saketpradhan/electric-and-alternative-fuel-charging-stations
6. USDA Economic Research Service (2024). *Rural-Urban Continuum Codes, 2023*. https://www.ers.usda.gov/data-products/rural-urban-continuum-codes/documentation ; WA codes taken from the National Cancer Institute SEER table (1974–2023): https://seer.cancer.gov/seerstat/variables/countyattribs/ruralurban.html
7. Open Data Commons. *Open Database License (ODbL) v1.0*. http://opendatacommons.org/licenses/odbl/1.0/

### B. Existing work on this dataset

8. Kaggle notebooks for the dataset (Code tab): https://www.kaggle.com/datasets/utkarshx27/electric-vehicle-population-data/code
9. *The Status of Electric Vehicles in Washington*. https://merjemmm.github.io/WA-EV-Analysis/
10. vencerlanz09 (2022). *Electric Cars EDA with Feature Engineering* [Kaggle notebook]. https://www.kaggle.com/code/vencerlanz09/electric-cars-eda-with-feature-engineering. The most-voted notebook for this dataset: it drops rows with missing values, builds price-range and electric-range categories from the raw columns, and charts EV counts by location, make, model, type, CAFV eligibility and utility. It treats `Base MSRP` and `Electric Range` at face value. We instead show that their zeros are placeholders (98.1% and 51.7% of rows), treat them as missing, and test how the range trend depends on that choice (Q1, D6). We also split the multi-utility strings and check them against known service areas (Q5) rather than counting the raw labels.
11. dima806 (2024). *Electric vehicle counts USA CatBoost+SHAP* [Kaggle notebook]. https://www.kaggle.com/code/dima806/electric-vehicle-counts-usa-catboost-shap. Fits a gradient-boosting model (CatBoost) with SHAP explanations on EV count data from several sources. Our ML question is different: Q6 classifies each vehicle as BEV or PHEV from place features only, with an explicit leakage list, a split by model year and permutation importance.
12. Other notebooks on the dataset's Kaggle Code tab (16 in December 2026, e.g. *ElectricVehiclePopulationEDA* by sabirbagwan, *Electric Vehicle Analysis* by kylwood, *EDA on Electric Vehicles in Washington state (US)* by kripri265) are, judging from their outlines, mostly descriptive EDA: counts by make, model, county and type, and range histograms, without normalising by population, merging census or charging data, or reporting uncertainty. We took no code from them; they helped us see which questions had already been answered descriptively.

### C. Domain sources used to check the data

13. Snohomish County PUD. *Quick facts* (service area: all of Snohomish County and Camano Island). https://www.snopud.com/quickfacts (used in Q5 to check the `Electric Utility` labels).
14. Tacoma Public Utilities. *About Tacoma Power* (service area and service area map). https://www.mytpu.org/about-tpu/services/power/about-tacoma-power/ (used in Q5).

### D. Methods

15. Kruskal, W. H., & Wallis, W. A. (1952). Use of ranks in one-criterion variance analysis. *Journal of the American Statistical Association*, 47(260), 583–621.
16. Tomczak, M., & Tomczak, E. (2014). The need to report effect size estimates revisited: An overview of some recommended measures of effect size. *Trends in Sport Sciences*, 1(21), 19–25. (ε² for Kruskal–Wallis)
17. Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall/CRC.
18. Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *Journal of the American Statistical Association*, 22(158), 209–212.
19. Hernán, M. A., & Robins, J. M. (2020). *Causal Inference: What If*. Chapman & Hall/CRC. (standardisation / g-computation, used for the adjusted BEV share in Q5)
20. Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32. (origin of permutation importance, used in Q6)
21. Q4 concentration metric. HHI is the sum of the squared percentage shares of each make within a district and model-year cycle, on a scale of 0 to 10,000. See `src/features.py`.

### E. Software

22. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
23. McKinney, W. (2010). Data structures for statistical computing in Python. *Proceedings of the 9th Python in Science Conference*, 56–61. (pandas)
24. Virtanen, P., et al. (2020). SciPy 1.0: Fundamental algorithms for scientific computing in Python. *Nature Methods*, 17, 261–272.
25. Harris, C. R., et al. (2020). Array programming with NumPy. *Nature*, 585, 357–362.
26. Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. *Computing in Science & Engineering*, 9(3), 90–95.

### F. Course materials and AI assistance

27. CSC17104 Programming for Data Science, *Final Project* brief (2026), `docs/CSC17104_2026_Final_Project.pdf`, and the lecturer's *Final Project* slides.
28. LLM assistance: every use is recorded, with the prompt purpose and what was checked, in [`LLM_USAGE.md`](LLM_USAGE.md).

## License and attribution

The EV data © Washington State Department of Licensing is used under the ODbL v1.0. Census, AFDC and USDA data are U.S. government works. All LLM assistance is recorded in `LLM_USAGE.md`.
