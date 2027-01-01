# Banking Branch Expansion and Household Consumption Pattern Analysis

An empirical data science and econometric analysis examining how commercial bank branch expansion and regional credit inequality correlate with household consumption expenditure across **696 Indian districts** over four longitudinal timelines (**2009–10, 2014–15, 2022–23, and 2023–24**).

---

## Research Question
How does physical banking branch expansion versus total credit volume drive real household consumption growth and spending composition across Indian districts?

## Key Findings
* **+77.7% Higher Real Consumption Growth:** Districts with high bank branch expansion recorded **+77.7% higher real consumption growth** than low-expansion districts.
* **Aspirational Spending Drivers:** Physical branch density strongly correlates with increased household spending on **durables, education, and transport**.
* **Credit Concentration vs. Grassroots Impact:** Total corporate credit volume shows negligible correlation with grassroots household consumption because credit remains heavily concentrated in major metropolitan hubs.
* **Methodological Controls:** Population-weighted normalization removes size-induced distortions in district-level consumption metrics, and data harmonization isolates survey-design artifacts in the 2014–15 round.

## Data Sources
* **Reserve Bank of India (RBI):** District-level banking infrastructure, branch counts, and credit/deposit data.
* **National Sample Survey (NSS / HCES):** Household Consumption Expenditure Survey microdata (MPCE) covering 2009–10, 2014–15, 2022–23, and 2023–24.

## Methodology & Pipeline
1. **Administrative Harmonization:** Standardized district boundaries across splits and merges to maintain a consistent panel of ~696 districts across all four rounds.
2. **Data Cleaning & Artifact Detection:** Identified and controlled for survey-design artifacts and sudden historical spikes (notably in the 2014–15 round) as well as zero-value anomalies.
3. **Econometric Modeling:** Constructed **population-weighted bin-scatter plots**, confidence-interval bar charts, and **Gini/Lorenz inequality curves** to measure distributional shifts and Engel's law expenditure patterns.

## Tech Stack
* **Language:** Python 3.12
* **Data Manipulation & Analysis:** Pandas, NumPy, SciPy / Scikit-learn
* **Visualization:** Matplotlib, Seaborn

## Repository Structure
```text
├── data/               # Processed/harmonized RBI and HCES datasets (raw data excluded if restricted)
├── notebooks/          # Exploratory data analysis and econometric modeling notebooks
├── scripts/            # Data cleaning, district mapping, and plotting scripts
├── graphs/             # Exported bin-scatter plots, CI charts, and Gini/Lorenz curves
└── README.md
