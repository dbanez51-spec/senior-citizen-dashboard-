# Senior Citizen Population Growth Forecasting and Service Demand Planning for Talacogon

An interactive decision-support dashboard (Streamlit) for the Mayor and Sangguniang Bayan, OSCA, MSWDO, the Municipal Health Office/RHU, and barangay officials of Talacogon, Agusan del Sur.
It forecasts the senior citizen (age 60 and over) population and service demand per barangay, groups barangays by senior profile (K-Means), and suggests budget, staff, and service actions.

> **DEMO DATA.** Until real municipal files are loaded, the app shows synthetic data (seed 42). Nothing in the demo is a finding about Talacogon.
> The dashboard **supports the judgment of officials. It does not replace the official eligibility rules** for social pension or other benefits.
> **Privacy:** aggregated data only (one row per barangay per year). No names, addresses, or personal records (Data Privacy Act, RA 10173).

## Files
| File | What it does |
|---|---|
| `app.py` | Page setup, sidebar menu, data source, then opens the chosen page |
| `data_utils.py` | Demo data generator, upload reading, cleaning, derived columns |
| `models.py` | Holt, ARIMA, linear trend, hold-out errors, prediction ranges, K-Means + PCA |
| `insights.py` | Template-based text, SSRI, What-If Planner, recommended actions |
| `report.py` | Report content, PDF (reportlab), Excel (openpyxl) |
| `pages.py` | The 6 pages and the shared filter bar |
| `tests/test_app.py` | Tests (plain Python + Streamlit AppTest) |
| `data/template.csv` | Blank template with all columns |

## Run on your computer
1. Install Python 3.10, 3.11 or 3.12.
2. Open a terminal in this folder, then:
```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        Mac/Linux:  source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
3. Run the tests: `python -m pytest tests -v`

## Use your own data
Sidebar > Data source > **Blank template (CSV)** > download, fill it in (one row per barangay per year), then choose **Upload CSV or XLSX**.
Only `year`, `barangay`, `seniors_60plus` are required. If other columns are missing, only the visuals that need them are hidden. Small gaps (up to 3 years in a row) are filled by straight-line interpolation inside each barangay, and the app tells you how many cells were filled.

## Deploy on GitHub + Streamlit Community Cloud
1. Create a new **public** repository on github.com (for example `talacogon-senior-dashboard`).
2. Upload all files of this folder (keep the `.streamlit/` and `data/` folders), or push with Git:
```bash
git init && git add . && git commit -m "Talacogon senior dashboard"
git branch -M main
git remote add origin https://github.com/<your-username>/talacogon-senior-dashboard.git
git push -u origin main
```
3. Go to https://share.streamlit.io, sign in with GitHub, click **Create app** > **Deploy a public app from GitHub**.
4. Pick the repository, branch `main`, main file `app.py`. In **Advanced settings** choose Python 3.11 (or 3.10 to 3.12).
5. Click **Deploy**. The first start installs `requirements.txt` and may take a few minutes.
6. Do not upload real personal records. Only aggregated counts.

## Limitations
- The demo data are synthetic. All numbers, clusters and recommendations on screen are demonstrations until real municipal files are loaded.
- Forecasts are estimates. Yearly series are short (often 10 years or fewer), so ranges are wide and the hold-out test uses only the last 2-3 years.
- Prediction ranges are approximations (normal assumption). The municipal total in Decision Support adds barangay ranges in quadrature.
- For the barangay-by-barangay forecasts in Decision Support, ARIMA uses a smaller search (p, d, q up to 1) to stay fast. The Data Mining page uses the full search (up to 2).
- SSRI scores are relative (each part is scaled across the barangays), and tier cut-offs (60 and 40) are a simple rule. "Seniors per staff" (default 500) is a planning assumption, not a standard.
- The tool does not decide who is eligible for any benefit.
