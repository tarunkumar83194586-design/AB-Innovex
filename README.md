# 🎬 Movie Ratings Analysis

[![CI](https://github.com/your-username/Movie_Ratings_Analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/your-username/Movie_Ratings_Analysis/actions)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![Streamlit](https://img.shields.io/badge/streamlit-1.40-red)
![License](https://img.shields.io/badge/license-MIT-green)

An interactive **Data Science dashboard** that cleans, explores and visualises a public movie dataset
(ratings, votes, genres, directors, runtimes and release years). Built with **Python**, **pandas**,
**NumPy**, **Plotly**, **Matplotlib** and **Streamlit**, and ready for **Streamlit Community Cloud**.

> Data Science Internship · 45 Days · Task 1 – Movie Ratings Analysis

## Screenshots

Save screenshots of each page in `screenshots/` using the file names below (a browser window about
1440 px wide works well) and they will appear here.

| Home | Dashboard |
|---|---|
| ![Home](screenshots/home.png) | ![Dashboard](screenshots/dashboard.png) |

| EDA Report | Movie Explorer | Insights |
|---|---|---|
| ![EDA Report](screenshots/eda_report.png) | ![Movie Explorer](screenshots/movie_explorer.png) | ![Insights](screenshots/insights.png) |

## Features

- **Six pages**: Home, Dashboard, EDA Report, Movie Explorer, Insights and About
- **Shared sidebar filters**: movie search, genre, release year, rating range, minimum votes, runtime,
  certificate and director, with a reset button and a live match count
- **Dashboard**: 7 KPI cards and 12 interactive Plotly charts, loaded one section at a time
- **EDA report**: shape, data types, missing values, NumPy statistics, cleaning report, raw vs cleaned
  data and Matplotlib figures
- **Movie Explorer**: full movie profile, sortable and searchable table, CSV downloads
- **Insights**: 12 automatic findings as cards, plus charts and a plain-language summary
- **Robust data cleaning**: automatic column detection (IMDb, MovieLens, TMDB style), validation,
  duplicate removal, impossible-value handling and a cleaning report
- **Friendly failures**: missing, empty or corrupt datasets, missing optional columns and tiny selections
  never crash the app
- **Production touches**: caching, lazy loading, structured logging, 133 automated tests and CI

## Architecture

```mermaid
flowchart LR
    CSV[data/movies.csv] --> L[loader.py]
    L --> P[preprocessing.py]
    P --> DS[data_service.py<br/>cached dataset]
    DS --> F[filters.py<br/>sidebar filters]
    F --> E[eda.py / insights.py]
    E --> C[plotly_charts.py / mpl_charts.py]
    C --> U[ui.py]
    U --> PG[pages/*.py]
    A[app.py<br/>router + sidebar] --> PG
```

| Layer | Modules | Responsibility |
|---|---|---|
| Data | `loader.py`, `preprocessing.py` | Read the CSV safely, clean it, report what changed |
| Analysis | `eda.py`, `insights.py` | pandas and NumPy statistics, automatic findings |
| Visualisation | `plotly_charts.py`, `mpl_charts.py` | Interactive and static charts that return figure objects |
| App | `data_service.py`, `filters.py`, `ui.py`, `config.py` | Caching, filters, shared components, settings |
| Pages | `app.py`, `pages/` | Navigation and the six Streamlit pages |
| Support | `helpers.py`, `logger.py` | Formatting utilities and logging |

## Project Workflow

1. **Load**: `utils/loader.py` reads `data/movies.csv` (UTF-8, BOM or Latin-1) with clear errors
2. **Clean**: `utils/preprocessing.py` standardizes columns, fixes types and years, removes duplicates and
   impossible values, and returns a cleaning report
3. **Analyse**: `utils/eda.py` and `utils/insights.py` compute statistics and findings
4. **Visualise**: `utils/plotly_charts.py` and `utils/mpl_charts.py` build the charts
5. **Present**: `app.py` and `pages/` combine filters, KPIs, charts, tables and downloads

## Folder Structure

```text
Movie_Ratings_Analysis/
├── app.py                    # entry point: page config, navigation, sidebar filters
├── requirements.txt          # runtime dependencies (used by Streamlit Cloud)
├── requirements-dev.txt      # pytest and ruff
├── pyproject.toml            # ruff and pytest settings
├── README.md
├── LICENSE
├── .gitignore
├── .github/workflows/ci.yml  # lint + tests on every push
├── .streamlit/config.toml    # theme and server settings
├── data/movies.csv
├── assets/logo.png
├── pages/
│   ├── home.py
│   ├── dashboard.py
│   ├── eda_report.py
│   ├── movie_explorer.py
│   ├── insights_page.py
│   └── about.py
├── utils/
│   ├── config.py             # names, links, author details
│   ├── loader.py
│   ├── preprocessing.py
│   ├── eda.py
│   ├── insights.py
│   ├── plotly_charts.py
│   ├── mpl_charts.py
│   ├── data_service.py
│   ├── filters.py
│   ├── ui.py
│   ├── helpers.py
│   └── logger.py
├── tests/                    # pytest suite (133 tests)
├── notebooks/movie_eda.ipynb
└── screenshots/
```

## Installation

Requires **Python 3.12+**.

```bash
git clone https://github.com/<your-username>/Movie_Ratings_Analysis.git
cd Movie_Ratings_Analysis

python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## Usage

```bash
streamlit run app.py
```

Open http://localhost:8501, use the sidebar filters, and move between pages from the navigation menu.

Use the analysis layer on its own:

```python
from utils.preprocessing import load_clean_dataset
from utils import eda, insights, plotly_charts

df, report = load_clean_dataset()  # cleaned DataFrame + cleaning report
eda.top_rated_movies(df, n=10)  # pandas / NumPy analysis
insights.generate_insights(df)  # structured insights
plotly_charts.create_rating_distribution(df).show()
```

Set `MOVIE_APP_LOG_LEVEL=DEBUG` (or `WARNING`) to change how much the app logs. To explore the notebook, run
`pip install notebook` and then `jupyter notebook notebooks/movie_eda.ipynb`.

## Testing and Code Quality

```bash
pip install -r requirements-dev.txt
pytest              # 133 tests: loading, cleaning, filters, EDA, insights, charts, helpers and every page
ruff check .        # lint
ruff format .       # formatting
```

## Personalise the Author Details

Edit `DEFAULT_AUTHOR` in `utils/config.py`, or on Streamlit Community Cloud add this under **Settings → Secrets**:

```toml
[author]
name = "Your Name"
role = "Data Science Intern"
github = "https://github.com/your-username"
linkedin = "https://www.linkedin.com/in/your-profile"
```

## Deployment on Streamlit Community Cloud

1. Push the project to a **public GitHub repository** (including `data/movies.csv`).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **Create app** and choose the repository and branch.
4. Set **Main file path** to `app.py`.
5. Under **Advanced settings**, select **Python 3.12**.
6. Click **Deploy**. Dependencies install automatically from `requirements.txt`.

The app uses only relative paths, reads the bundled CSV, and needs no secrets or environment variables.

## Dataset Information

The data is the public [Vega Datasets](https://github.com/vega/vega-datasets) movies file: about 3,200 films
with IMDb ratings and votes, genres, directors, runtimes, MPAA certificates and box-office figures.

Cleaning turns 3,201 raw rows into 2,987 usable movies (rows without a rating, title or year are removed).
The source stored some old films with the wrong century (for example 2027 instead of 1927); the pipeline repairs
these and reports how many it fixed. Runtime and gross are left empty when unknown instead of being guessed.

## Technology Stack

| Area | Tools |
|---|---|
| Language | Python 3.12+ |
| App | Streamlit 1.40 |
| Data | pandas 2.2, NumPy 2.1 |
| Charts | Plotly 5.24, Matplotlib 3.9 |
| Quality | pytest, ruff, GitHub Actions |

## Future Improvements

- Compare two movies or two genres side by side
- Add more public datasets (MovieLens, TMDB) with a dataset picker
- Save and share filter presets through URL parameters
- Add poster and trailer lookup for the selected movie
- Add a coverage report and visual regression tests

## License

Released under the [MIT License](LICENSE).

## Acknowledgements

- [Vega Datasets](https://github.com/vega/vega-datasets) for the public movie data
- [Streamlit](https://streamlit.io), [Plotly](https://plotly.com/python/), [pandas](https://pandas.pydata.org) and
  [Matplotlib](https://matplotlib.org) for the tools
- Built as Task 1 of the A&B Innovex Data Science internship

**Author:** Your Name · [GitHub](https://github.com/your-username) · [LinkedIn](https://www.linkedin.com/in/your-profile)
