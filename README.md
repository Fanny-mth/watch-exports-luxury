# Do Swiss Watch Exports Predict Luxury Stock Returns?

Semester project, Advanced Data Analytics, HEC Lausanne, autumn 2026.
Author: **Fanny Mathieu**

**Research question.** Do monthly Swiss watch export data, broken down by destination market (e.g. the United States, China, Hong Kong), predict the future stock returns of listed European luxury groups, beyond market and macroeconomic variables?

**Approach.** For each of eight luxury groups, next-month returns are forecast out-of-sample with and without the export variables: OLS, Ridge, Lasso, principal component regression and an LSTM for the size of the return; logistic regression and a random forest for its direction. Forecasts are evaluated with a walk-forward (expanding window) scheme against the historical mean, using the out-of-sample R² and the Clark–West test.

- Paper: [`paper/paper.pdf`](paper/paper.pdf)
- Video (≈15 min): https://drive.google.com/file/d/1SfVL_z6tNpw-LfRbFn5obS5x21udsJRH/view?usp=drive_link

## Repository layout

```
├── notebooks/                  one notebook per stage, run in this order
│   ├── 01_get_data.ipynb             download prices and customs data, extract watch exports
│   ├── 02_prepare_dataset.ipynb      build the model data set (targets, controls, lagged exports)
│   ├── 03_descriptive_pca.ipynb      descriptive figures, PCA of returns and of export growth
│   ├── 04_regression.ipynb           OLS / Ridge / Lasso / PCR, out-of-sample R², Clark–West tests
│   ├── 05_classification.ipynb       direction of returns: logistic regression, random forest
│   ├── 06_lstm_comparison.ipynb      LSTM and comparison of all models on the same months
│   └── 07_robustness.ipynb           key comparison without 2020-21 and at a 3-month horizon
├── src/watchlux/               code shared by the notebooks
│   ├── config.py                     every setting (tickers, markets, lags, window sizes)
│   ├── data_sources.py               downloading and reading the raw files
│   ├── features.py                   returns, export growth, timing of the variables
│   ├── models.py                     model definitions
│   ├── lstm.py                       LSTM network and its walk-forward training
│   ├── evaluation.py                 walk-forward loop, R² out-of-sample, Clark–West test
│   └── plotting.py                   figure style, saving figures and LaTeX tables
├── data/
│   ├── exports/watch_exports_by_market.csv   monthly watch exports by market (committed)
│   ├── raw/                          downloaded files (not committed, see below)
│   └── processed/                    model-ready data (not committed, re-created by notebook 02)
├── results/
│   ├── figures/                      every figure of the paper (PDF and PNG)
│   └── tables/                       every table of the paper (CSV and LaTeX)
├── paper/                      the paper (PDF) and the presentation
└── requirements.txt
```

Every figure and table in the paper is written to `results/` by one of the notebooks; the notebook that produces each is named in its caption.

## How to run

```bash
git clone https://github.com/Fanny-mth/watch-exports-luxury.git
cd watch-exports-luxury
pip install -r requirements.txt
```

**Everything in one command** (runs notebooks 01 to 07 in order and saves their outputs):

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/0*.ipynb
```

**Or stage by stage:** open the notebooks in JupyterLab and run them in order (01 to 07), each with *Kernel → Restart Kernel and Run All Cells*. Each notebook runs from top to bottom in a fresh kernel and only needs the outputs of the notebooks before it.

**Resources and running time.** The project is sized for the course workspace (no GPU needed). It was developed and run on a personal laptop (Apple M1, Python 3.14 with Anaconda); approximate times:

| Notebook | Time |
|---|---|
| 01 Get data | 5–15 min (download of the ~660 MB customs file and extraction of watches; the download is skipped if the file is already on disk) |
| 02 Prepare data set | < 1 min |
| 03 Descriptive and PCA | < 1 min |
| 04 Regression | ≈ 2 min |
| 05 Classification | ≈ 4 min |
| 06 LSTM and comparison | ≈ 2–5 min |
| 07 Robustness | ≈ 3–5 min |

## Data and licences

| Data | Source | Licence / terms | In the repository |
|---|---|---|---|
| Swiss exports by tariff number and country, monthly since 1988 ("Goods: Foreign trade by tariff number / country") | Federal Office for Customs and Border Security (FOCBS), [opendata.swiss](https://opendata.swiss/en/dataset/waren-aussenhandel-nach-tarifnummer-land) | Open use, source must be cited; commercial use needs the data owner's permission | Only the extracted watch series (HS 9101 + 9102) in `data/exports/`; the full file is downloaded by notebook 01 |
| Stock prices, STOXX Europe 600 / Euro Stoxx 50, EUR/USD, EUR/CNY, EUR/CHF | Yahoo Finance, via the [`yfinance`](https://github.com/ranaroussi/yfinance) package | Yahoo's terms of service: personal and research use; data are not redistributed | No; downloaded by notebook 01 |

The customs file is updated every month and marks each row as definitive or provisional (`status` column); the most recent months are provisional and may be revised. The sample ends with the last month available when notebook 01 is run (November 2026 for the results in the paper).

## Key design choices

- **No look-ahead bias.** Customs figures for a month are published during the following month, so a forecast made at the end of month *t* only uses exports up to month *t − 1* (`config.PUBLICATION_LAG`).
- **Seasonality.** Exports enter as year-on-year growth of 3-month sums, which removes Christmas and Chinese New Year effects.
- **No partial month.** The month in progress when the data are downloaded is dropped, so no incomplete return is used as a target.
- **Same months for every comparison.** For a given stock, all models are estimated and evaluated on exactly the same months.
- **Out-of-sample only.** First estimation on 96 months, then re-estimation every 12 months on all past data; penalties are tuned inside each training window with time-ordered folds.

## Declaration of tools

I used Claude (Anthropic), a generative AI assistant, throughout the project. Following my research design (research question, data sources, choice of stocks and sample period, as approved in my proposal), Claude helped me write the code of the module and notebooks, helped me debug the errors that appeared when I ran them on my computer, and helped me draft and revise the text of the paper and its references.

I ran every notebook myself on my own laptop and reported the problems I found, which were then fixed (for example, quotes before a stock's listing date and a library conflict on my computer). The full pipeline was also run from a fresh clone on Nuvolos to check that it is reproducible. I checked that the figures and tables in the paper match the saved outputs, and I take responsibility for the content of the paper.
