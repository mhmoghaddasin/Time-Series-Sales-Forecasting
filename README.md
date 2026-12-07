# Time Series Forecasting — Sales Analysis

**Author:** Mohammad Hadi Moghaddasin

A notebook-based time-series project that explores daily sales data and compares statistical forecasting models with a PyTorch LSTM.

## Project overview

The notebook covers:

1. Loading and inspecting the train/test data
2. Building daily total sales time series
3. Exploring trends, calendar effects, ACF and PACF
4. Testing stationarity with ADF and applying differencing
5. Forecasting with ARIMA and SARIMA
6. Building an LSTM model with PyTorch
7. Tuning LSTM hyperparameters with Grid Search
8. Comparing models with MAE, RMSE and MAPE

The notebook's explanations are primarily in Persian, while code, model names, and technical terminology are in English.

## Repository structure

```text
.
├── time-series-sales-forecasting.ipynb
├── README.md
├── requirements.txt
├── .gitignore
└── data/                         # optional; not included
    └── time_series_hw_data.zip   # or train.csv and test.csv
```

## Dataset

The notebook expects `train.csv` and `test.csv`. It searches for the files:

- in the notebook's working directory;
- in a subdirectory;
- or in `time_series_hw_data.zip` in the project root or `data/`.

The training data must include at least `date` and `sales` columns. The test file is loaded for inspection; it does not contain a `sales` target used for model evaluation.

**Dataset files are not included in this repository.** Add the data locally before running the notebook, and do not commit data files unless you have permission to redistribute them.

## Setup

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
```

Activate the environment:

**Windows CMD**
```cmd
.venv\Scripts\activate
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For PyTorch, use the installation command appropriate for your CPU/CUDA environment if the default package installation is not suitable: https://pytorch.org/get-started/locally/

## Run

Start Jupyter:

```bash
jupyter lab
```

Open `time-series-sales-forecasting.ipynb` and run the cells from top to bottom.

The notebook reserves the last 30 observations of the training series as a time-ordered final validation period. The LSTM Grid Search also uses a separate internal validation split. Grid Search trains multiple neural networks and may take some time, especially on CPU.

## Evaluation

Models are compared using:

- **MAE** — Mean Absolute Error
- **RMSE** — Root Mean Squared Error
- **MAPE** — Mean Absolute Percentage Error

Lower values indicate lower forecast error. The notebook's saved run reports SARIMA as the best model in the final comparison; rerunning with a different dataset, environment, or configuration may produce different results.

## Reproducibility notes

- The notebook sets random seeds for NumPy and PyTorch in the relevant sections.
- Time order is preserved; observations are not randomly shuffled.
- Scalers are fitted on training portions to reduce data leakage.
- Hyperparameters are selected using internal validation rather than the final validation period.

## Security and data handling

Do not upload `.env` files, API keys, passwords, private datasets, or company-confidential material. Keep local data files out of Git unless redistribution is explicitly permitted.
