# ============================================================
# Project Configuration
# ============================================================


# ------------------------------------------------------------
# Research Period
# ------------------------------------------------------------

START_DATE = "2010-01-01"
END_DATE = "2026-01-01"


# ------------------------------------------------------------
# Market Data
# ------------------------------------------------------------

TICKERS = {
    "equity": "^NSEI",
    "gold": "GOLDBEES.NS",
    "fixed_income": "LIQUIDBEES.NS",
    "vix": "^INDIAVIX",
}


# ------------------------------------------------------------
# Feature Engineering
# ------------------------------------------------------------

MOMENTUM_WINDOWS = [
    5,
    21,
    63,
]

VOLATILITY_WINDOWS = [
    21,
    63,
]

TRADING_DAYS_PER_YEAR = 252


# ------------------------------------------------------------
# Hidden Markov Model
# ------------------------------------------------------------

N_STATES = 3

HMM_FEATURES = [
    "EquityReturn",
    "Momentum_21",
    "Momentum_63",
    "Volatility_21",
    "VIX",
]

HMM_COVARIANCE_TYPE = "full"

HMM_N_ITER = 1000

HMM_TOL = 1e-4

HMM_RANDOM_SEEDS = [
    11,
    22,
    33,
    44,
    55,
    66,
    77,
    88,
    99,
    110,
]


# ------------------------------------------------------------
# Walk-Forward Validation
# ------------------------------------------------------------

# Approximately three years of observations must exist before
# the first out-of-sample regime prediction.
WALK_FORWARD_MIN_TRAIN = 756

# Refit the scaler and HMM approximately once per month.
WALK_FORWARD_REFIT_FREQUENCY = 21

# Fewer initializations are used during walk-forward fitting to
# keep computation manageable. Each fit still starts from
# multiple seeds to reduce sensitivity to local optima.
WALK_FORWARD_RANDOM_SEEDS = [
    11,
    33,
    55,
]

# ------------------------------------------------------------
# Portfolio Optimization and Backtesting
# ------------------------------------------------------------

ASSET_COLUMNS = [
    "Equity",
    "Gold",
    "FixedIncome",
]

# Portfolio is reconsidered approximately once per month.
PORTFOLIO_REBALANCE_FREQUENCY = 21

# Minimum historical observations before estimating portfolio
# moments. The walk-forward HMM already has considerably more
# history when the OOS period begins.
PORTFOLIO_MIN_HISTORY = 252

# Risk-aversion parameters for regime-dependent mean-variance
# optimization.
BULL_RISK_AVERSION = 3.0
BEAR_RISK_AVERSION = 10.0

# 5 basis points = 0.05%.
TRANSACTION_COST_BPS = 5.0

# Numerical regularization added to covariance matrices.
COVARIANCE_REGULARIZATION = 1e-6

# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------

DATA_DIR = "data"
FIGURES_DIR = "figures"
RESULTS_DIR = "results"