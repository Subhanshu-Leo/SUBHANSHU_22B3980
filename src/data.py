import os

import matplotlib.pyplot as plt
import pandas as pd
import yfinance as yf

from src.config import (
    START_DATE,
    END_DATE,
    TICKERS,
    DATA_DIR,
    FIGURES_DIR,
)


# ============================================================
# Data Download
# ============================================================

def download_market_data():
    """
    Download daily market data from Yahoo Finance.

    Portfolio assets:
        Equity       -> NIFTY 50
        Gold         -> Gold BeES
        FixedIncome  -> Liquid BeES

    Regime indicator:
        VIX          -> India VIX

    Returns
    -------
    prices : pd.DataFrame
        Adjusted closing prices for portfolio assets.

    vix : pd.Series
        India VIX closing level.
    """

    print("Downloading market data...")

    raw = yf.download(
        list(TICKERS.values()),
        start=START_DATE,
        end=END_DATE,
        auto_adjust=False,
        progress=False,
    )

    if raw.empty:
        raise RuntimeError("Yahoo Finance returned no data.")

    prices = pd.DataFrame(index=raw.index)

    prices["Equity"] = raw["Adj Close"][TICKERS["equity"]]
    prices["Gold"] = raw["Adj Close"][TICKERS["gold"]]
    prices["FixedIncome"] = raw["Adj Close"][TICKERS["fixed_income"]]

    vix = raw["Close"][TICKERS["vix"]].copy()
    vix.name = "VIX"

    return prices, vix


# ============================================================
# Known Data Corrections
# ============================================================

def correct_known_anomalies(prices):
    """
    Correct known source-data anomalies.

    Yahoo Finance contains a 100x scaling anomaly for GOLDBEES.NS
    on 2019-12-19 and 2019-12-20.

    The surrounding prices are approximately 33-34, whereas Yahoo
    reports 0.3355 and 0.3365 on these two dates.

    These observations are rescaled by 100.
    """

    prices = prices.copy()

    gold_scale_dates = [
        "2019-12-19",
        "2019-12-20",
    ]

    print("\nCorrecting known Gold BeES scaling anomaly...")

    for date in gold_scale_dates:

        timestamp = pd.Timestamp(date)

        if timestamp not in prices.index:
            raise RuntimeError(
                f"Expected Gold anomaly date {date} not found."
            )

        old_value = prices.loc[timestamp, "Gold"]

        prices.loc[timestamp, "Gold"] = old_value * 100

        new_value = prices.loc[timestamp, "Gold"]

        print(
            f"{date}: "
            f"{old_value:.6f} -> {new_value:.6f}"
        )

    return prices


# ============================================================
# Data Alignment / Cleaning
# ============================================================

def clean_and_align_data(prices, vix):
    """
    Combine portfolio prices and VIX and retain only dates where
    every required series is available.

    No forward filling is performed.

    Returns
    -------
    clean_data : pd.DataFrame
        Aligned Equity, Gold, FixedIncome and VIX data.
    """

    combined = prices.copy()
    combined["VIX"] = vix

    rows_before = len(combined)

    clean_data = combined.dropna().copy()

    rows_after = len(clean_data)

    print("\nAligning market data...")
    print(f"Rows before alignment: {rows_before}")
    print(f"Rows after alignment:  {rows_after}")
    print(f"Rows removed:          {rows_before - rows_after}")

    if clean_data.isna().any().any():
        raise RuntimeError(
            "Missing values remain after data cleaning."
        )

    return clean_data


# ============================================================
# Returns
# ============================================================

def calculate_returns(clean_data):
    """
    Calculate day-over-day percentage returns for portfolio assets.

    VIX is not included because it is a regime indicator rather than
    an investable portfolio asset.

    Returns
    -------
    returns : pd.DataFrame
        Daily simple returns.
    """

    asset_columns = [
        "Equity",
        "Gold",
        "FixedIncome",
    ]

    returns = clean_data[asset_columns].pct_change(
        fill_method=None
    )

    returns = returns.dropna()

    return returns


# ============================================================
# Validation
# ============================================================

def validate_data(clean_data, returns):
    """
    Perform basic sanity checks after cleaning.
    """

    print("\n" + "=" * 60)
    print("CLEAN DATA SUMMARY")
    print("=" * 60)

    print(f"\nObservations: {len(clean_data)}")

    print(
        f"Date range: "
        f"{clean_data.index.min().date()} -> "
        f"{clean_data.index.max().date()}"
    )

    print("\nMissing values:")
    print(clean_data.isna().sum())

    print("\nPrice summary:")
    print(clean_data.describe())

    print("\n" + "=" * 60)
    print("RETURN SUMMARY")
    print("=" * 60)

    print("\nDaily return statistics:")
    print(returns.describe())

    print("\nLargest daily gains:")
    print(returns.max())

    print("\nLargest daily losses:")
    print(returns.min())

    print("\nGold returns around anomaly dates:")

    anomaly_window = returns.loc[
        "2019-12-16":"2019-12-26",
        "Gold"
    ]

    print(anomaly_window)


# ============================================================
# Save Data
# ============================================================

def save_data(clean_data, returns):
    """
    Save cleaned market data and returns to CSV.
    """

    os.makedirs(DATA_DIR, exist_ok=True)

    prices_path = os.path.join(
        DATA_DIR,
        "market_data.csv",
    )

    returns_path = os.path.join(
        DATA_DIR,
        "returns.csv",
    )

    clean_data.to_csv(prices_path)
    returns.to_csv(returns_path)

    print("\nSaved cleaned datasets:")
    print(f"  {prices_path}")
    print(f"  {returns_path}")


# ============================================================
# Plot Prices
# ============================================================

def plot_prices(clean_data):
    """
    Plot normalized asset prices.

    Each asset is rebased to 100 at the beginning of the sample so
    assets with different price scales can be compared visually.
    """

    os.makedirs(FIGURES_DIR, exist_ok=True)

    asset_columns = [
        "Equity",
        "Gold",
        "FixedIncome",
    ]

    normalized = (
        clean_data[asset_columns]
        / clean_data[asset_columns].iloc[0]
        * 100
    )

    fig, ax = plt.subplots(figsize=(12, 6))

    normalized.plot(
        ax=ax,
        linewidth=1.2,
    )

    ax.set_title(
        "Normalized Portfolio Asset Prices"
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("Normalized Value (Start = 100)")

    ax.grid(
        True,
        alpha=0.3,
    )

    fig.tight_layout()

    path = os.path.join(
        FIGURES_DIR,
        "normalized_prices.png",
    )

    fig.savefig(
        path,
        dpi=150,
    )

    plt.close(fig)

    print(f"Saved: {path}")


# ============================================================
# Plot Returns
# ============================================================

def plot_returns(returns):
    """
    Plot daily returns for each portfolio asset.
    """

    os.makedirs(FIGURES_DIR, exist_ok=True)

    for column in returns.columns:

        fig, ax = plt.subplots(figsize=(12, 4))

        ax.plot(
            returns.index,
            returns[column],
            linewidth=0.7,
        )

        ax.axhline(
            0,
            linewidth=0.8,
        )

        ax.set_title(
            f"{column} Daily Returns"
        )

        ax.set_xlabel("Date")
        ax.set_ylabel("Daily Return")

        ax.grid(
            True,
            alpha=0.3,
        )

        fig.tight_layout()

        filename = (
            f"{column.lower()}_returns.png"
        )

        path = os.path.join(
            FIGURES_DIR,
            filename,
        )

        fig.savefig(
            path,
            dpi=150,
        )

        plt.close(fig)

        print(f"Saved: {path}")


# ============================================================
# Plot India VIX
# ============================================================

def plot_vix(clean_data):
    """
    Plot India VIX over the full sample.
    """

    os.makedirs(FIGURES_DIR, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(
        clean_data.index,
        clean_data["VIX"],
        linewidth=1,
    )

    ax.set_title("India VIX")

    ax.set_xlabel("Date")
    ax.set_ylabel("VIX")

    ax.grid(
        True,
        alpha=0.3,
    )

    fig.tight_layout()

    path = os.path.join(
        FIGURES_DIR,
        "india_vix.png",
    )

    fig.savefig(
        path,
        dpi=150,
    )

    plt.close(fig)

    print(f"Saved: {path}")


# ============================================================
# Full Phase 1 Pipeline
# ============================================================

def build_dataset():
    """
    Execute the complete Phase 1 data pipeline.

    Returns
    -------
    clean_data : pd.DataFrame
    returns : pd.DataFrame
    """

    prices, vix = download_market_data()

    prices = correct_known_anomalies(
        prices
    )

    clean_data = clean_and_align_data(
        prices,
        vix,
    )

    returns = calculate_returns(
        clean_data
    )

    validate_data(
        clean_data,
        returns,
    )

    save_data(
        clean_data,
        returns,
    )

    plot_prices(clean_data)

    plot_returns(returns)

    plot_vix(clean_data)

    return clean_data, returns