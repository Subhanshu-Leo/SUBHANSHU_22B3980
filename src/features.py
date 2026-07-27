import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    DATA_DIR,
    FIGURES_DIR,
    MOMENTUM_WINDOWS,
    VOLATILITY_WINDOWS,
    TRADING_DAYS_PER_YEAR,
)


# ============================================================
# Feature Construction
# ============================================================

def build_features(clean_data):
    """
    Construct market-regime features from NIFTY 50 and India VIX.

    Features
    --------
    EquityReturn
        One-period NIFTY return.

    Momentum_5
        NIFTY return over 5 observations.

    Momentum_21
        NIFTY return over 21 observations.

    Momentum_63
        NIFTY return over 63 observations.

    Volatility_21
        Annualized rolling standard deviation of NIFTY daily
        returns over 21 observations.

    Volatility_63
        Annualized rolling standard deviation of NIFTY daily
        returns over 63 observations.

    VIX
        India VIX level.

    Notes
    -----
    No feature scaling is performed here.

    Scaling will be performed later inside each HMM training
    window to prevent lookahead bias.
    """

    print("\nBuilding regime features...")

    features = pd.DataFrame(
        index=clean_data.index
    )

    equity_price = clean_data["Equity"]

    equity_return = equity_price.pct_change(
        fill_method=None
    )

    features["EquityReturn"] = equity_return

    # --------------------------------------------------------
    # Momentum Features
    # --------------------------------------------------------

    for window in MOMENTUM_WINDOWS:

        column_name = f"Momentum_{window}"

        features[column_name] = (
            equity_price
            / equity_price.shift(window)
            - 1.0
        )

    # --------------------------------------------------------
    # Volatility Features
    # --------------------------------------------------------

    for window in VOLATILITY_WINDOWS:

        column_name = f"Volatility_{window}"

        features[column_name] = (
            equity_return
            .rolling(window=window)
            .std()
            * np.sqrt(TRADING_DAYS_PER_YEAR)
        )

    # --------------------------------------------------------
    # India VIX
    # --------------------------------------------------------

    features["VIX"] = clean_data["VIX"]

    rows_before = len(features)

    features = features.dropna().copy()

    rows_after = len(features)

    print(f"Rows before feature warm-up removal: {rows_before}")
    print(f"Rows after feature warm-up removal:  {rows_after}")
    print(f"Rows removed:                        {rows_before - rows_after}")

    return features


# ============================================================
# Feature Validation
# ============================================================

def validate_features(features):
    """
    Print diagnostics for the feature matrix.
    """

    print("\n" + "=" * 60)
    print("FEATURE SUMMARY")
    print("=" * 60)

    print(f"\nObservations: {len(features)}")

    print(
        "Date range: "
        f"{features.index.min().date()} -> "
        f"{features.index.max().date()}"
    )

    print("\nFeature columns:")

    for column in features.columns:
        print(f"  {column}")

    print("\nMissing values:")
    print(features.isna().sum())

    print("\nSummary statistics:")
    print(features.describe().T)

    print("\nFeature correlation matrix:")
    print(features.corr().round(3))

    print("\nLargest VIX observations:")
    print(
        features["VIX"]
        .nlargest(10)
    )

    print("\nLargest 21-observation volatility values:")
    print(
        features["Volatility_21"]
        .nlargest(10)
    )

    print("\nMost negative 21-observation momentum values:")
    print(
        features["Momentum_21"]
        .nsmallest(10)
    )

    if features.isna().any().any():
        raise RuntimeError(
            "Feature matrix contains missing values."
        )

    if not np.isfinite(features.to_numpy()).all():
        raise RuntimeError(
            "Feature matrix contains infinite values."
        )


# ============================================================
# Stress-Period Inspection
# ============================================================

def inspect_stress_periods(features):
    """
    Print feature behavior around selected market-stress periods.

    The purpose is exploratory validation only. These dates are
    NOT used as labels for the HMM.
    """

    print("\n" + "=" * 60)
    print("STRESS-PERIOD FEATURE CHECK")
    print("=" * 60)

    periods = {
        "COVID_2020": (
            "2020-02-01",
            "2020-05-31",
        ),
        "STRESS_2022": (
            "2022-01-01",
            "2022-06-30",
        ),
    }

    columns = [
        "EquityReturn",
        "Momentum_21",
        "Momentum_63",
        "Volatility_21",
        "Volatility_63",
        "VIX",
    ]

    for name, (start, end) in periods.items():

        period_data = features.loc[
            start:end,
            columns,
        ]

        print("\n" + "-" * 60)
        print(name)
        print("-" * 60)

        if period_data.empty:

            print("No observations found.")

            continue

        print(
            f"Observations: {len(period_data)}"
        )

        print("\nMean:")
        print(
            period_data
            .mean()
            .round(4)
        )

        print("\nMinimum:")
        print(
            period_data
            .min()
            .round(4)
        )

        print("\nMaximum:")
        print(
            period_data
            .max()
            .round(4)
        )


# ============================================================
# Save Features
# ============================================================

def save_features(features):
    """
    Save the unscaled feature matrix.

    The saved features are intentionally unscaled because scaling
    must later be fitted using training data only during
    walk-forward validation.
    """

    os.makedirs(
        DATA_DIR,
        exist_ok=True,
    )

    path = os.path.join(
        DATA_DIR,
        "features.csv",
    )

    features.to_csv(path)

    print(f"\nSaved feature matrix: {path}")


# ============================================================
# Full-Sample Feature Plot
# ============================================================

def plot_features(features):
    """
    Generate exploratory plots of the regime features.

    These plots are for visual inspection only.
    """

    os.makedirs(
        FIGURES_DIR,
        exist_ok=True,
    )

    columns = [
        "Momentum_5",
        "Momentum_21",
        "Momentum_63",
        "Volatility_21",
        "Volatility_63",
        "VIX",
    ]

    for column in columns:

        fig, ax = plt.subplots(
            figsize=(12, 4)
        )

        ax.plot(
            features.index,
            features[column],
            linewidth=0.8,
        )

        if column.startswith("Momentum"):

            ax.axhline(
                0,
                linewidth=0.8,
            )

        ax.set_title(column)

        ax.set_xlabel("Date")
        ax.set_ylabel(column)

        ax.grid(
            True,
            alpha=0.3,
        )

        fig.tight_layout()

        filename = (
            f"feature_{column.lower()}.png"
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
# Stress-Period Plots
# ============================================================

def plot_stress_period(
    clean_data,
    features,
    start,
    end,
    name,
):
    """
    Plot NIFTY price, momentum, volatility and VIX for a selected
    stress period.

    Separate figures are used so each signal remains readable.
    """

    os.makedirs(
        FIGURES_DIR,
        exist_ok=True,
    )

    market_period = clean_data.loc[
        start:end
    ]

    feature_period = features.loc[
        start:end
    ]

    # --------------------------------------------------------
    # NIFTY Price
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(12, 4)
    )

    ax.plot(
        market_period.index,
        market_period["Equity"],
        linewidth=1.2,
    )

    ax.set_title(
        f"NIFTY 50 - {name}"
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("NIFTY 50")

    ax.grid(
        True,
        alpha=0.3,
    )

    fig.tight_layout()

    path = os.path.join(
        FIGURES_DIR,
        f"{name.lower()}_equity.png",
    )

    fig.savefig(
        path,
        dpi=150,
    )

    plt.close(fig)

    print(f"Saved: {path}")

    # --------------------------------------------------------
    # 21-Observation Momentum
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(12, 4)
    )

    ax.plot(
        feature_period.index,
        feature_period["Momentum_21"],
        linewidth=1.2,
    )

    ax.axhline(
        0,
        linewidth=0.8,
    )

    ax.set_title(
        f"21-Observation NIFTY Momentum - {name}"
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("Momentum")

    ax.grid(
        True,
        alpha=0.3,
    )

    fig.tight_layout()

    path = os.path.join(
        FIGURES_DIR,
        f"{name.lower()}_momentum21.png",
    )

    fig.savefig(
        path,
        dpi=150,
    )

    plt.close(fig)

    print(f"Saved: {path}")

    # --------------------------------------------------------
    # 21-Observation Volatility
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(12, 4)
    )

    ax.plot(
        feature_period.index,
        feature_period["Volatility_21"],
        linewidth=1.2,
    )

    ax.set_title(
        f"21-Observation Annualized Volatility - {name}"
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("Annualized Volatility")

    ax.grid(
        True,
        alpha=0.3,
    )

    fig.tight_layout()

    path = os.path.join(
        FIGURES_DIR,
        f"{name.lower()}_volatility21.png",
    )

    fig.savefig(
        path,
        dpi=150,
    )

    plt.close(fig)

    print(f"Saved: {path}")

    # --------------------------------------------------------
    # India VIX
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(12, 4)
    )

    ax.plot(
        feature_period.index,
        feature_period["VIX"],
        linewidth=1.2,
    )

    ax.set_title(
        f"India VIX - {name}"
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("VIX")

    ax.grid(
        True,
        alpha=0.3,
    )

    fig.tight_layout()

    path = os.path.join(
        FIGURES_DIR,
        f"{name.lower()}_vix.png",
    )

    fig.savefig(
        path,
        dpi=150,
    )

    plt.close(fig)

    print(f"Saved: {path}")


# ============================================================
# Phase 2 Pipeline
# ============================================================

def build_feature_dataset(clean_data):
    """
    Execute the complete Phase 2 feature-engineering pipeline.

    Returns
    -------
    features : pd.DataFrame
        Unscaled HMM feature matrix.
    """

    features = build_features(
        clean_data
    )

    validate_features(
        features
    )

    inspect_stress_periods(
        features
    )

    save_features(
        features
    )

    plot_features(
        features
    )

    print("\nGenerating 2020 stress-period plots...")

    plot_stress_period(
        clean_data=clean_data,
        features=features,
        start="2020-02-01",
        end="2020-05-31",
        name="COVID_2020",
    )

    print("\nGenerating 2022 stress-period plots...")

    plot_stress_period(
        clean_data=clean_data,
        features=features,
        start="2022-01-01",
        end="2022-06-30",
        name="STRESS_2022",
    )

    return features
