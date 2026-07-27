import os

import cvxpy as cp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    DATA_DIR,
    FIGURES_DIR,
    RESULTS_DIR,
    ASSET_COLUMNS,
    TRADING_DAYS_PER_YEAR,
    PORTFOLIO_REBALANCE_FREQUENCY,
    PORTFOLIO_MIN_HISTORY,
    BULL_RISK_AVERSION,
    BEAR_RISK_AVERSION,
    TRANSACTION_COST_BPS,
    COVARIANCE_REGULARIZATION,
)


# ============================================================
# Asset Return Preparation
# ============================================================

def prepare_asset_returns(
    clean_data,
):
    """
    Calculate daily returns for the three investable assets.

    VIX is intentionally excluded because it is a regime feature,
    not an investable portfolio asset.
    """

    missing = [
        column
        for column in ASSET_COLUMNS
        if column not in clean_data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing portfolio assets: {missing}"
        )

    prices = clean_data[
        ASSET_COLUMNS
    ].copy()

    returns = prices.pct_change(
        fill_method=None
    )

    returns = returns.dropna()

    if returns.isna().any().any():
        raise RuntimeError(
            "Portfolio returns contain missing values."
        )

    if not np.isfinite(
        returns.to_numpy()
    ).all():
        raise RuntimeError(
            "Portfolio returns contain non-finite values."
        )

    return returns


# ============================================================
# Historical Moment Estimation
# ============================================================

def estimate_moments(
    historical_returns,
):
    """
    Estimate annualized expected returns and covariance matrix
    using historical observations only.
    """

    if len(
        historical_returns
    ) < PORTFOLIO_MIN_HISTORY:

        raise ValueError(
            "Insufficient history for portfolio optimization."
        )

    mu = (
        historical_returns.mean().to_numpy()
        * TRADING_DAYS_PER_YEAR
    )

    covariance = (
        historical_returns.cov().to_numpy()
        * TRADING_DAYS_PER_YEAR
    )

    # Numerical regularization helps ensure that the covariance
    # matrix behaves well inside the convex optimizer.

    covariance = (
        covariance
        + COVARIANCE_REGULARIZATION
        * np.eye(
            len(ASSET_COLUMNS)
        )
    )

    return (
        mu,
        covariance,
    )


# ============================================================
# Convex Portfolio Optimizer
# ============================================================

def solve_regime_portfolio(
    historical_returns,
    regime,
):
    """
    Solve the portfolio allocation for the current regime.

    Bull:
        Mean-variance optimization with lower risk aversion.

    Bear:
        Mean-variance optimization with higher risk aversion.

    Crisis:
        Minimum-variance portfolio.

    Constraints:
        long-only
        fully invested
    """

    (
        mu,
        covariance,
    ) = estimate_moments(
        historical_returns
    )

    n_assets = len(
        ASSET_COLUMNS
    )

    weights = cp.Variable(
        n_assets
    )

    portfolio_return = (
        mu @ weights
    )

    portfolio_variance = cp.quad_form(
        weights,
        covariance,
    )

    constraints = [
        cp.sum(weights) == 1,
        weights >= 0,
    ]

    if regime == "Bull":

        objective = cp.Maximize(
            portfolio_return
            - BULL_RISK_AVERSION
            * portfolio_variance
        )

    elif regime == "Bear":

        objective = cp.Maximize(
            portfolio_return
            - BEAR_RISK_AVERSION
            * portfolio_variance
        )

    elif regime == "Crisis":

        objective = cp.Minimize(
            portfolio_variance
        )

    else:

        raise ValueError(
            f"Unknown regime: {regime}"
        )

    problem = cp.Problem(
        objective,
        constraints,
    )

    problem.solve()

    if problem.status not in [
        cp.OPTIMAL,
        cp.OPTIMAL_INACCURATE,
    ]:

        raise RuntimeError(
            "Portfolio optimization failed. "
            f"Regime={regime}, "
            f"status={problem.status}"
        )

    solution = np.asarray(
        weights.value
    ).reshape(-1)

    # Clean tiny numerical violations.

    solution = np.maximum(
        solution,
        0.0,
    )

    if solution.sum() <= 0:

        raise RuntimeError(
            "Optimizer returned invalid portfolio weights."
        )

    solution = (
        solution
        / solution.sum()
    )

    return pd.Series(
        solution,
        index=ASSET_COLUMNS,
        dtype=float,
    )


# ============================================================
# Build Walk-Forward Portfolio Weights
# ============================================================

def build_dynamic_weights(
    asset_returns,
    walkforward_regimes,
):
    """
    Generate regime-dependent portfolio weights without using
    future returns.

    At decision date t:

        historical returns strictly before t
                    +
               regime at t
                    |
                    v
               weights w_t

    These weights are subsequently applied to returns after the
    decision date.

    Portfolio optimization is performed every
    PORTFOLIO_REBALANCE_FREQUENCY observations.
    """

    regime_series = (
        walkforward_regimes[
            "Regime"
        ].copy()
    )

    common_dates = (
        asset_returns.index.intersection(
            regime_series.index
        )
    )

    regime_series = regime_series.loc[
        common_dates
    ]

    weights_records = []

    rebalance_records = []

    current_weights = None

    last_rebalance_position = None

    print("\nBuilding regime-dependent portfolio weights...")

    print(
        f"Portfolio rebalance frequency: "
        f"{PORTFOLIO_REBALANCE_FREQUENCY} observations"
    )

    for position, date in enumerate(
        common_dates
    ):

        regime = regime_series.loc[
            date
        ]

        should_rebalance = (
            current_weights is None
            or (
                position
                - last_rebalance_position
                >= PORTFOLIO_REBALANCE_FREQUENCY
            )
        )

        if should_rebalance:

            # Strictly historical returns.
            #
            # asset_returns.index < date ensures the current day's
            # return cannot enter moment estimation.

            historical_returns = (
                asset_returns.loc[
                    asset_returns.index < date,
                    ASSET_COLUMNS,
                ]
            )

            if len(
                historical_returns
            ) < PORTFOLIO_MIN_HISTORY:

                continue

            current_weights = (
                solve_regime_portfolio(
                    historical_returns,
                    regime,
                )
            )

            last_rebalance_position = (
                position
            )

            rebalance_records.append(
                {
                    "Date": date,
                    "Regime": regime,
                    "HistoryStart": historical_returns.index[0],
                    "HistoryEnd": historical_returns.index[-1],
                    "HistoryObservations": len(
                        historical_returns
                    ),
                    "Equity": current_weights["Equity"],
                    "Gold": current_weights["Gold"],
                    "FixedIncome": current_weights["FixedIncome"],
                }
            )

        if current_weights is not None:

            weights_records.append(
                {
                    "Date": date,
                    "Regime": regime,
                    "Equity": current_weights["Equity"],
                    "Gold": current_weights["Gold"],
                    "FixedIncome": current_weights["FixedIncome"],
                }
            )

    weights = pd.DataFrame(
        weights_records
    ).set_index("Date")

    rebalances = pd.DataFrame(
        rebalance_records
    )

    return (
        weights,
        rebalances,
    )


# ============================================================
# Dynamic Strategy Backtest
# ============================================================

def backtest_dynamic_strategy(
    asset_returns,
    weights,
):
    """
    Backtest the dynamic portfolio with a one-observation execution
    lag.

    weights[t] are based on information available through date t.

    Therefore:

        weights[t] -> returns[t + 1]

    This prevents the current return from being earned using a
    regime identified from that same return.
    """

    returns = asset_returns.loc[
        weights.index,
        ASSET_COLUMNS,
    ]

    execution_weights = (
        weights[
            ASSET_COLUMNS
        ]
        .shift(1)
    )

    valid = (
        execution_weights
        .notna()
        .all(axis=1)
    )

    execution_weights = (
        execution_weights.loc[
            valid
        ]
    )

    returns = returns.loc[
        execution_weights.index
    ]

    gross_returns = (
        execution_weights
        * returns
    ).sum(axis=1)

    # --------------------------------------------------------
    # Turnover
    # --------------------------------------------------------

    turnover = (
        execution_weights
        .diff()
        .abs()
        .sum(axis=1)
    )

    turnover.iloc[0] = 0.0

    transaction_cost_rate = (
        TRANSACTION_COST_BPS
        / 10000.0
    )

    transaction_cost = (
        turnover
        * transaction_cost_rate
    )

    net_returns = (
        gross_returns
        - transaction_cost
    )

    results = pd.DataFrame(
        {
            "GrossReturn": gross_returns,
            "Turnover": turnover,
            "TransactionCost": transaction_cost,
            "NetReturn": net_returns,
        }
    )

    return (
        results,
        execution_weights,
    )


# ============================================================
# Benchmark Construction
# ============================================================

def build_benchmarks(
    asset_returns,
    strategy_index,
):
    """
    Construct two static benchmark portfolios.

    60/40:
        60% Equity
        0% Gold
        40% FixedIncome

    Equal Weight:
        1/3 in each asset.

    These are static buy-and-hold target mixes for the baseline
    comparison and therefore do not use regime information.
    """

    returns = asset_returns.loc[
        strategy_index,
        ASSET_COLUMNS,
    ]

    weights_6040 = np.array(
        [
            0.60,
            0.00,
            0.40,
        ]
    )

    weights_equal = np.array(
        [
            1.0 / 3.0,
            1.0 / 3.0,
            1.0 / 3.0,
        ]
    )

    benchmark_6040 = pd.Series(
        returns.to_numpy()
        @ weights_6040,
        index=returns.index,
        name="Static_60_40",
    )

    benchmark_equal = pd.Series(
        returns.to_numpy()
        @ weights_equal,
        index=returns.index,
        name="EqualWeight",
    )

    return pd.DataFrame(
        {
            "Static_60_40": benchmark_6040,
            "EqualWeight": benchmark_equal,
        }
    )


# ============================================================
# Performance Metrics
# ============================================================

def calculate_performance_metrics(
    returns,
):
    """
    Calculate annualized performance and risk metrics.

    Assumes zero risk-free rate for the baseline Sharpe/Sortino
    calculations. This assumption should be documented in README.
    """

    returns = returns.dropna()

    if returns.empty:
        raise ValueError(
            "Cannot calculate metrics from empty return series."
        )

    annual_return = (
        (1.0 + returns).prod()
        ** (
            TRADING_DAYS_PER_YEAR
            / len(returns)
        )
        - 1.0
    )

    annual_volatility = (
        returns.std(ddof=1)
        * np.sqrt(
            TRADING_DAYS_PER_YEAR
        )
    )

    if annual_volatility > 0:

        sharpe = (
            returns.mean()
            / returns.std(ddof=1)
            * np.sqrt(
                TRADING_DAYS_PER_YEAR
            )
        )

    else:

        sharpe = np.nan

    downside_returns = returns[
        returns < 0
    ]

    if (
        len(downside_returns) > 1
        and downside_returns.std(ddof=1) > 0
    ):

        sortino = (
            returns.mean()
            / downside_returns.std(ddof=1)
            * np.sqrt(
                TRADING_DAYS_PER_YEAR
            )
        )

    else:

        sortino = np.nan

    equity_curve = (
        1.0 + returns
    ).cumprod()

    running_peak = (
        equity_curve.cummax()
    )

    drawdown = (
        equity_curve
        / running_peak
        - 1.0
    )

    max_drawdown = (
        drawdown.min()
    )

    if max_drawdown < 0:

        calmar = (
            annual_return
            / abs(max_drawdown)
        )

    else:

        calmar = np.nan

    return {
        "AnnualReturn": annual_return,
        "AnnualVolatility": annual_volatility,
        "Sharpe": sharpe,
        "Sortino": sortino,
        "MaxDrawdown": max_drawdown,
        "Calmar": calmar,
    }


# ============================================================
# Performance Summary
# ============================================================

def build_performance_summary(
    strategy_results,
    benchmarks,
):
    """
    Compare gross strategy, net strategy, static 60/40 and
    equal-weight portfolios.
    """

    series = {
        "Dynamic_Gross": (
            strategy_results[
                "GrossReturn"
            ]
        ),
        "Dynamic_Net": (
            strategy_results[
                "NetReturn"
            ]
        ),
        "Static_60_40": (
            benchmarks[
                "Static_60_40"
            ]
        ),
        "EqualWeight": (
            benchmarks[
                "EqualWeight"
            ]
        ),
    }

    rows = []

    for name, return_series in series.items():

        metrics = (
            calculate_performance_metrics(
                return_series
            )
        )

        metrics["Strategy"] = name

        if name.startswith(
            "Dynamic"
        ):

            metrics["Turnover"] = (
                strategy_results[
                    "Turnover"
                ].sum()
            )

        else:

            metrics["Turnover"] = 0.0

        rows.append(
            metrics
        )

    summary = pd.DataFrame(
        rows
    ).set_index("Strategy")

    return summary


# ============================================================
# Equity Curves
# ============================================================

def plot_equity_curves(
    strategy_results,
    benchmarks,
):
    """
    Plot cumulative wealth for the dynamic strategy and benchmarks.
    """

    os.makedirs(
        FIGURES_DIR,
        exist_ok=True,
    )

    curves = pd.DataFrame(
        {
            "Dynamic Gross": (
                1.0
                + strategy_results[
                    "GrossReturn"
                ]
            ).cumprod(),
            "Dynamic Net": (
                1.0
                + strategy_results[
                    "NetReturn"
                ]
            ).cumprod(),
            "Static 60/40": (
                1.0
                + benchmarks[
                    "Static_60_40"
                ]
            ).cumprod(),
            "Equal Weight": (
                1.0
                + benchmarks[
                    "EqualWeight"
                ]
            ).cumprod(),
        }
    )

    fig, ax = plt.subplots(
        figsize=(15, 7)
    )

    for column in curves.columns:

        ax.plot(
            curves.index,
            curves[column],
            label=column,
            linewidth=1.4,
        )

    ax.set_title(
        "Portfolio Equity Curves"
    )

    ax.set_xlabel("Date")
    ax.set_ylabel(
        "Growth of 1 Unit of Capital"
    )

    ax.grid(
        True,
        alpha=0.25,
    )

    ax.legend()

    fig.tight_layout()

    path = os.path.join(
        FIGURES_DIR,
        "portfolio_equity_curves.png",
    )

    fig.savefig(
        path,
        dpi=150,
    )

    plt.close(fig)

    print(
        f"Saved: {path}"
    )


# ============================================================
# Portfolio Weight Plot
# ============================================================

def plot_portfolio_weights(
    execution_weights,
):
    """
    Plot portfolio weights through time.
    """

    os.makedirs(
        FIGURES_DIR,
        exist_ok=True,
    )

    fig, ax = plt.subplots(
        figsize=(15, 7)
    )

    execution_weights.plot(
        ax=ax
    )

    ax.set_title(
        "Dynamic Portfolio Weights"
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("Portfolio Weight")

    ax.set_ylim(
        -0.02,
        1.02,
    )

    ax.grid(
        True,
        alpha=0.25,
    )

    fig.tight_layout()

    path = os.path.join(
        FIGURES_DIR,
        "portfolio_weights.png",
    )

    fig.savefig(
        path,
        dpi=150,
    )

    plt.close(fig)

    print(
        f"Saved: {path}"
    )


# ============================================================
# Save Portfolio Results
# ============================================================

def save_portfolio_results(
    weights,
    rebalances,
    strategy_results,
    benchmarks,
    performance_summary,
):
    """
    Save Phase 5 outputs.
    """

    os.makedirs(
        DATA_DIR,
        exist_ok=True,
    )

    os.makedirs(
        RESULTS_DIR,
        exist_ok=True,
    )

    weights.to_csv(
        os.path.join(
            DATA_DIR,
            "portfolio_weights.csv",
        )
    )

    rebalances.to_csv(
        os.path.join(
            RESULTS_DIR,
            "portfolio_rebalances.csv",
        ),
        index=False,
    )

    strategy_results.to_csv(
        os.path.join(
            RESULTS_DIR,
            "strategy_returns.csv",
        )
    )

    benchmarks.to_csv(
        os.path.join(
            RESULTS_DIR,
            "benchmark_returns.csv",
        )
    )

    performance_summary.to_csv(
        os.path.join(
            RESULTS_DIR,
            "performance_summary.csv",
        )
    )

    print("\nSaved portfolio results:")
    print("  data/portfolio_weights.csv")
    print("  results/portfolio_rebalances.csv")
    print("  results/strategy_returns.csv")
    print("  results/benchmark_returns.csv")
    print("  results/performance_summary.csv")


# ============================================================
# Validation
# ============================================================

def validate_portfolio_pipeline(
    weights,
    rebalances,
    strategy_results,
):
    """
    Check the most important portfolio constraints and causal
    properties.
    """

    print("\n" + "=" * 60)
    print("PORTFOLIO VALIDATION")
    print("=" * 60)

    weight_sums = (
        weights[
            ASSET_COLUMNS
        ].sum(axis=1)
    )

    max_sum_error = (
        weight_sums - 1.0
    ).abs().max()

    minimum_weight = (
        weights[
            ASSET_COLUMNS
        ].min().min()
    )

    print(
        f"\nMaximum weight-sum error: "
        f"{max_sum_error:.10f}"
    )

    print(
        f"Minimum portfolio weight: "
        f"{minimum_weight:.10f}"
    )

    if max_sum_error > 1e-6:

        raise RuntimeError(
            "Portfolio weights do not sum to one."
        )

    if minimum_weight < -1e-8:

        raise RuntimeError(
            "Negative portfolio weight detected."
        )

    rebalance_dates = pd.to_datetime(
        rebalances["Date"]
    )

    history_end = pd.to_datetime(
        rebalances["HistoryEnd"]
    )

    invalid = (
        history_end >= rebalance_dates
    )

    if invalid.any():

        raise RuntimeError(
            "Lookahead detected in portfolio moment estimation."
        )

    print(
        "Portfolio leakage check: PASS "
        "(historical returns end before each rebalance date)"
    )

    print(
        f"\nNumber of portfolio observations: "
        f"{len(weights)}"
    )

    print(
        f"Number of portfolio optimizations: "
        f"{len(rebalances)}"
    )

    print(
        f"Total turnover: "
        f"{strategy_results['Turnover'].sum():.4f}"
    )

    print(
        f"Total transaction cost drag: "
        f"{strategy_results['TransactionCost'].sum():.6f}"
    )


# ============================================================
# Complete Phase 5 Pipeline
# ============================================================

def build_portfolio_backtest(
    clean_data,
    walkforward_regimes,
):
    """
    Execute regime-dependent optimization and portfolio backtest.
    """

    print("\nPreparing portfolio returns...")

    asset_returns = (
        prepare_asset_returns(
            clean_data
        )
    )

    (
        weights,
        rebalances,
    ) = build_dynamic_weights(
        asset_returns,
        walkforward_regimes,
    )

    (
        strategy_results,
        execution_weights,
    ) = backtest_dynamic_strategy(
        asset_returns,
        weights,
    )

    benchmarks = build_benchmarks(
        asset_returns,
        strategy_results.index,
    )

    performance_summary = (
        build_performance_summary(
            strategy_results,
            benchmarks,
        )
    )

    validate_portfolio_pipeline(
        weights,
        rebalances,
        strategy_results,
    )

    print("\n" + "=" * 60)
    print("PERFORMANCE SUMMARY")
    print("=" * 60)

    print(
        performance_summary.round(4)
    )

    save_portfolio_results(
        weights,
        rebalances,
        strategy_results,
        benchmarks,
        performance_summary,
    )

    plot_equity_curves(
        strategy_results,
        benchmarks,
    )

    plot_portfolio_weights(
        execution_weights,
    )

    return (
        asset_returns,
        weights,
        rebalances,
        strategy_results,
        benchmarks,
        performance_summary,
    )
