import os

import cvxpy as cp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    FIGURES_DIR,
    RESULTS_DIR,
    ASSET_COLUMNS,
    TRADING_DAYS_PER_YEAR,
    PORTFOLIO_MIN_HISTORY,
    BULL_RISK_AVERSION,
    BEAR_RISK_AVERSION,
    COVARIANCE_REGULARIZATION,
)

from src.portfolio import (
    estimate_moments,
    calculate_performance_metrics,
)


# ============================================================
# Constants
# ============================================================

BASELINE_FREQUENCY = 21
BASELINE_COST_BPS = 5.0

REBALANCE_FREQUENCIES = [
    10,
    21,
    42,
    63,
]

TRANSACTION_COST_LEVELS = [
    0.0,
    5.0,
    10.0,
    20.0,
]


# ============================================================
# Utilities
# ============================================================

def ensure_output_directories():

    os.makedirs(
        RESULTS_DIR,
        exist_ok=True,
    )

    os.makedirs(
        FIGURES_DIR,
        exist_ok=True,
    )


def clean_solution(
    solution,
):
    """
    Clean small numerical violations and normalize weights.
    """

    solution = np.asarray(
        solution
    ).reshape(-1)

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
# Parameterized Regime Optimizer
# ============================================================

def solve_parameterized_regime_portfolio(
    historical_returns,
    regime,
):
    """
    Same optimization logic as Phase 5.

    Bull:
        mean-variance with BULL_RISK_AVERSION

    Bear:
        mean-variance with BEAR_RISK_AVERSION

    Crisis:
        minimum variance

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

    portfolio_variance = (
        cp.quad_form(
            weights,
            covariance,
        )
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
            "Robustness portfolio optimization failed. "
            f"Regime={regime}, "
            f"status={problem.status}"
        )

    return clean_solution(
        weights.value
    )


# ============================================================
# Regime-Agnostic Control
# ============================================================

def solve_regime_agnostic_portfolio(
    historical_returns,
):
    """
    Mean-variance optimizer that deliberately ignores HMM regimes.

    We choose a fixed risk-aversion parameter equal to the geometric
    mean of the Bull and Bear risk-aversion parameters.

    This avoids privileging either Bull or Bear while keeping the
    optimization framework comparable with the baseline.

        lambda_control = sqrt(lambda_bull * lambda_bear)

    The optimizer receives exactly the same historical returns as
    the regime-aware strategy.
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

    portfolio_variance = (
        cp.quad_form(
            weights,
            covariance,
        )
    )

    control_risk_aversion = np.sqrt(
        BULL_RISK_AVERSION
        * BEAR_RISK_AVERSION
    )

    objective = cp.Maximize(
        portfolio_return
        - control_risk_aversion
        * portfolio_variance
    )

    constraints = [
        cp.sum(weights) == 1,
        weights >= 0,
    ]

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
            "Regime-agnostic optimization failed. "
            f"status={problem.status}"
        )

    return clean_solution(
        weights.value
    )


# ============================================================
# Generalized Weight Builder
# ============================================================

def build_experiment_weights(
    asset_returns,
    walkforward_regimes,
    rebalance_frequency,
    regime_aware=True,
    rebalance_on_regime_change=False,
):
    """
    Generalized version of the Phase 5 portfolio builder.

    At decision date t:

        historical returns strictly before t
        +
        regime at t, if regime_aware=True

    determine weights w_t.

    Rebalancing occurs when:

        1. no portfolio exists yet;
        2. rebalance_frequency observations have elapsed; or
        3. optionally, the detected regime has changed.

    The weights are later shifted by one observation before returns
    are earned, preserving causality.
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

    regime_series = (
        regime_series.loc[
            common_dates
        ]
    )

    weights_records = []
    rebalance_records = []

    current_weights = None
    last_rebalance_position = None
    last_decision_regime = None

    for position, date in enumerate(
        common_dates
    ):

        regime = regime_series.loc[
            date
        ]

        periodic_rebalance = False

        if (
            current_weights is not None
            and last_rebalance_position is not None
        ):

            periodic_rebalance = (
                position
                - last_rebalance_position
                >= rebalance_frequency
            )

        regime_change_rebalance = False

        if (
            rebalance_on_regime_change
            and current_weights is not None
            and last_decision_regime is not None
        ):

            regime_change_rebalance = (
                regime
                != last_decision_regime
            )

        should_rebalance = (
            current_weights is None
            or periodic_rebalance
            or regime_change_rebalance
        )

        if should_rebalance:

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

            if regime_aware:

                current_weights = (
                    solve_parameterized_regime_portfolio(
                        historical_returns,
                        regime,
                    )
                )

            else:

                current_weights = (
                    solve_regime_agnostic_portfolio(
                        historical_returns
                    )
                )

            last_rebalance_position = (
                position
            )

            last_decision_regime = (
                regime
            )

            reason = []

            if len(
                rebalance_records
            ) == 0:

                reason.append(
                    "Initial"
                )

            else:

                if periodic_rebalance:
                    reason.append(
                        "Periodic"
                    )

                if regime_change_rebalance:
                    reason.append(
                        "RegimeChange"
                    )

            if not reason:

                reason.append(
                    "Initial"
                )

            rebalance_records.append(
                {
                    "Date": date,
                    "Regime": regime,
                    "Reason": "+".join(
                        reason
                    ),
                    "HistoryStart": (
                        historical_returns.index[0]
                    ),
                    "HistoryEnd": (
                        historical_returns.index[-1]
                    ),
                    "HistoryObservations": len(
                        historical_returns
                    ),
                    "Equity": (
                        current_weights[
                            "Equity"
                        ]
                    ),
                    "Gold": (
                        current_weights[
                            "Gold"
                        ]
                    ),
                    "FixedIncome": (
                        current_weights[
                            "FixedIncome"
                        ]
                    ),
                }
            )

        if current_weights is not None:

            weights_records.append(
                {
                    "Date": date,
                    "Regime": regime,
                    "Equity": (
                        current_weights[
                            "Equity"
                        ]
                    ),
                    "Gold": (
                        current_weights[
                            "Gold"
                        ]
                    ),
                    "FixedIncome": (
                        current_weights[
                            "FixedIncome"
                        ]
                    ),
                }
            )

    weights = pd.DataFrame(
        weights_records
    )

    if weights.empty:

        raise RuntimeError(
            "Experiment produced no portfolio weights."
        )

    weights = weights.set_index(
        "Date"
    )

    rebalances = pd.DataFrame(
        rebalance_records
    )

    return (
        weights,
        rebalances,
    )


# ============================================================
# Generalized Backtest
# ============================================================

def backtest_experiment(
    asset_returns,
    weights,
    transaction_cost_bps,
):
    """
    Backtest an experiment with the same one-observation execution
    lag as Phase 5.

        weights[t] -> returns[t + 1]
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
    ).sum(
        axis=1
    )

    turnover = (
        execution_weights
        .diff()
        .abs()
        .sum(axis=1)
    )

    if len(turnover) > 0:

        turnover.iloc[0] = 0.0

    transaction_cost_rate = (
        transaction_cost_bps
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
# Causality Validation
# ============================================================

def validate_experiment(
    name,
    weights,
    rebalances,
    results,
):
    """
    Verify portfolio constraints and absence of lookahead.
    """

    if weights.empty:

        raise RuntimeError(
            f"{name}: empty weight table."
        )

    if rebalances.empty:

        raise RuntimeError(
            f"{name}: no rebalances."
        )

    if results.empty:

        raise RuntimeError(
            f"{name}: empty return series."
        )

    weight_sums = (
        weights[
            ASSET_COLUMNS
        ].sum(axis=1)
    )

    max_sum_error = (
        weight_sums
        - 1.0
    ).abs().max()

    minimum_weight = (
        weights[
            ASSET_COLUMNS
        ].min().min()
    )

    if max_sum_error > 1e-6:

        raise RuntimeError(
            f"{name}: weights do not sum to one."
        )

    if minimum_weight < -1e-8:

        raise RuntimeError(
            f"{name}: negative weight detected."
        )

    rebalance_dates = pd.to_datetime(
        rebalances[
            "Date"
        ]
    )

    history_end = pd.to_datetime(
        rebalances[
            "HistoryEnd"
        ]
    )

    if (
        history_end
        >= rebalance_dates
    ).any():

        raise RuntimeError(
            f"{name}: lookahead detected."
        )


# ============================================================
# Run One Experiment
# ============================================================

def run_single_experiment(
    name,
    asset_returns,
    walkforward_regimes,
    rebalance_frequency=BASELINE_FREQUENCY,
    transaction_cost_bps=BASELINE_COST_BPS,
    regime_aware=True,
    rebalance_on_regime_change=False,
):
    """
    Run one complete robustness experiment.
    """

    (
        weights,
        rebalances,
    ) = build_experiment_weights(
        asset_returns=asset_returns,
        walkforward_regimes=walkforward_regimes,
        rebalance_frequency=rebalance_frequency,
        regime_aware=regime_aware,
        rebalance_on_regime_change=(
            rebalance_on_regime_change
        ),
    )

    (
        results,
        execution_weights,
    ) = backtest_experiment(
        asset_returns=asset_returns,
        weights=weights,
        transaction_cost_bps=(
            transaction_cost_bps
        ),
    )

    validate_experiment(
        name,
        weights,
        rebalances,
        results,
    )

    metrics = (
        calculate_performance_metrics(
            results[
                "NetReturn"
            ]
        )
    )

    metrics.update(
        {
            "Experiment": name,
            "RebalanceFrequency": (
                rebalance_frequency
            ),
            "TransactionCostBPS": (
                transaction_cost_bps
            ),
            "RegimeAware": (
                regime_aware
            ),
            "RegimeChangeRebalance": (
                rebalance_on_regime_change
            ),
            "Observations": len(
                results
            ),
            "Rebalances": len(
                rebalances
            ),
            "Turnover": (
                results[
                    "Turnover"
                ].sum()
            ),
            "TransactionCostDrag": (
                results[
                    "TransactionCost"
                ].sum()
            ),
            "CumulativeReturn": (
                (
                    1.0
                    + results[
                        "NetReturn"
                    ]
                ).prod()
                - 1.0
            ),
        }
    )

    return {
        "name": name,
        "weights": weights,
        "execution_weights": (
            execution_weights
        ),
        "rebalances": rebalances,
        "results": results,
        "metrics": metrics,
    }


# ============================================================
# Baseline Verification
# ============================================================

def compare_with_phase5_baseline(
    experiment,
    phase5_strategy_results,
):
    """
    Confirm that our generalized Phase 6B engine reproduces the
    existing Phase 5 baseline when given the baseline parameters.
    """

    experiment_returns = (
        experiment[
            "results"
        ][
            "NetReturn"
        ]
    )

    original_returns = (
        phase5_strategy_results[
            "NetReturn"
        ]
    )

    common_dates = (
        experiment_returns.index.intersection(
            original_returns.index
        )
    )

    difference = (
        experiment_returns.loc[
            common_dates
        ]
        - original_returns.loc[
            common_dates
        ]
    ).abs()

    if difference.empty:

        raise RuntimeError(
            "Could not compare Phase 6B baseline "
            "with Phase 5."
        )

    max_difference = (
        difference.max()
    )

    return max_difference


# ============================================================
# Experiment Definitions
# ============================================================

def build_experiment_definitions():
    """
    Define Phase 6B experiments.

    Note:
    Baseline_21d_5bps is included explicitly so that every other
    experiment has a common reference point.
    """

    experiments = [
        {
            "name": "Baseline_21d_5bps",
            "rebalance_frequency": 21,
            "transaction_cost_bps": 5.0,
            "regime_aware": True,
            "rebalance_on_regime_change": False,
        },

        {
            "name": "NoRegime_21d_5bps",
            "rebalance_frequency": 21,
            "transaction_cost_bps": 5.0,
            "regime_aware": False,
            "rebalance_on_regime_change": False,
        },

        {
            "name": "Periodic_10d",
            "rebalance_frequency": 10,
            "transaction_cost_bps": 5.0,
            "regime_aware": True,
            "rebalance_on_regime_change": False,
        },

        {
            "name": "Periodic_42d",
            "rebalance_frequency": 42,
            "transaction_cost_bps": 5.0,
            "regime_aware": True,
            "rebalance_on_regime_change": False,
        },

        {
            "name": "Periodic_63d",
            "rebalance_frequency": 63,
            "transaction_cost_bps": 5.0,
            "regime_aware": True,
            "rebalance_on_regime_change": False,
        },

        {
            "name": "Periodic21_RegimeChange",
            "rebalance_frequency": 21,
            "transaction_cost_bps": 5.0,
            "regime_aware": True,
            "rebalance_on_regime_change": True,
        },

        {
            "name": "TC_0bps",
            "rebalance_frequency": 21,
            "transaction_cost_bps": 0.0,
            "regime_aware": True,
            "rebalance_on_regime_change": False,
        },

        {
            "name": "TC_10bps",
            "rebalance_frequency": 21,
            "transaction_cost_bps": 10.0,
            "regime_aware": True,
            "rebalance_on_regime_change": False,
        },

        {
            "name": "TC_20bps",
            "rebalance_frequency": 21,
            "transaction_cost_bps": 20.0,
            "regime_aware": True,
            "rebalance_on_regime_change": False,
        },
    ]

    return experiments


# ============================================================
# Fair Common-Sample Comparison
# ============================================================

def build_common_sample_summary(
    experiment_outputs,
):
    """
    Recalculate metrics on the intersection of dates available to
    every experiment.

    This ensures differences are not caused by slightly different
    sample start dates.
    """

    common_index = None

    for output in experiment_outputs.values():

        index = (
            output[
                "results"
            ].index
        )

        if common_index is None:

            common_index = index

        else:

            common_index = (
                common_index.intersection(
                    index
                )
            )

    rows = []

    for name, output in experiment_outputs.items():

        results = (
            output[
                "results"
            ].loc[
                common_index
            ]
        )

        metrics = (
            calculate_performance_metrics(
                results[
                    "NetReturn"
                ]
            )
        )

        row = {
            "Experiment": name,
            "Observations": len(
                results
            ),
            "CumulativeReturn": (
                (
                    1.0
                    + results[
                        "NetReturn"
                    ]
                ).prod()
                - 1.0
            ),
            **metrics,
            "Turnover": (
                results[
                    "Turnover"
                ].sum()
            ),
            "TransactionCostDrag": (
                results[
                    "TransactionCost"
                ].sum()
            ),
            "Rebalances": (
                len(
                    output[
                        "rebalances"
                    ]
                )
            ),
        }

        rows.append(
            row
        )

    summary = pd.DataFrame(
        rows
    ).set_index(
        "Experiment"
    )

    return (
        summary,
        common_index,
    )


# ============================================================
# Incremental Value vs Baseline
# ============================================================

def build_incremental_summary(
    common_summary,
):
    """
    Express each experiment relative to the baseline.
    """

    baseline_name = (
        "Baseline_21d_5bps"
    )

    if baseline_name not in common_summary.index:

        raise RuntimeError(
            "Baseline missing from robustness summary."
        )

    baseline = (
        common_summary.loc[
            baseline_name
        ]
    )

    incremental = (
        common_summary.copy()
    )

    for column in [
        "CumulativeReturn",
        "AnnualReturn",
        "AnnualVolatility",
        "Sharpe",
        "Sortino",
        "MaxDrawdown",
        "Calmar",
        "Turnover",
        "TransactionCostDrag",
    ]:

        incremental[
            f"Delta_{column}"
        ] = (
            common_summary[
                column
            ]
            - baseline[
                column
            ]
        )

    return incremental


# ============================================================
# Stress-Period Robustness
# ============================================================

def build_stress_period_robustness(
    experiment_outputs,
):
    """
    Compare robustness variants during COVID 2020 and H1 2022.
    """

    periods = {
        "COVID_2020": (
            pd.Timestamp(
                "2020-02-01"
            ),
            pd.Timestamp(
                "2020-05-31"
            ),
        ),
        "STRESS_2022": (
            pd.Timestamp(
                "2022-01-01"
            ),
            pd.Timestamp(
                "2022-06-30"
            ),
        ),
    }

    rows = []

    for period_name, (
        start_date,
        end_date,
    ) in periods.items():

        for name, output in experiment_outputs.items():

            returns = (
                output[
                    "results"
                ][
                    "NetReturn"
                ]
            )

            subset = returns.loc[
                (
                    returns.index
                    >= start_date
                )
                & (
                    returns.index
                    <= end_date
                )
            ]

            if subset.empty:
                continue

            metrics = (
                calculate_performance_metrics(
                    subset
                )
            )

            rows.append(
                {
                    "Period": (
                        period_name
                    ),
                    "Experiment": (
                        name
                    ),
                    "Observations": len(
                        subset
                    ),
                    "CumulativeReturn": (
                        (
                            1.0
                            + subset
                        ).prod()
                        - 1.0
                    ),
                    **metrics,
                }
            )

    return pd.DataFrame(
        rows
    )


# ============================================================
# Regime-Change Rebalance Diagnostics
# ============================================================

def summarize_rebalance_reasons(
    experiment_outputs,
):
    """
    Count why each experiment rebalanced.
    """

    rows = []

    for name, output in experiment_outputs.items():

        rebalances = (
            output[
                "rebalances"
            ]
        )

        if (
            "Reason"
            not in rebalances.columns
        ):

            continue

        counts = (
            rebalances[
                "Reason"
            ]
            .value_counts()
        )

        for reason, count in counts.items():

            rows.append(
                {
                    "Experiment": name,
                    "Reason": reason,
                    "Count": count,
                }
            )

    return pd.DataFrame(
        rows
    )


# ============================================================
# Save Results
# ============================================================

def save_robustness_results(
    common_summary,
    incremental_summary,
    stress_summary,
    rebalance_reason_summary,
    experiment_outputs,
):
    """
    Save Phase 6B tables and individual return streams.
    """

    common_summary.to_csv(
        os.path.join(
            RESULTS_DIR,
            "robustness_summary.csv",
        )
    )

    incremental_summary.to_csv(
        os.path.join(
            RESULTS_DIR,
            "robustness_incremental.csv",
        )
    )

    stress_summary.to_csv(
        os.path.join(
            RESULTS_DIR,
            "robustness_stress_periods.csv",
        ),
        index=False,
    )

    rebalance_reason_summary.to_csv(
        os.path.join(
            RESULTS_DIR,
            "robustness_rebalance_reasons.csv",
        ),
        index=False,
    )

    combined_returns = pd.DataFrame()

    for name, output in experiment_outputs.items():

        combined_returns[
            name
        ] = (
            output[
                "results"
            ][
                "NetReturn"
            ]
        )

    combined_returns.to_csv(
        os.path.join(
            RESULTS_DIR,
            "robustness_returns.csv",
        )
    )

    print("\nSaved Phase 6B results:")
    print(
        "  results/robustness_summary.csv"
    )
    print(
        "  results/robustness_incremental.csv"
    )
    print(
        "  results/robustness_stress_periods.csv"
    )
    print(
        "  results/robustness_rebalance_reasons.csv"
    )
    print(
        "  results/robustness_returns.csv"
    )


# ============================================================
# Plots
# ============================================================

def plot_robustness_equity_curves(
    experiment_outputs,
    common_index,
):
    """
    Plot all experiment equity curves over the same sample.
    """

    curves = pd.DataFrame(
        index=common_index
    )

    for name, output in experiment_outputs.items():

        returns = (
            output[
                "results"
            ]
            .loc[
                common_index,
                "NetReturn",
            ]
        )

        curves[name] = (
            1.0
            + returns
        ).cumprod()

    fig, ax = plt.subplots(
        figsize=(16, 8)
    )

    for column in curves.columns:

        ax.plot(
            curves.index,
            curves[column],
            label=column,
            linewidth=1.2,
        )

    ax.set_title(
        "Phase 6B Robustness: Equity Curves"
    )

    ax.set_xlabel(
        "Date"
    )

    ax.set_ylabel(
        "Growth of 1 Unit of Capital"
    )

    ax.grid(
        True,
        alpha=0.25,
    )

    ax.legend(
        fontsize=8
    )

    fig.tight_layout()

    path = os.path.join(
        FIGURES_DIR,
        "robustness_equity_curves.png",
    )

    fig.savefig(
        path,
        dpi=150,
    )

    plt.close(fig)

    print(
        f"Saved: {path}"
    )


def plot_rebalance_frequency_sharpe(
    common_summary,
):
    """
    Plot Sharpe ratio versus periodic rebalance interval.
    """

    names = {
        10: "Periodic_10d",
        21: "Baseline_21d_5bps",
        42: "Periodic_42d",
        63: "Periodic_63d",
    }

    x = []
    y = []

    for frequency, name in names.items():

        if name in common_summary.index:

            x.append(
                frequency
            )

            y.append(
                common_summary.loc[
                    name,
                    "Sharpe",
                ]
            )

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    ax.plot(
        x,
        y,
        marker="o",
    )

    ax.set_title(
        "Sharpe Ratio vs Rebalance Frequency"
    )

    ax.set_xlabel(
        "Rebalance Interval (Observations)"
    )

    ax.set_ylabel(
        "Sharpe Ratio"
    )

    ax.grid(
        True,
        alpha=0.25,
    )

    fig.tight_layout()

    path = os.path.join(
        FIGURES_DIR,
        "robustness_rebalance_sharpe.png",
    )

    fig.savefig(
        path,
        dpi=150,
    )

    plt.close(fig)

    print(
        f"Saved: {path}"
    )


def plot_transaction_cost_sensitivity(
    common_summary,
):
    """
    Plot Sharpe ratio against transaction-cost assumption.
    """

    names = {
        0.0: "TC_0bps",
        5.0: "Baseline_21d_5bps",
        10.0: "TC_10bps",
        20.0: "TC_20bps",
    }

    x = []
    y = []

    for cost, name in names.items():

        if name in common_summary.index:

            x.append(
                cost
            )

            y.append(
                common_summary.loc[
                    name,
                    "Sharpe",
                ]
            )

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    ax.plot(
        x,
        y,
        marker="o",
    )

    ax.set_title(
        "Transaction-Cost Sensitivity"
    )

    ax.set_xlabel(
        "Transaction Cost (bps)"
    )

    ax.set_ylabel(
        "Sharpe Ratio"
    )

    ax.grid(
        True,
        alpha=0.25,
    )

    fig.tight_layout()

    path = os.path.join(
        FIGURES_DIR,
        "robustness_transaction_costs.png",
    )

    fig.savefig(
        path,
        dpi=150,
    )

    plt.close(fig)

    print(
        f"Saved: {path}"
    )


def plot_ablation_equity_curves(
    experiment_outputs,
):
    """
    Direct comparison of baseline regime-aware strategy against the
    regime-agnostic control.
    """

    names = [
        "Baseline_21d_5bps",
        "NoRegime_21d_5bps",
    ]

    common_index = None

    for name in names:

        index = (
            experiment_outputs[
                name
            ][
                "results"
            ].index
        )

        if common_index is None:
            common_index = index
        else:
            common_index = (
                common_index.intersection(
                    index
                )
            )

    fig, ax = plt.subplots(
        figsize=(15, 7)
    )

    for name in names:

        returns = (
            experiment_outputs[
                name
            ][
                "results"
            ]
            .loc[
                common_index,
                "NetReturn",
            ]
        )

        curve = (
            1.0
            + returns
        ).cumprod()

        ax.plot(
            curve.index,
            curve,
            label=name,
            linewidth=1.4,
        )

    ax.set_title(
        "Regime Awareness Ablation"
    )

    ax.set_xlabel(
        "Date"
    )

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
        "robustness_regime_ablation.png",
    )

    fig.savefig(
        path,
        dpi=150,
    )

    plt.close(fig)

    print(
        f"Saved: {path}"
    )


def plot_regime_change_comparison(
    experiment_outputs,
):
    """
    Compare periodic baseline against periodic + regime-change
    rebalancing.
    """

    names = [
        "Baseline_21d_5bps",
        "Periodic21_RegimeChange",
    ]

    common_index = None

    for name in names:

        index = (
            experiment_outputs[
                name
            ][
                "results"
            ].index
        )

        if common_index is None:
            common_index = index
        else:
            common_index = (
                common_index.intersection(
                    index
                )
            )

    fig, ax = plt.subplots(
        figsize=(15, 7)
    )

    for name in names:

        returns = (
            experiment_outputs[
                name
            ][
                "results"
            ]
            .loc[
                common_index,
                "NetReturn",
            ]
        )

        curve = (
            1.0
            + returns
        ).cumprod()

        ax.plot(
            curve.index,
            curve,
            label=name,
            linewidth=1.4,
        )

    ax.set_title(
        "Periodic vs Regime-Change Rebalancing"
    )

    ax.set_xlabel(
        "Date"
    )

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
        "robustness_regime_change_rebalance.png",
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
# Complete Phase 6B
# ============================================================

def run_robustness_analysis(
    asset_returns,
    walkforward_regimes,
    phase5_strategy_results,
):
    """
    Run Phase 6B robustness and ablation experiments.
    """

    ensure_output_directories()

    print("\nPreparing Phase 6B experiments...")

    definitions = (
        build_experiment_definitions()
    )

    experiment_outputs = {}

    for number, definition in enumerate(
        definitions,
        start=1,
    ):

        name = definition[
            "name"
        ]

        print("\n" + "-" * 60)

        print(
            f"Experiment {number}/{len(definitions)}: "
            f"{name}"
        )

        print("-" * 60)

        print(
            "Rebalance frequency: "
            f"{definition['rebalance_frequency']}"
        )

        print(
            "Transaction cost: "
            f"{definition['transaction_cost_bps']} bps"
        )

        print(
            "Regime aware: "
            f"{definition['regime_aware']}"
        )

        print(
            "Rebalance on regime change: "
            f"{definition['rebalance_on_regime_change']}"
        )

        output = run_single_experiment(
            name=name,
            asset_returns=asset_returns,
            walkforward_regimes=(
                walkforward_regimes
            ),
            rebalance_frequency=(
                definition[
                    "rebalance_frequency"
                ]
            ),
            transaction_cost_bps=(
                definition[
                    "transaction_cost_bps"
                ]
            ),
            regime_aware=(
                definition[
                    "regime_aware"
                ]
            ),
            rebalance_on_regime_change=(
                definition[
                    "rebalance_on_regime_change"
                ]
            ),
        )

        experiment_outputs[
            name
        ] = output

        metrics = output[
            "metrics"
        ]

        print(
            f"Annual return: "
            f"{metrics['AnnualReturn']:.4f}"
        )

        print(
            f"Volatility:    "
            f"{metrics['AnnualVolatility']:.4f}"
        )

        print(
            f"Sharpe:        "
            f"{metrics['Sharpe']:.4f}"
        )

        print(
            f"Max drawdown:  "
            f"{metrics['MaxDrawdown']:.4f}"
        )

        print(
            f"Turnover:      "
            f"{metrics['Turnover']:.4f}"
        )

        print(
            f"Rebalances:    "
            f"{metrics['Rebalances']}"
        )

    # --------------------------------------------------------
    # Baseline reproduction check
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("BASELINE REPRODUCTION CHECK")
    print("=" * 60)

    max_difference = (
        compare_with_phase5_baseline(
            experiment_outputs[
                "Baseline_21d_5bps"
            ],
            phase5_strategy_results,
        )
    )

    print(
        "\nMaximum absolute daily-return difference "
        "between Phase 5 and Phase 6B baseline:"
    )

    print(
        f"{max_difference:.12f}"
    )

    if max_difference > 1e-10:

        print(
            "\nWARNING: Phase 6B baseline does not exactly "
            "reproduce Phase 5."
        )

        print(
            "Do not interpret robustness results until "
            "we investigate the discrepancy."
        )

    else:

        print(
            "\nPASS: Phase 6B reproduces the Phase 5 baseline."
        )

    # --------------------------------------------------------
    # Common-sample summary
    # --------------------------------------------------------

    (
        common_summary,
        common_index,
    ) = build_common_sample_summary(
        experiment_outputs
    )

    print("\n" + "=" * 60)
    print("ROBUSTNESS MASTER TABLE")
    print("=" * 60)

    display_columns = [
        "CumulativeReturn",
        "AnnualReturn",
        "AnnualVolatility",
        "Sharpe",
        "Sortino",
        "MaxDrawdown",
        "Calmar",
        "Turnover",
        "TransactionCostDrag",
        "Rebalances",
    ]

    print(
        common_summary[
            display_columns
        ].round(4)
    )

    # --------------------------------------------------------
    # Incremental comparison
    # --------------------------------------------------------

    incremental_summary = (
        build_incremental_summary(
            common_summary
        )
    )

    print("\n" + "=" * 60)
    print("INCREMENTAL RESULTS VS BASELINE")
    print("=" * 60)

    delta_columns = [
        "Delta_AnnualReturn",
        "Delta_AnnualVolatility",
        "Delta_Sharpe",
        "Delta_MaxDrawdown",
        "Delta_Calmar",
        "Delta_Turnover",
    ]

    print(
        incremental_summary[
            delta_columns
        ].round(4)
    )

    # --------------------------------------------------------
    # Key ablation
    # --------------------------------------------------------

    baseline = (
        common_summary.loc[
            "Baseline_21d_5bps"
        ]
    )

    no_regime = (
        common_summary.loc[
            "NoRegime_21d_5bps"
        ]
    )

    regime_change = (
        common_summary.loc[
            "Periodic21_RegimeChange"
        ]
    )

    print("\n" + "=" * 60)
    print("REGIME ABLATION")
    print("=" * 60)

    print(
        "\nBaseline regime-aware Sharpe: "
        f"{baseline['Sharpe']:.4f}"
    )

    print(
        "Regime-agnostic Sharpe:       "
        f"{no_regime['Sharpe']:.4f}"
    )

    print(
        "Sharpe difference:            "
        f"{baseline['Sharpe'] - no_regime['Sharpe']:.4f}"
    )

    print(
        "\nBaseline max drawdown:        "
        f"{baseline['MaxDrawdown']:.4f}"
    )

    print(
        "Regime-agnostic max drawdown: "
        f"{no_regime['MaxDrawdown']:.4f}"
    )

    # --------------------------------------------------------
    # Regime-change experiment
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("REGIME-CHANGE REBALANCING")
    print("=" * 60)

    print(
        "\nPeriodic baseline Sharpe:      "
        f"{baseline['Sharpe']:.4f}"
    )

    print(
        "Regime-change Sharpe:          "
        f"{regime_change['Sharpe']:.4f}"
    )

    print(
        "\nPeriodic baseline turnover:    "
        f"{baseline['Turnover']:.4f}"
    )

    print(
        "Regime-change turnover:        "
        f"{regime_change['Turnover']:.4f}"
    )

    print(
        "\nPeriodic baseline max DD:      "
        f"{baseline['MaxDrawdown']:.4f}"
    )

    print(
        "Regime-change max DD:          "
        f"{regime_change['MaxDrawdown']:.4f}"
    )

    # --------------------------------------------------------
    # Stress periods
    # --------------------------------------------------------

    stress_summary = (
        build_stress_period_robustness(
            experiment_outputs
        )
    )

    print("\n" + "=" * 60)
    print("STRESS-PERIOD ROBUSTNESS")
    print("=" * 60)

    stress_display = [
        "Period",
        "Experiment",
        "CumulativeReturn",
        "Sharpe",
        "MaxDrawdown",
    ]

    print(
        stress_summary[
            stress_display
        ].round(4)
    )

    # --------------------------------------------------------
    # Rebalance reasons
    # --------------------------------------------------------

    rebalance_reason_summary = (
        summarize_rebalance_reasons(
            experiment_outputs
        )
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    save_robustness_results(
        common_summary,
        incremental_summary,
        stress_summary,
        rebalance_reason_summary,
        experiment_outputs,
    )

    # --------------------------------------------------------
    # Plots
    # --------------------------------------------------------

    plot_robustness_equity_curves(
        experiment_outputs,
        common_index,
    )

    plot_rebalance_frequency_sharpe(
        common_summary
    )

    plot_transaction_cost_sensitivity(
        common_summary
    )

    plot_ablation_equity_curves(
        experiment_outputs
    )

    plot_regime_change_comparison(
        experiment_outputs
    )

    print("\n" + "=" * 60)
    print("PHASE 6B COMPLETE")
    print("=" * 60)

    return {
        "experiments": (
            experiment_outputs
        ),
        "summary": (
            common_summary
        ),
        "incremental": (
            incremental_summary
        ),
        "stress": (
            stress_summary
        ),
        "rebalance_reasons": (
            rebalance_reason_summary
        ),
        "baseline_max_difference": (
            max_difference
        ),
    }
