import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    FIGURES_DIR,
    RESULTS_DIR,
    ASSET_COLUMNS,
    TRADING_DAYS_PER_YEAR,
)

from src.portfolio import (
    calculate_performance_metrics,
)


# ============================================================
# Utility
# ============================================================

def ensure_output_directories():
    """
    Ensure Phase 6 output directories exist.
    """

    os.makedirs(
        FIGURES_DIR,
        exist_ok=True,
    )

    os.makedirs(
        RESULTS_DIR,
        exist_ok=True,
    )


def safe_performance_metrics(
    returns,
):
    """
    Wrapper around the Phase 5 performance metric function.

    Returns NaNs instead of failing if a subset is empty.
    """

    returns = returns.dropna()

    if returns.empty:

        return {
            "AnnualReturn": np.nan,
            "AnnualVolatility": np.nan,
            "Sharpe": np.nan,
            "Sortino": np.nan,
            "MaxDrawdown": np.nan,
            "Calmar": np.nan,
        }

    return calculate_performance_metrics(
        returns
    )


# ============================================================
# Rebalance Weight Diagnostics
# ============================================================

def analyze_rebalance_weights(
    rebalances,
):
    """
    Analyze the weights selected by the optimizer at actual
    rebalance dates.

    This is the cleanest way to answer:

        What allocation does each regime ask for?

    because the Regime stored in rebalances is the regime that
    was actually used by the optimizer.
    """

    data = rebalances.copy()

    data["Date"] = pd.to_datetime(
        data["Date"]
    )

    summary = (
        data.groupby("Regime")[
            ASSET_COLUMNS
        ]
        .agg(
            [
                "count",
                "mean",
                "median",
                "std",
                "min",
                "max",
            ]
        )
    )

    mean_weights = (
        data.groupby("Regime")[
            ASSET_COLUMNS
        ]
        .mean()
    )

    median_weights = (
        data.groupby("Regime")[
            ASSET_COLUMNS
        ]
        .median()
    )

    regime_counts = (
        data["Regime"]
        .value_counts()
        .rename("RebalanceCount")
        .to_frame()
    )

    return (
        summary,
        mean_weights,
        median_weights,
        regime_counts,
    )


# ============================================================
# Held Portfolio Reconstruction
# ============================================================

def build_held_portfolio_diagnostics(
    weights,
    walkforward_regimes,
):
    """
    Reconstruct the portfolio actually held through time and compare
    it with the HMM regime observed on each date.

    Important distinction:

    weights selected at a scheduled rebalance may remain unchanged
    even if the HMM regime changes before the next rebalance.
    """

    held = weights[
        ASSET_COLUMNS
    ].copy()

    held.index = pd.to_datetime(
        held.index
    )

    regimes = (
        walkforward_regimes[
            "Regime"
        ]
        .copy()
    )

    regimes.index = pd.to_datetime(
        regimes.index
    )

    common_dates = (
        held.index.intersection(
            regimes.index
        )
    )

    held = held.loc[
        common_dates
    ]

    regimes = regimes.loc[
        common_dates
    ]

    diagnostic = held.copy()

    diagnostic["CurrentRegime"] = (
        regimes
    )

    return diagnostic


# ============================================================
# Current-Regime Weight Summary
# ============================================================

def analyze_held_weights_by_current_regime(
    held_diagnostic,
):
    """
    Describe the portfolio held while the market is currently in
    each regime.

    This differs from rebalance-regime weights because the portfolio
    does not necessarily rebalance immediately when the regime flips.
    """

    summary = (
        held_diagnostic
        .groupby(
            "CurrentRegime"
        )[
            ASSET_COLUMNS
        ]
        .agg(
            [
                "mean",
                "median",
                "std",
                "min",
                "max",
            ]
        )
    )

    means = (
        held_diagnostic
        .groupby(
            "CurrentRegime"
        )[
            ASSET_COLUMNS
        ]
        .mean()
    )

    return (
        summary,
        means,
    )


# ============================================================
# Regime Response Delay
# ============================================================

def analyze_regime_response(
    rebalances,
    walkforward_regimes,
):
    """
    Measure how long the periodic portfolio schedule takes to respond
    after an HMM regime transition.

    For every detected regime transition, find the first portfolio
    rebalance on or after the transition date.
    """

    regimes = (
        walkforward_regimes[
            "Regime"
        ]
        .copy()
    )

    regimes.index = pd.to_datetime(
        regimes.index
    )

    previous = regimes.shift(1)

    transition_mask = (
        regimes != previous
    )

    # First observation has no previous regime.
    if len(transition_mask) > 0:
        transition_mask.iloc[0] = False

    transition_dates = (
        regimes.index[
            transition_mask
        ]
    )

    rebalance_data = (
        rebalances.copy()
    )

    rebalance_data["Date"] = (
        pd.to_datetime(
            rebalance_data["Date"]
        )
    )

    rebalance_dates = pd.DatetimeIndex(
        rebalance_data["Date"]
    )

    records = []

    for transition_date in transition_dates:

        old_regime = previous.loc[
            transition_date
        ]

        new_regime = regimes.loc[
            transition_date
        ]

        future_rebalances = (
            rebalance_dates[
                rebalance_dates
                >= transition_date
            ]
        )

        if len(
            future_rebalances
        ) == 0:

            next_rebalance = pd.NaT
            calendar_delay = np.nan
            observation_delay = np.nan
            rebalance_regime = None

        else:

            next_rebalance = (
                future_rebalances[0]
            )

            calendar_delay = (
                next_rebalance
                - transition_date
            ).days

            transition_position = (
                regimes.index.get_loc(
                    transition_date
                )
            )

            if next_rebalance in regimes.index:

                rebalance_position = (
                    regimes.index.get_loc(
                        next_rebalance
                    )
                )

                observation_delay = (
                    rebalance_position
                    - transition_position
                )

            else:

                observation_delay = np.nan

            matched = (
                rebalance_data[
                    rebalance_data["Date"]
                    == next_rebalance
                ]
            )

            if matched.empty:
                rebalance_regime = None
            else:
                rebalance_regime = (
                    matched.iloc[0][
                        "Regime"
                    ]
                )

        records.append(
            {
                "TransitionDate": transition_date,
                "OldRegime": old_regime,
                "NewRegime": new_regime,
                "NextRebalanceDate": next_rebalance,
                "CalendarDelayDays": calendar_delay,
                "ObservationDelay": observation_delay,
                "RegimeAtNextRebalance": rebalance_regime,
            }
        )

    response = pd.DataFrame(
        records
    )

    if response.empty:

        summary = pd.DataFrame()

        return (
            response,
            summary,
        )

    summary = (
        response.groupby(
            [
                "OldRegime",
                "NewRegime",
            ]
        )
        .agg(
            TransitionCount=(
                "TransitionDate",
                "count",
            ),
            MeanObservationDelay=(
                "ObservationDelay",
                "mean",
            ),
            MedianObservationDelay=(
                "ObservationDelay",
                "median",
            ),
            MaxObservationDelay=(
                "ObservationDelay",
                "max",
            ),
            MeanCalendarDelayDays=(
                "CalendarDelayDays",
                "mean",
            ),
        )
    )

    return (
        response,
        summary,
    )


# ============================================================
# Performance Conditional on Current Regime
# ============================================================

def analyze_regime_performance(
    strategy_results,
    benchmarks,
    walkforward_regimes,
):
    """
    Measure realized strategy and benchmark returns conditional on
    the current HMM regime.

    The strategy returns already contain the Phase 5 execution lag,
    so we do not shift the portfolio again here.
    """

    common_dates = (
        strategy_results.index
        .intersection(
            benchmarks.index
        )
        .intersection(
            walkforward_regimes.index
        )
    )

    strategy = (
        strategy_results.loc[
            common_dates
        ]
    )

    benchmark_data = (
        benchmarks.loc[
            common_dates
        ]
    )

    regimes = (
        walkforward_regimes.loc[
            common_dates,
            "Regime",
        ]
    )

    data = pd.DataFrame(
        {
            "Regime": regimes,
            "DynamicGross": strategy[
                "GrossReturn"
            ],
            "DynamicNet": strategy[
                "NetReturn"
            ],
            "Static60_40": benchmark_data[
                "Static_60_40"
            ],
            "EqualWeight": benchmark_data[
                "EqualWeight"
            ],
        }
    )

    rows = []

    for regime in [
        "Bull",
        "Bear",
        "Crisis",
    ]:

        subset = data[
            data["Regime"]
            == regime
        ]

        for strategy_name in [
            "DynamicGross",
            "DynamicNet",
            "Static60_40",
            "EqualWeight",
        ]:

            return_series = (
                subset[
                    strategy_name
                ]
            )

            metrics = (
                safe_performance_metrics(
                    return_series
                )
            )

            rows.append(
                {
                    "Regime": regime,
                    "Strategy": strategy_name,
                    "Observations": len(
                        return_series
                    ),
                    "MeanDailyReturn": (
                        return_series.mean()
                    ),
                    **metrics,
                }
            )

    summary = pd.DataFrame(
        rows
    )

    return (
        data,
        summary,
    )


# ============================================================
# Turnover Diagnostics
# ============================================================

def analyze_turnover(
    strategy_results,
    walkforward_regimes,
):
    """
    Analyze turnover conditional on the current market regime.
    """

    common_dates = (
        strategy_results.index
        .intersection(
            walkforward_regimes.index
        )
    )

    turnover_data = pd.DataFrame(
        {
            "Turnover": (
                strategy_results.loc[
                    common_dates,
                    "Turnover",
                ]
            ),
            "TransactionCost": (
                strategy_results.loc[
                    common_dates,
                    "TransactionCost",
                ]
            ),
            "Regime": (
                walkforward_regimes.loc[
                    common_dates,
                    "Regime",
                ]
            ),
        }
    )

    summary = (
        turnover_data
        .groupby("Regime")
        .agg(
            Observations=(
                "Turnover",
                "count",
            ),
            TotalTurnover=(
                "Turnover",
                "sum",
            ),
            MeanTurnover=(
                "Turnover",
                "mean",
            ),
            MedianTurnover=(
                "Turnover",
                "median",
            ),
            MaxTurnover=(
                "Turnover",
                "max",
            ),
            TotalTransactionCost=(
                "TransactionCost",
                "sum",
            ),
        )
    )

    active = (
        turnover_data[
            turnover_data[
                "Turnover"
            ] > 1e-10
        ]
        .sort_values(
            "Turnover",
            ascending=False,
        )
    )

    return (
        turnover_data,
        summary,
        active,
    )


# ============================================================
# Regime Transition Analysis
# ============================================================

def analyze_regime_transitions(
    strategy_results,
    benchmarks,
    walkforward_regimes,
):
    """
    Examine returns around HMM regime transitions.

    We record returns on:
        t - 1
        t
        t + 1
        next 5 observations

    where t is the date on which the new regime is first observed.
    """

    common_dates = (
        strategy_results.index
        .intersection(
            benchmarks.index
        )
        .intersection(
            walkforward_regimes.index
        )
    )

    regimes = (
        walkforward_regimes.loc[
            common_dates,
            "Regime",
        ]
    )

    strategy_net = (
        strategy_results.loc[
            common_dates,
            "NetReturn",
        ]
    )

    static_6040 = (
        benchmarks.loc[
            common_dates,
            "Static_60_40",
        ]
    )

    equal_weight = (
        benchmarks.loc[
            common_dates,
            "EqualWeight",
        ]
    )

    records = []

    for i in range(
        1,
        len(common_dates),
    ):

        date = common_dates[i]

        old_regime = regimes.iloc[
            i - 1
        ]

        new_regime = regimes.iloc[
            i
        ]

        if (
            old_regime
            == new_regime
        ):
            continue

        record = {
            "Date": date,
            "OldRegime": old_regime,
            "NewRegime": new_regime,
            "Dynamic_t_minus_1": (
                strategy_net.iloc[
                    i - 1
                ]
            ),
            "Dynamic_t": (
                strategy_net.iloc[
                    i
                ]
            ),
            "Static60_40_t": (
                static_6040.iloc[
                    i
                ]
            ),
            "EqualWeight_t": (
                equal_weight.iloc[
                    i
                ]
            ),
        }

        if (
            i + 1
            < len(common_dates)
        ):

            record[
                "Dynamic_t_plus_1"
            ] = strategy_net.iloc[
                i + 1
            ]

        else:

            record[
                "Dynamic_t_plus_1"
            ] = np.nan

        end_position = min(
            i + 6,
            len(common_dates),
        )

        dynamic_forward = (
            strategy_net.iloc[
                i + 1:end_position
            ]
        )

        benchmark_forward = (
            static_6040.iloc[
                i + 1:end_position
            ]
        )

        equal_forward = (
            equal_weight.iloc[
                i + 1:end_position
            ]
        )

        record[
            "DynamicNext5Cumulative"
        ] = (
            (1.0 + dynamic_forward)
            .prod()
            - 1.0
        )

        record[
            "Static60_40Next5Cumulative"
        ] = (
            (1.0 + benchmark_forward)
            .prod()
            - 1.0
        )

        record[
            "EqualWeightNext5Cumulative"
        ] = (
            (1.0 + equal_forward)
            .prod()
            - 1.0
        )

        records.append(
            record
        )

    transitions = pd.DataFrame(
        records
    )

    if transitions.empty:

        summary = pd.DataFrame()

        return (
            transitions,
            summary,
        )

    summary = (
        transitions.groupby(
            [
                "OldRegime",
                "NewRegime",
            ]
        )
        .agg(
            Count=(
                "Date",
                "count",
            ),
            MeanDynamicOnTransition=(
                "Dynamic_t",
                "mean",
            ),
            MeanDynamicNextDay=(
                "Dynamic_t_plus_1",
                "mean",
            ),
            MeanDynamicNext5=(
                "DynamicNext5Cumulative",
                "mean",
            ),
            MeanStaticNext5=(
                "Static60_40Next5Cumulative",
                "mean",
            ),
            MeanEqualNext5=(
                "EqualWeightNext5Cumulative",
                "mean",
            ),
        )
    )

    return (
        transitions,
        summary,
    )


# ============================================================
# Drawdown Diagnostics
# ============================================================

def calculate_drawdown_series(
    returns,
):
    """
    Return equity curve and drawdown series.
    """

    returns = returns.dropna()

    equity = (
        1.0 + returns
    ).cumprod()

    peak = equity.cummax()

    drawdown = (
        equity
        / peak
        - 1.0
    )

    return (
        equity,
        drawdown,
    )


def identify_drawdown_episodes(
    returns,
    strategy_name,
    top_n=10,
):
    """
    Identify major completed drawdown episodes.

    Each episode begins after an equity peak, reaches a trough,
    and ends when the previous peak is recovered.

    The final episode may remain unrecovered.
    """

    (
        equity,
        drawdown,
    ) = calculate_drawdown_series(
        returns
    )

    records = []

    in_drawdown = False
    peak_date = None
    trough_date = None
    trough_value = 0.0

    for i, date in enumerate(
        drawdown.index
    ):

        dd = drawdown.iloc[
            i
        ]

        if (
            not in_drawdown
            and dd < 0
        ):

            in_drawdown = True

            if i > 0:
                peak_date = (
                    equity.iloc[
                        :i
                    ].idxmax()
                )
            else:
                peak_date = date

            trough_date = date
            trough_value = dd

        elif in_drawdown:

            if dd < trough_value:

                trough_value = dd
                trough_date = date

            if dd >= -1e-12:

                recovery_date = date

                records.append(
                    {
                        "Strategy": strategy_name,
                        "PeakDate": peak_date,
                        "TroughDate": trough_date,
                        "RecoveryDate": recovery_date,
                        "MaxDrawdown": trough_value,
                        "CalendarDaysPeakToTrough": (
                            trough_date
                            - peak_date
                        ).days,
                        "CalendarDaysToRecovery": (
                            recovery_date
                            - peak_date
                        ).days,
                        "Recovered": True,
                    }
                )

                in_drawdown = False
                peak_date = None
                trough_date = None
                trough_value = 0.0

    if in_drawdown:

        records.append(
            {
                "Strategy": strategy_name,
                "PeakDate": peak_date,
                "TroughDate": trough_date,
                "RecoveryDate": pd.NaT,
                "MaxDrawdown": trough_value,
                "CalendarDaysPeakToTrough": (
                    trough_date
                    - peak_date
                ).days,
                "CalendarDaysToRecovery": np.nan,
                "Recovered": False,
            }
        )

    episodes = pd.DataFrame(
        records
    )

    if episodes.empty:
        return episodes

    episodes = (
        episodes
        .sort_values(
            "MaxDrawdown"
        )
        .head(top_n)
        .reset_index(
            drop=True
        )
    )

    return episodes


def analyze_drawdowns(
    strategy_results,
    benchmarks,
):
    """
    Compare the worst drawdown episodes of the dynamic strategy
    and both benchmarks.
    """

    return_series = {
        "DynamicNet": (
            strategy_results[
                "NetReturn"
            ]
        ),
        "Static60_40": (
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

    episode_frames = []

    drawdown_series = {}

    for name, returns in return_series.items():

        episodes = (
            identify_drawdown_episodes(
                returns,
                name,
                top_n=10,
            )
        )

        if not episodes.empty:
            episode_frames.append(
                episodes
            )

        (
            _,
            drawdown,
        ) = calculate_drawdown_series(
            returns
        )

        drawdown_series[
            name
        ] = drawdown

    if episode_frames:

        all_episodes = pd.concat(
            episode_frames,
            ignore_index=True,
        )

    else:

        all_episodes = (
            pd.DataFrame()
        )

    drawdowns = pd.DataFrame(
        drawdown_series
    )

    return (
        all_episodes,
        drawdowns,
    )


# ============================================================
# Stress Period Diagnostics
# ============================================================

def analyze_stress_period(
    name,
    start_date,
    end_date,
    clean_data,
    weights,
    strategy_results,
    benchmarks,
    walkforward_regimes,
):
    """
    Analyze one historical stress period.
    """

    start_date = pd.Timestamp(
        start_date
    )

    end_date = pd.Timestamp(
        end_date
    )

    common_dates = (
        strategy_results.index
        .intersection(
            benchmarks.index
        )
        .intersection(
            walkforward_regimes.index
        )
    )

    mask = (
        (common_dates >= start_date)
        & (common_dates <= end_date)
    )

    dates = common_dates[
        mask
    ]

    if len(dates) == 0:

        return (
            pd.DataFrame(),
            pd.DataFrame(),
        )

    strategy = (
        strategy_results.loc[
            dates
        ]
    )

    benchmark_data = (
        benchmarks.loc[
            dates
        ]
    )

    regimes = (
        walkforward_regimes.loc[
            dates,
            "Regime",
        ]
    )

    held_weights = (
        weights[
            ASSET_COLUMNS
        ]
        .reindex(dates)
        .ffill()
    )

    detail = pd.DataFrame(
        index=dates
    )

    detail["Regime"] = regimes

    for asset in ASSET_COLUMNS:

        detail[
            f"Weight_{asset}"
        ] = held_weights[
            asset
        ]

    detail[
        "DynamicNetReturn"
    ] = strategy[
        "NetReturn"
    ]

    detail[
        "Static60_40Return"
    ] = benchmark_data[
        "Static_60_40"
    ]

    detail[
        "EqualWeightReturn"
    ] = benchmark_data[
        "EqualWeight"
    ]

    if (
        "Equity"
        in clean_data.columns
    ):

        detail["EquityPrice"] = (
            clean_data[
                "Equity"
            ]
            .reindex(dates)
        )

    rows = []

    strategy_map = {
        "DynamicNet": (
            detail[
                "DynamicNetReturn"
            ]
        ),
        "Static60_40": (
            detail[
                "Static60_40Return"
            ]
        ),
        "EqualWeight": (
            detail[
                "EqualWeightReturn"
            ]
        ),
    }

    for strategy_name, returns in strategy_map.items():

        metrics = (
            safe_performance_metrics(
                returns
            )
        )

        cumulative_return = (
            (1.0 + returns)
            .prod()
            - 1.0
        )

        rows.append(
            {
                "Period": name,
                "Strategy": strategy_name,
                "Observations": len(
                    returns
                ),
                "CumulativeReturn": cumulative_return,
                **metrics,
            }
        )

    regime_counts = (
        regimes.value_counts()
    )

    summary = pd.DataFrame(
        rows
    )

    for regime in [
        "Bull",
        "Bear",
        "Crisis",
    ]:

        summary[
            f"{regime}Days"
        ] = regime_counts.get(
            regime,
            0,
        )

    return (
        detail,
        summary,
    )


def analyze_all_stress_periods(
    clean_data,
    weights,
    strategy_results,
    benchmarks,
    walkforward_regimes,
):
    """
    Analyze the two stress windows already used during feature
    engineering.
    """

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

    details = {}

    summaries = []

    for name, (
        start_date,
        end_date,
    ) in periods.items():

        (
            detail,
            summary,
        ) = analyze_stress_period(
            name,
            start_date,
            end_date,
            clean_data,
            weights,
            strategy_results,
            benchmarks,
            walkforward_regimes,
        )

        details[name] = detail

        if not summary.empty:
            summaries.append(
                summary
            )

    if summaries:

        combined_summary = pd.concat(
            summaries,
            ignore_index=True,
        )

    else:

        combined_summary = (
            pd.DataFrame()
        )

    return (
        details,
        combined_summary,
    )


# ============================================================
# Plots
# ============================================================

def plot_regime_average_weights(
    mean_weights,
):
    """
    Plot mean optimizer weights selected at rebalance dates.
    """

    if mean_weights.empty:
        return

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    mean_weights.plot(
        kind="bar",
        ax=ax,
    )

    ax.set_title(
        "Average Portfolio Weights Selected by Regime"
    )

    ax.set_xlabel(
        "Decision Regime"
    )

    ax.set_ylabel(
        "Average Weight"
    )

    ax.set_ylim(
        0,
        1,
    )

    ax.grid(
        True,
        alpha=0.25,
        axis="y",
    )

    ax.legend(
        title="Asset"
    )

    fig.tight_layout()

    path = os.path.join(
        FIGURES_DIR,
        "regime_average_weights.png",
    )

    fig.savefig(
        path,
        dpi=150,
    )

    plt.close(fig)

    print(
        f"Saved: {path}"
    )


def plot_regime_weight_distributions(
    rebalances,
):
    """
    Plot rebalance-weight distributions separately for each asset.
    """

    regimes = [
        "Bull",
        "Bear",
        "Crisis",
    ]

    for asset in ASSET_COLUMNS:

        groups = []

        labels = []

        for regime in regimes:

            values = (
                rebalances.loc[
                    rebalances[
                        "Regime"
                    ] == regime,
                    asset,
                ]
                .dropna()
                .to_numpy()
            )

            if len(values) > 0:

                groups.append(
                    values
                )

                labels.append(
                    regime
                )

        if not groups:
            continue

        fig, ax = plt.subplots(
            figsize=(9, 6)
        )

        ax.boxplot(
            groups,
            tick_labels=labels,
        )

        ax.set_title(
            f"{asset} Weight Distribution by Decision Regime"
        )

        ax.set_xlabel(
            "Decision Regime"
        )

        ax.set_ylabel(
            f"{asset} Weight"
        )

        ax.set_ylim(
            -0.02,
            1.02,
        )

        ax.grid(
            True,
            alpha=0.25,
            axis="y",
        )

        fig.tight_layout()

        filename = (
            "regime_weight_distribution_"
            + asset.lower()
            + ".png"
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

        print(
            f"Saved: {path}"
        )


def plot_turnover_over_time(
    turnover_data,
):
    """
    Plot daily portfolio turnover.
    """

    if turnover_data.empty:
        return

    fig, ax = plt.subplots(
        figsize=(15, 6)
    )

    ax.plot(
        turnover_data.index,
        turnover_data[
            "Turnover"
        ],
        linewidth=1.0,
    )

    ax.set_title(
        "Portfolio Turnover Through Time"
    )

    ax.set_xlabel(
        "Date"
    )

    ax.set_ylabel(
        "Turnover"
    )

    ax.grid(
        True,
        alpha=0.25,
    )

    fig.tight_layout()

    path = os.path.join(
        FIGURES_DIR,
        "turnover_over_time.png",
    )

    fig.savefig(
        path,
        dpi=150,
    )

    plt.close(fig)

    print(
        f"Saved: {path}"
    )


def plot_drawdown_comparison(
    drawdowns,
):
    """
    Plot drawdowns for the dynamic strategy and benchmarks.
    """

    if drawdowns.empty:
        return

    fig, ax = plt.subplots(
        figsize=(15, 7)
    )

    for column in drawdowns.columns:

        ax.plot(
            drawdowns.index,
            drawdowns[
                column
            ],
            label=column,
            linewidth=1.2,
        )

    ax.set_title(
        "Drawdown Comparison"
    )

    ax.set_xlabel(
        "Date"
    )

    ax.set_ylabel(
        "Drawdown"
    )

    ax.grid(
        True,
        alpha=0.25,
    )

    ax.legend()

    fig.tight_layout()

    path = os.path.join(
        FIGURES_DIR,
        "drawdown_comparison.png",
    )

    fig.savefig(
        path,
        dpi=150,
    )

    plt.close(fig)

    print(
        f"Saved: {path}"
    )


def plot_stress_period(
    name,
    detail,
):
    """
    Generate stress-period diagnostics.

    Each chart is intentionally separate rather than using subplots.
    """

    if detail.empty:
        return

    # --------------------------------------------------------
    # Equity curves
    # --------------------------------------------------------

    curves = pd.DataFrame(
        {
            "DynamicNet": (
                1.0
                + detail[
                    "DynamicNetReturn"
                ]
            ).cumprod(),
            "Static60_40": (
                1.0
                + detail[
                    "Static60_40Return"
                ]
            ).cumprod(),
            "EqualWeight": (
                1.0
                + detail[
                    "EqualWeightReturn"
                ]
            ).cumprod(),
        }
    )

    fig, ax = plt.subplots(
        figsize=(13, 6)
    )

    for column in curves.columns:

        ax.plot(
            curves.index,
            curves[column],
            label=column,
            linewidth=1.3,
        )

    ax.set_title(
        f"{name}: Strategy Performance"
    )

    ax.set_xlabel(
        "Date"
    )

    ax.set_ylabel(
        "Growth of 1 Unit"
    )

    ax.grid(
        True,
        alpha=0.25,
    )

    ax.legend()

    fig.tight_layout()

    path = os.path.join(
        FIGURES_DIR,
        f"{name.lower()}_strategy_performance.png",
    )

    fig.savefig(
        path,
        dpi=150,
    )

    plt.close(fig)

    print(
        f"Saved: {path}"
    )

    # --------------------------------------------------------
    # Held portfolio weights
    # --------------------------------------------------------

    weight_columns = [
        f"Weight_{asset}"
        for asset in ASSET_COLUMNS
    ]

    fig, ax = plt.subplots(
        figsize=(13, 6)
    )

    for column in weight_columns:

        ax.plot(
            detail.index,
            detail[
                column
            ],
            label=column.replace(
                "Weight_",
                "",
            ),
            linewidth=1.3,
        )

    ax.set_title(
        f"{name}: Portfolio Weights"
    )

    ax.set_xlabel(
        "Date"
    )

    ax.set_ylabel(
        "Weight"
    )

    ax.set_ylim(
        -0.02,
        1.02,
    )

    ax.grid(
        True,
        alpha=0.25,
    )

    ax.legend()

    fig.tight_layout()

    path = os.path.join(
        FIGURES_DIR,
        f"{name.lower()}_portfolio_weights.png",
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
# Save Results
# ============================================================

def save_diagnostic_results(
    rebalance_summary,
    rebalance_mean_weights,
    rebalance_median_weights,
    regime_counts,
    held_diagnostic,
    held_summary,
    held_means,
    regime_performance,
    turnover_summary,
    active_turnover,
    transitions,
    transition_summary,
    regime_response,
    regime_response_summary,
    drawdown_episodes,
    stress_details,
    stress_summary,
):
    """
    Save Phase 6A diagnostic tables.
    """

    rebalance_summary.to_csv(
        os.path.join(
            RESULTS_DIR,
            "regime_weight_summary.csv",
        )
    )

    rebalance_mean_weights.to_csv(
        os.path.join(
            RESULTS_DIR,
            "regime_mean_weights.csv",
        )
    )

    rebalance_median_weights.to_csv(
        os.path.join(
            RESULTS_DIR,
            "regime_median_weights.csv",
        )
    )

    regime_counts.to_csv(
        os.path.join(
            RESULTS_DIR,
            "regime_rebalance_counts.csv",
        )
    )

    held_diagnostic.to_csv(
        os.path.join(
            RESULTS_DIR,
            "held_portfolio_by_regime.csv",
        )
    )

    held_summary.to_csv(
        os.path.join(
            RESULTS_DIR,
            "held_weight_summary.csv",
        )
    )

    held_means.to_csv(
        os.path.join(
            RESULTS_DIR,
            "held_mean_weights.csv",
        )
    )

    regime_performance.to_csv(
        os.path.join(
            RESULTS_DIR,
            "regime_performance.csv",
        ),
        index=False,
    )

    turnover_summary.to_csv(
        os.path.join(
            RESULTS_DIR,
            "regime_turnover.csv",
        )
    )

    active_turnover.to_csv(
        os.path.join(
            RESULTS_DIR,
            "largest_turnover_events.csv",
        )
    )

    transitions.to_csv(
        os.path.join(
            RESULTS_DIR,
            "regime_transitions.csv",
        ),
        index=False,
    )

    transition_summary.to_csv(
        os.path.join(
            RESULTS_DIR,
            "regime_transition_summary.csv",
        )
    )

    regime_response.to_csv(
        os.path.join(
            RESULTS_DIR,
            "regime_response_delays.csv",
        ),
        index=False,
    )

    regime_response_summary.to_csv(
        os.path.join(
            RESULTS_DIR,
            "regime_response_delay_summary.csv",
        )
    )

    drawdown_episodes.to_csv(
        os.path.join(
            RESULTS_DIR,
            "worst_drawdowns.csv",
        ),
        index=False,
    )

    stress_summary.to_csv(
        os.path.join(
            RESULTS_DIR,
            "stress_period_summary.csv",
        ),
        index=False,
    )

    for name, detail in stress_details.items():

        detail.to_csv(
            os.path.join(
                RESULTS_DIR,
                f"{name.lower()}_diagnostics.csv",
            )
        )

    print("\nSaved Phase 6A results:")
    print("  results/regime_weight_summary.csv")
    print("  results/regime_mean_weights.csv")
    print("  results/regime_median_weights.csv")
    print("  results/regime_rebalance_counts.csv")
    print("  results/held_portfolio_by_regime.csv")
    print("  results/held_weight_summary.csv")
    print("  results/held_mean_weights.csv")
    print("  results/regime_performance.csv")
    print("  results/regime_turnover.csv")
    print("  results/largest_turnover_events.csv")
    print("  results/regime_transitions.csv")
    print("  results/regime_transition_summary.csv")
    print("  results/regime_response_delays.csv")
    print("  results/regime_response_delay_summary.csv")
    print("  results/worst_drawdowns.csv")
    print("  results/stress_period_summary.csv")


# ============================================================
# Complete Phase 6A Pipeline
# ============================================================

def run_diagnostics(
    clean_data,
    walkforward_regimes,
    weights,
    rebalances,
    strategy_results,
    benchmarks,
):
    """
    Execute Phase 6A.

    This phase does NOT alter or refit the HMM and does NOT alter
    the portfolio optimizer. It only interrogates the existing
    out-of-sample strategy.
    """

    ensure_output_directories()

    print("\nAnalyzing optimizer decisions by regime...")

    (
        rebalance_summary,
        rebalance_mean_weights,
        rebalance_median_weights,
        regime_counts,
    ) = analyze_rebalance_weights(
        rebalances
    )

    print("\nAverage weights selected at rebalance dates:")
    print(
        rebalance_mean_weights.round(
            4
        )
    )

    print("\nRebalance counts by decision regime:")
    print(
        regime_counts
    )

    # --------------------------------------------------------
    # Held portfolio
    # --------------------------------------------------------

    print("\nAnalyzing portfolio actually held under each regime...")

    held_diagnostic = (
        build_held_portfolio_diagnostics(
            weights,
            walkforward_regimes,
        )
    )

    (
        held_summary,
        held_means,
    ) = analyze_held_weights_by_current_regime(
        held_diagnostic
    )

    print("\nAverage portfolio held while each regime is active:")
    print(
        held_means.round(
            4
        )
    )

    # --------------------------------------------------------
    # Regime performance
    # --------------------------------------------------------

    print("\nAnalyzing performance conditional on regime...")

    (
        regime_return_data,
        regime_performance,
    ) = analyze_regime_performance(
        strategy_results,
        benchmarks,
        walkforward_regimes,
    )

    display_columns = [
        "Regime",
        "Strategy",
        "Observations",
        "AnnualReturn",
        "AnnualVolatility",
        "Sharpe",
        "MaxDrawdown",
        "Calmar",
    ]

    print(
        regime_performance[
            display_columns
        ].round(4)
    )

    # --------------------------------------------------------
    # Turnover
    # --------------------------------------------------------

    print("\nAnalyzing turnover...")

    (
        turnover_data,
        turnover_summary,
        active_turnover,
    ) = analyze_turnover(
        strategy_results,
        walkforward_regimes,
    )

    print("\nTurnover by current regime:")
    print(
        turnover_summary.round(
            4
        )
    )

    print("\nLargest turnover events:")

    print(
        active_turnover.head(
            10
        ).round(4)
    )

    # --------------------------------------------------------
    # Regime transitions
    # --------------------------------------------------------

    print("\nAnalyzing regime transitions...")

    (
        transitions,
        transition_summary,
    ) = analyze_regime_transitions(
        strategy_results,
        benchmarks,
        walkforward_regimes,
    )

    print(
        "\nNumber of HMM regime transitions "
        f"in backtest: {len(transitions)}"
    )

    if not transition_summary.empty:

        print(
            transition_summary.round(
                4
            )
        )

    # --------------------------------------------------------
    # Response delay
    # --------------------------------------------------------

    print("\nMeasuring portfolio response delay after regime changes...")

    (
        regime_response,
        regime_response_summary,
    ) = analyze_regime_response(
        rebalances,
        walkforward_regimes,
    )

    if not regime_response.empty:

        valid_delay = (
            regime_response[
                "ObservationDelay"
            ].dropna()
        )

        if not valid_delay.empty:

            print(
                "\nMean response delay: "
                f"{valid_delay.mean():.2f} observations"
            )

            print(
                "Median response delay: "
                f"{valid_delay.median():.2f} observations"
            )

            print(
                "Maximum response delay: "
                f"{valid_delay.max():.0f} observations"
            )

    if not regime_response_summary.empty:

        print(
            "\nResponse delay by transition:"
        )

        print(
            regime_response_summary.round(
                2
            )
        )

    # --------------------------------------------------------
    # Drawdowns
    # --------------------------------------------------------

    print("\nAnalyzing drawdowns...")

    (
        drawdown_episodes,
        drawdowns,
    ) = analyze_drawdowns(
        strategy_results,
        benchmarks,
    )

    if not drawdown_episodes.empty:

        print("\nWorst drawdowns:")

        print(
            drawdown_episodes[
                [
                    "Strategy",
                    "PeakDate",
                    "TroughDate",
                    "RecoveryDate",
                    "MaxDrawdown",
                    "Recovered",
                ]
            ]
            .head(15)
            .to_string(
                index=False
            )
        )

    # --------------------------------------------------------
    # Stress periods
    # --------------------------------------------------------

    print("\nAnalyzing stress periods...")

    (
        stress_details,
        stress_summary,
    ) = analyze_all_stress_periods(
        clean_data,
        weights,
        strategy_results,
        benchmarks,
        walkforward_regimes,
    )

    if not stress_summary.empty:

        print("\nStress-period summary:")

        stress_display = [
            "Period",
            "Strategy",
            "Observations",
            "CumulativeReturn",
            "MaxDrawdown",
            "Sharpe",
            "BullDays",
            "BearDays",
            "CrisisDays",
        ]

        print(
            stress_summary[
                stress_display
            ].round(
                4
            )
        )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    save_diagnostic_results(
        rebalance_summary,
        rebalance_mean_weights,
        rebalance_median_weights,
        regime_counts,
        held_diagnostic,
        held_summary,
        held_means,
        regime_performance,
        turnover_summary,
        active_turnover,
        transitions,
        transition_summary,
        regime_response,
        regime_response_summary,
        drawdown_episodes,
        stress_details,
        stress_summary,
    )

    # --------------------------------------------------------
    # Plot
    # --------------------------------------------------------

    plot_regime_average_weights(
        rebalance_mean_weights
    )

    plot_regime_weight_distributions(
        rebalances
    )

    plot_turnover_over_time(
        turnover_data
    )

    plot_drawdown_comparison(
        drawdowns
    )

    for name, detail in stress_details.items():

        plot_stress_period(
            name,
            detail,
        )

    print("\n" + "=" * 60)
    print("PHASE 6A COMPLETE")
    print("=" * 60)

    return {
        "rebalance_mean_weights": rebalance_mean_weights,
        "rebalance_median_weights": rebalance_median_weights,
        "regime_counts": regime_counts,
        "held_diagnostic": held_diagnostic,
        "held_means": held_means,
        "regime_performance": regime_performance,
        "turnover_summary": turnover_summary,
        "transitions": transitions,
        "transition_summary": transition_summary,
        "regime_response": regime_response,
        "regime_response_summary": regime_response_summary,
        "drawdown_episodes": drawdown_episodes,
        "stress_details": stress_details,
        "stress_summary": stress_summary,
    }
