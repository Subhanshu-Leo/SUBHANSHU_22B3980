import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    FIGURES_DIR,
    RESULTS_DIR,
)

from src.portfolio import (
    calculate_performance_metrics,
)


# ============================================================
# Configuration
# ============================================================

BOOTSTRAP_REPLICATIONS = 5000
BOOTSTRAP_BLOCK_LENGTH = 21
BOOTSTRAP_SEED = 42

CONFIDENCE_LEVEL = 0.95

METRIC_COLUMNS = [
    "AnnualReturn",
    "AnnualVolatility",
    "Sharpe",
    "Sortino",
    "MaxDrawdown",
    "Calmar",
]


# ============================================================
# Output Directories
# ============================================================

def ensure_output_directories():
    """
    Ensure Phase 7A output directories exist.
    """

    os.makedirs(
        RESULTS_DIR,
        exist_ok=True,
    )

    os.makedirs(
        FIGURES_DIR,
        exist_ok=True,
    )


# ============================================================
# Return-Series Validation
# ============================================================

def validate_return_series(
    returns,
    name,
):
    """
    Validate one return series before statistical analysis.
    """

    returns = pd.Series(
        returns
    ).dropna()

    if returns.empty:
        raise ValueError(
            f"{name}: empty return series."
        )

    values = returns.to_numpy(
        dtype=float
    )

    if not np.isfinite(
        values
    ).all():
        raise ValueError(
            f"{name}: non-finite returns detected."
        )

    if (
        values
        <= -1.0
    ).any():
        raise ValueError(
            f"{name}: return <= -100% detected."
        )

    return returns


# ============================================================
# Metric Calculation
# ============================================================

def calculate_metrics_from_array(
    values,
):
    """
    Calculate the same metrics used in Phase 5 from a NumPy array.

    The Phase 5 metric implementation is reused so statistical
    evaluation remains exactly consistent with the backtest.
    """

    returns = pd.Series(
        np.asarray(
            values,
            dtype=float,
        )
    )

    metrics = (
        calculate_performance_metrics(
            returns
        )
    )

    return np.array(
        [
            metrics[column]
            for column in METRIC_COLUMNS
        ],
        dtype=float,
    )


# ============================================================
# Moving-Block Bootstrap Index Generator
# ============================================================

def generate_moving_block_indices(
    n_observations,
    block_length,
    rng,
):
    """
    Generate one moving-block bootstrap sample.

    Contiguous blocks of observations are sampled with replacement.

    If the original sample length is N and block length is L,
    enough blocks are sampled to construct at least N observations,
    after which the sample is truncated back to N.

    This preserves short-run temporal dependence better than an
    IID bootstrap.
    """

    if n_observations <= 0:
        raise ValueError(
            "Number of observations must be positive."
        )

    if block_length <= 0:
        raise ValueError(
            "Block length must be positive."
        )

    effective_block_length = min(
        block_length,
        n_observations,
    )

    maximum_start = (
        n_observations
        - effective_block_length
    )

    blocks_needed = int(
        np.ceil(
            n_observations
            / effective_block_length
        )
    )

    sampled_indices = []

    for _ in range(
        blocks_needed
    ):

        if maximum_start == 0:

            start = 0

        else:

            start = rng.integers(
                0,
                maximum_start + 1,
            )

        block = np.arange(
            start,
            start + effective_block_length,
        )

        sampled_indices.append(
            block
        )

    indices = np.concatenate(
        sampled_indices
    )

    return indices[
        :n_observations
    ]


# ============================================================
# Bootstrap Confidence Intervals for One Strategy
# ============================================================

def bootstrap_strategy_metrics(
    returns,
    strategy_name,
    replications=BOOTSTRAP_REPLICATIONS,
    block_length=BOOTSTRAP_BLOCK_LENGTH,
    seed=BOOTSTRAP_SEED,
):
    """
    Moving-block bootstrap for one strategy.

    Returns:
        point estimates
        bootstrap metric draws
        confidence-interval table
    """

    returns = validate_return_series(
        returns,
        strategy_name,
    )

    values = returns.to_numpy(
        dtype=float
    )

    n_observations = len(
        values
    )

    point_metrics = (
        calculate_metrics_from_array(
            values
        )
    )

    rng = np.random.default_rng(
        seed
    )

    bootstrap_metrics = np.full(
        (
            replications,
            len(METRIC_COLUMNS),
        ),
        np.nan,
        dtype=float,
    )

    for replication in range(
        replications
    ):

        indices = (
            generate_moving_block_indices(
                n_observations=(
                    n_observations
                ),
                block_length=(
                    block_length
                ),
                rng=rng,
            )
        )

        sample = values[
            indices
        ]

        try:

            bootstrap_metrics[
                replication,
                :
            ] = (
                calculate_metrics_from_array(
                    sample
                )
            )

        except (
            ValueError,
            FloatingPointError,
            OverflowError,
        ):

            continue

    alpha = (
        1.0
        - CONFIDENCE_LEVEL
    )

    lower_percentile = (
        100.0
        * alpha
        / 2.0
    )

    upper_percentile = (
        100.0
        * (
            1.0
            - alpha / 2.0
        )
    )

    rows = []

    for metric_index, metric in enumerate(
        METRIC_COLUMNS
    ):

        draws = bootstrap_metrics[
            :,
            metric_index,
        ]

        finite_draws = draws[
            np.isfinite(
                draws
            )
        ]

        if len(
            finite_draws
        ) == 0:

            lower = np.nan
            upper = np.nan
            bootstrap_mean = np.nan
            bootstrap_std = np.nan

        else:

            lower = np.percentile(
                finite_draws,
                lower_percentile,
            )

            upper = np.percentile(
                finite_draws,
                upper_percentile,
            )

            bootstrap_mean = np.mean(
                finite_draws
            )

            bootstrap_std = np.std(
                finite_draws,
                ddof=1,
            )

        rows.append(
            {
                "Strategy": strategy_name,
                "Metric": metric,
                "Observations": (
                    n_observations
                ),
                "PointEstimate": (
                    point_metrics[
                        metric_index
                    ]
                ),
                "BootstrapMean": (
                    bootstrap_mean
                ),
                "BootstrapStd": (
                    bootstrap_std
                ),
                "CI_Lower": lower,
                "CI_Upper": upper,
                "ValidReplications": (
                    len(
                        finite_draws
                    )
                ),
            }
        )

    confidence_intervals = (
        pd.DataFrame(
            rows
        )
    )

    bootstrap_frame = (
        pd.DataFrame(
            bootstrap_metrics,
            columns=METRIC_COLUMNS,
        )
    )

    return {
        "point_metrics": point_metrics,
        "bootstrap_metrics": (
            bootstrap_frame
        ),
        "confidence_intervals": (
            confidence_intervals
        ),
    }


# ============================================================
# Paired Bootstrap Comparison
# ============================================================

def paired_bootstrap_comparison(
    strategy_returns,
    comparison_returns,
    strategy_name,
    comparison_name,
    replications=BOOTSTRAP_REPLICATIONS,
    block_length=BOOTSTRAP_BLOCK_LENGTH,
    seed=BOOTSTRAP_SEED,
):
    """
    Paired moving-block bootstrap comparison.

    The two return series are first aligned to exactly the same dates.

    The SAME bootstrap blocks are then applied to both strategies.
    This preserves the paired nature of the comparison.

    Difference convention:

        Delta = Strategy - Comparison

    For:
        AnnualReturn
        Sharpe
        Sortino
        MaxDrawdown
        Calmar

    positive Delta is generally favorable.

    For:
        AnnualVolatility

    negative Delta is favorable.
    """

    strategy_returns = (
        validate_return_series(
            strategy_returns,
            strategy_name,
        )
    )

    comparison_returns = (
        validate_return_series(
            comparison_returns,
            comparison_name,
        )
    )

    common_index = (
        strategy_returns.index.intersection(
            comparison_returns.index
        )
    )

    if len(
        common_index
    ) < 2:

        raise ValueError(
            f"{strategy_name} vs {comparison_name}: "
            "insufficient common observations."
        )

    strategy_aligned = (
        strategy_returns.loc[
            common_index
        ]
    )

    comparison_aligned = (
        comparison_returns.loc[
            common_index
        ]
    )

    valid = (
        strategy_aligned.notna()
        & comparison_aligned.notna()
    )

    strategy_aligned = (
        strategy_aligned.loc[
            valid
        ]
    )

    comparison_aligned = (
        comparison_aligned.loc[
            valid
        ]
    )

    strategy_values = (
        strategy_aligned.to_numpy(
            dtype=float
        )
    )

    comparison_values = (
        comparison_aligned.to_numpy(
            dtype=float
        )
    )

    n_observations = len(
        strategy_values
    )

    strategy_point = (
        calculate_metrics_from_array(
            strategy_values
        )
    )

    comparison_point = (
        calculate_metrics_from_array(
            comparison_values
        )
    )

    point_difference = (
        strategy_point
        - comparison_point
    )

    rng = np.random.default_rng(
        seed
    )

    bootstrap_differences = np.full(
        (
            replications,
            len(METRIC_COLUMNS),
        ),
        np.nan,
        dtype=float,
    )

    for replication in range(
        replications
    ):

        indices = (
            generate_moving_block_indices(
                n_observations=(
                    n_observations
                ),
                block_length=(
                    block_length
                ),
                rng=rng,
            )
        )

        strategy_sample = (
            strategy_values[
                indices
            ]
        )

        comparison_sample = (
            comparison_values[
                indices
            ]
        )

        try:

            strategy_metrics = (
                calculate_metrics_from_array(
                    strategy_sample
                )
            )

            comparison_metrics = (
                calculate_metrics_from_array(
                    comparison_sample
                )
            )

            bootstrap_differences[
                replication,
                :
            ] = (
                strategy_metrics
                - comparison_metrics
            )

        except (
            ValueError,
            FloatingPointError,
            OverflowError,
        ):

            continue

    alpha = (
        1.0
        - CONFIDENCE_LEVEL
    )

    lower_percentile = (
        100.0
        * alpha
        / 2.0
    )

    upper_percentile = (
        100.0
        * (
            1.0
            - alpha / 2.0
        )
    )

    rows = []

    for metric_index, metric in enumerate(
        METRIC_COLUMNS
    ):

        differences = (
            bootstrap_differences[
                :,
                metric_index,
            ]
        )

        finite_differences = (
            differences[
                np.isfinite(
                    differences
                )
            ]
        )

        if len(
            finite_differences
        ) == 0:

            lower = np.nan
            upper = np.nan
            bootstrap_mean = np.nan
            probability_positive = np.nan
            probability_negative = np.nan
            two_sided_p = np.nan

        else:

            lower = np.percentile(
                finite_differences,
                lower_percentile,
            )

            upper = np.percentile(
                finite_differences,
                upper_percentile,
            )

            bootstrap_mean = np.mean(
                finite_differences
            )

            probability_positive = (
                np.mean(
                    finite_differences
                    > 0.0
                )
            )

            probability_negative = (
                np.mean(
                    finite_differences
                    < 0.0
                )
            )

            two_sided_p = min(
                1.0,
                2.0
                * min(
                    probability_positive,
                    probability_negative,
                ),
            )

        if metric == "AnnualVolatility":

            favorable_probability = (
                probability_negative
            )

            favorable_direction = (
                "Lower"
            )

        else:

            favorable_probability = (
                probability_positive
            )

            favorable_direction = (
                "Higher"
            )

        excludes_zero = (
            np.isfinite(
                lower
            )
            and np.isfinite(
                upper
            )
            and (
                lower > 0.0
                or upper < 0.0
            )
        )

        rows.append(
            {
                "Strategy": strategy_name,
                "Comparison": comparison_name,
                "Metric": metric,
                "Observations": (
                    n_observations
                ),
                "StrategyEstimate": (
                    strategy_point[
                        metric_index
                    ]
                ),
                "ComparisonEstimate": (
                    comparison_point[
                        metric_index
                    ]
                ),
                "PointDifference": (
                    point_difference[
                        metric_index
                    ]
                ),
                "BootstrapMeanDifference": (
                    bootstrap_mean
                ),
                "CI_Lower": lower,
                "CI_Upper": upper,
                "CI_ExcludesZero": (
                    excludes_zero
                ),
                "ProbabilityDeltaPositive": (
                    probability_positive
                ),
                "ProbabilityDeltaNegative": (
                    probability_negative
                ),
                "FavorableDirection": (
                    favorable_direction
                ),
                "ProbabilityStrategyBetter": (
                    favorable_probability
                ),
                "BootstrapTwoSidedP": (
                    two_sided_p
                ),
                "ValidReplications": (
                    len(
                        finite_differences
                    )
                ),
            }
        )

    comparison_table = pd.DataFrame(
        rows
    )

    difference_frame = pd.DataFrame(
        bootstrap_differences,
        columns=METRIC_COLUMNS,
    )

    return {
        "comparison": comparison_table,
        "bootstrap_differences": (
            difference_frame
        ),
    }


# ============================================================
# Build Phase 7A Return Streams
# ============================================================

def build_statistical_return_streams(
    strategy_results,
    benchmarks,
    robustness,
):
    """
    Build the return streams used in Phase 7A.

    Main strategy:
        DynamicNet

    Comparisons:
        Static60_40
        EqualWeight
        NoRegime

    NoRegime is taken directly from the Phase 6B robustness engine.
    """

    required_strategy_column = (
        "NetReturn"
    )

    if (
        required_strategy_column
        not in strategy_results.columns
    ):

        raise ValueError(
            "strategy_results does not contain NetReturn."
        )

    required_benchmarks = [
        "Static_60_40",
        "EqualWeight",
    ]

    missing_benchmarks = [
        column
        for column in required_benchmarks
        if column not in benchmarks.columns
    ]

    if missing_benchmarks:

        raise ValueError(
            "Missing benchmark columns: "
            f"{missing_benchmarks}"
        )

    if (
        "experiments"
        not in robustness
    ):

        raise ValueError(
            "Phase 6B output does not contain experiments."
        )

    experiments = robustness[
        "experiments"
    ]

    no_regime_name = (
        "NoRegime_21d_5bps"
    )

    if (
        no_regime_name
        not in experiments
    ):

        raise ValueError(
            "NoRegime experiment missing from Phase 6B."
        )

    no_regime_output = (
        experiments[
            no_regime_name
        ]
    )

    if (
        "results"
        not in no_regime_output
    ):

        raise ValueError(
            "NoRegime experiment has no results table."
        )

    no_regime_results = (
        no_regime_output[
            "results"
        ]
    )

    if (
        "NetReturn"
        not in no_regime_results.columns
    ):

        raise ValueError(
            "NoRegime experiment has no NetReturn column."
        )

    streams = {
        "DynamicNet": (
            strategy_results[
                "NetReturn"
            ].copy()
        ),
        "Static60_40": (
            benchmarks[
                "Static_60_40"
            ].copy()
        ),
        "EqualWeight": (
            benchmarks[
                "EqualWeight"
            ].copy()
        ),
        "NoRegime": (
            no_regime_results[
                "NetReturn"
            ].copy()
        ),
    }

    return streams


# ============================================================
# Common Statistical Sample
# ============================================================

def align_return_streams(
    streams,
):
    """
    Align every Phase 7A return stream to one common date sample.

    This makes all reported strategy-level confidence intervals
    directly comparable.
    """

    common_index = None

    for returns in streams.values():

        current_index = (
            returns.dropna().index
        )

        if common_index is None:

            common_index = (
                current_index
            )

        else:

            common_index = (
                common_index.intersection(
                    current_index
                )
            )

    if (
        common_index is None
        or len(common_index) < 2
    ):

        raise RuntimeError(
            "Could not construct a common statistical sample."
        )

    aligned = {}

    for name, returns in streams.items():

        aligned[
            name
        ] = (
            returns.loc[
                common_index
            ].copy()
        )

    return (
        aligned,
        common_index,
    )


# ============================================================
# Strategy-Level Confidence Intervals
# ============================================================

def build_strategy_confidence_intervals(
    aligned_streams,
):
    """
    Bootstrap each strategy independently for uncertainty intervals.
    """

    tables = []

    bootstrap_outputs = {}

    for strategy_number, (
        name,
        returns,
    ) in enumerate(
        aligned_streams.items()
    ):

        print(
            f"  Bootstrapping {name}..."
        )

        output = (
            bootstrap_strategy_metrics(
                returns=returns,
                strategy_name=name,
                replications=(
                    BOOTSTRAP_REPLICATIONS
                ),
                block_length=(
                    BOOTSTRAP_BLOCK_LENGTH
                ),
                seed=(
                    BOOTSTRAP_SEED
                    + strategy_number
                ),
            )
        )

        tables.append(
            output[
                "confidence_intervals"
            ]
        )

        bootstrap_outputs[
            name
        ] = output

    confidence_intervals = (
        pd.concat(
            tables,
            ignore_index=True,
        )
    )

    return (
        confidence_intervals,
        bootstrap_outputs,
    )


# ============================================================
# Paired Comparisons
# ============================================================

def build_paired_comparisons(
    aligned_streams,
):
    """
    Compare DynamicNet directly with the three important controls.
    """

    comparisons = [
        "Static60_40",
        "EqualWeight",
        "NoRegime",
    ]

    tables = []

    difference_outputs = {}

    for comparison_number, comparison_name in enumerate(
        comparisons
    ):

        print(
            "  Comparing DynamicNet vs "
            f"{comparison_name}..."
        )

        output = (
            paired_bootstrap_comparison(
                strategy_returns=(
                    aligned_streams[
                        "DynamicNet"
                    ]
                ),
                comparison_returns=(
                    aligned_streams[
                        comparison_name
                    ]
                ),
                strategy_name=(
                    "DynamicNet"
                ),
                comparison_name=(
                    comparison_name
                ),
                replications=(
                    BOOTSTRAP_REPLICATIONS
                ),
                block_length=(
                    BOOTSTRAP_BLOCK_LENGTH
                ),
                seed=(
                    BOOTSTRAP_SEED
                    + 100
                    + comparison_number
                ),
            )
        )

        tables.append(
            output[
                "comparison"
            ]
        )

        difference_outputs[
            comparison_name
        ] = (
            output[
                "bootstrap_differences"
            ]
        )

    comparison_table = (
        pd.concat(
            tables,
            ignore_index=True,
        )
    )

    return (
        comparison_table,
        difference_outputs,
    )


# ============================================================
# Focused Interpretation Table
# ============================================================

def build_key_comparison_table(
    comparison_table,
):
    """
    Produce a compact table focused on the most interpretable
    performance and risk comparisons.
    """

    key_metrics = [
        "AnnualReturn",
        "Sharpe",
        "MaxDrawdown",
        "Calmar",
    ]

    key_table = (
        comparison_table.loc[
            comparison_table[
                "Metric"
            ].isin(
                key_metrics
            )
        ]
        .copy()
    )

    key_table[
        "StatisticallyClear95"
    ] = (
        key_table[
            "CI_ExcludesZero"
        ]
    )

    return key_table


# ============================================================
# Plot: Sharpe Difference Confidence Intervals
# ============================================================

def plot_sharpe_difference_intervals(
    comparison_table,
):
    """
    Plot point estimates and 95% bootstrap confidence intervals
    for DynamicNet Sharpe differences.
    """

    subset = (
        comparison_table.loc[
            comparison_table[
                "Metric"
            ]
            == "Sharpe"
        ]
        .copy()
    )

    if subset.empty:
        return

    subset = subset.reset_index(
        drop=True
    )

    x = np.arange(
        len(subset)
    )

    point = subset[
        "PointDifference"
    ].to_numpy(
        dtype=float
    )

    lower = subset[
        "CI_Lower"
    ].to_numpy(
        dtype=float
    )

    upper = subset[
        "CI_Upper"
    ].to_numpy(
        dtype=float
    )

    lower_error = (
        point - lower
    )

    upper_error = (
        upper - point
    )

    errors = np.vstack(
        [
            lower_error,
            upper_error,
        ]
    )

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    ax.errorbar(
        x,
        point,
        yerr=errors,
        fmt="o",
        capsize=5,
    )

    ax.axhline(
        0.0,
        linewidth=1.0,
    )

    ax.set_xticks(
        x
    )

    ax.set_xticklabels(
        subset[
            "Comparison"
        ],
        rotation=15,
    )

    ax.set_title(
        "DynamicNet Sharpe Difference: "
        "95% Moving-Block Bootstrap CI"
    )

    ax.set_xlabel(
        "Comparison Strategy"
    )

    ax.set_ylabel(
        "Sharpe Difference "
        "(DynamicNet - Comparison)"
    )

    ax.grid(
        True,
        alpha=0.25,
    )

    fig.tight_layout()

    path = os.path.join(
        FIGURES_DIR,
        "statistical_sharpe_differences.png",
    )

    fig.savefig(
        path,
        dpi=150,
    )

    plt.close(
        fig
    )

    print(
        f"Saved: {path}"
    )


# ============================================================
# Plot: Max Drawdown Difference Confidence Intervals
# ============================================================

def plot_drawdown_difference_intervals(
    comparison_table,
):
    """
    Plot DynamicNet max-drawdown differences.

    Since max drawdown is negative, a positive difference means
    DynamicNet experienced a less severe maximum drawdown.
    """

    subset = (
        comparison_table.loc[
            comparison_table[
                "Metric"
            ]
            == "MaxDrawdown"
        ]
        .copy()
    )

    if subset.empty:
        return

    subset = subset.reset_index(
        drop=True
    )

    x = np.arange(
        len(subset)
    )

    point = subset[
        "PointDifference"
    ].to_numpy(
        dtype=float
    )

    lower = subset[
        "CI_Lower"
    ].to_numpy(
        dtype=float
    )

    upper = subset[
        "CI_Upper"
    ].to_numpy(
        dtype=float
    )

    errors = np.vstack(
        [
            point - lower,
            upper - point,
        ]
    )

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    ax.errorbar(
        x,
        point,
        yerr=errors,
        fmt="o",
        capsize=5,
    )

    ax.axhline(
        0.0,
        linewidth=1.0,
    )

    ax.set_xticks(
        x
    )

    ax.set_xticklabels(
        subset[
            "Comparison"
        ],
        rotation=15,
    )

    ax.set_title(
        "DynamicNet Max-Drawdown Difference: "
        "95% Moving-Block Bootstrap CI"
    )

    ax.set_xlabel(
        "Comparison Strategy"
    )

    ax.set_ylabel(
        "Max Drawdown Difference "
        "(DynamicNet - Comparison)"
    )

    ax.grid(
        True,
        alpha=0.25,
    )

    fig.tight_layout()

    path = os.path.join(
        FIGURES_DIR,
        "statistical_drawdown_differences.png",
    )

    fig.savefig(
        path,
        dpi=150,
    )

    plt.close(
        fig
    )

    print(
        f"Saved: {path}"
    )


# ============================================================
# Plot: Strategy Sharpe Confidence Intervals
# ============================================================

def plot_strategy_sharpe_intervals(
    confidence_intervals,
):
    """
    Plot Sharpe point estimates and bootstrap confidence intervals
    for all strategies.
    """

    subset = (
        confidence_intervals.loc[
            confidence_intervals[
                "Metric"
            ]
            == "Sharpe"
        ]
        .copy()
    )

    if subset.empty:
        return

    subset = subset.reset_index(
        drop=True
    )

    x = np.arange(
        len(subset)
    )

    point = subset[
        "PointEstimate"
    ].to_numpy(
        dtype=float
    )

    lower = subset[
        "CI_Lower"
    ].to_numpy(
        dtype=float
    )

    upper = subset[
        "CI_Upper"
    ].to_numpy(
        dtype=float
    )

    errors = np.vstack(
        [
            point - lower,
            upper - point,
        ]
    )

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    ax.errorbar(
        x,
        point,
        yerr=errors,
        fmt="o",
        capsize=5,
    )

    ax.set_xticks(
        x
    )

    ax.set_xticklabels(
        subset[
            "Strategy"
        ],
        rotation=15,
    )

    ax.set_title(
        "Strategy Sharpe Ratios with "
        "95% Moving-Block Bootstrap CIs"
    )

    ax.set_xlabel(
        "Strategy"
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
        "statistical_strategy_sharpe_ci.png",
    )

    fig.savefig(
        path,
        dpi=150,
    )

    plt.close(
        fig
    )

    print(
        f"Saved: {path}"
    )


# ============================================================
# Save Phase 7A Results
# ============================================================

def save_statistical_results(
    confidence_intervals,
    comparison_table,
    key_comparison_table,
):
    """
    Save Phase 7A statistical tables.
    """

    confidence_intervals.to_csv(
        os.path.join(
            RESULTS_DIR,
            "statistical_confidence_intervals.csv",
        ),
        index=False,
    )

    comparison_table.to_csv(
        os.path.join(
            RESULTS_DIR,
            "statistical_paired_comparisons.csv",
        ),
        index=False,
    )

    key_comparison_table.to_csv(
        os.path.join(
            RESULTS_DIR,
            "statistical_key_comparisons.csv",
        ),
        index=False,
    )

    print(
        "\nSaved Phase 7A results:"
    )

    print(
        "  results/"
        "statistical_confidence_intervals.csv"
    )

    print(
        "  results/"
        "statistical_paired_comparisons.csv"
    )

    print(
        "  results/"
        "statistical_key_comparisons.csv"
    )


# ============================================================
# Complete Phase 7A Pipeline
# ============================================================

def run_statistical_analysis(
    strategy_results,
    benchmarks,
    robustness,
):
    """
    Execute Phase 7A statistical evaluation.

    The procedure uses a 21-observation moving-block bootstrap
    with 5000 replications.

    DynamicNet is compared against:

        Static 60/40
        Equal Weight
        Regime-agnostic optimizer

    The key inferential object is the bootstrap distribution of
    paired metric differences.
    """

    ensure_output_directories()

    print(
        "\nPreparing statistical return streams..."
    )

    streams = (
        build_statistical_return_streams(
            strategy_results=(
                strategy_results
            ),
            benchmarks=(
                benchmarks
            ),
            robustness=(
                robustness
            ),
        )
    )

    (
        aligned_streams,
        common_index,
    ) = align_return_streams(
        streams
    )

    print(
        f"\nCommon statistical observations: "
        f"{len(common_index)}"
    )

    print(
        "Bootstrap replications: "
        f"{BOOTSTRAP_REPLICATIONS}"
    )

    print(
        "Moving-block length: "
        f"{BOOTSTRAP_BLOCK_LENGTH}"
    )

    print(
        "Confidence level: "
        f"{CONFIDENCE_LEVEL:.0%}"
    )

    # --------------------------------------------------------
    # Strategy confidence intervals
    # --------------------------------------------------------

    print(
        "\nEstimating strategy-level "
        "confidence intervals..."
    )

    (
        confidence_intervals,
        bootstrap_outputs,
    ) = (
        build_strategy_confidence_intervals(
            aligned_streams
        )
    )

    # --------------------------------------------------------
    # Paired comparisons
    # --------------------------------------------------------

    print(
        "\nRunning paired strategy comparisons..."
    )

    (
        comparison_table,
        difference_outputs,
    ) = (
        build_paired_comparisons(
            aligned_streams
        )
    )

    key_comparison_table = (
        build_key_comparison_table(
            comparison_table
        )
    )

    # --------------------------------------------------------
    # Display
    # --------------------------------------------------------

    print(
        "\n" + "=" * 60
    )

    print(
        "STRATEGY CONFIDENCE INTERVALS"
    )

    print(
        "=" * 60
    )

    display_columns = [
        "Strategy",
        "Metric",
        "PointEstimate",
        "CI_Lower",
        "CI_Upper",
    ]

    print(
        confidence_intervals[
            display_columns
        ].round(4)
    )

    print(
        "\n" + "=" * 60
    )

    print(
        "PAIRED DYNAMICNET COMPARISONS"
    )

    print(
        "=" * 60
    )

    comparison_display = [
        "Comparison",
        "Metric",
        "PointDifference",
        "CI_Lower",
        "CI_Upper",
        "ProbabilityStrategyBetter",
        "BootstrapTwoSidedP",
        "CI_ExcludesZero",
    ]

    print(
        comparison_table[
            comparison_display
        ].round(4)
    )

    print(
        "\n" + "=" * 60
    )

    print(
        "KEY STATISTICAL COMPARISONS"
    )

    print(
        "=" * 60
    )

    key_display = [
        "Comparison",
        "Metric",
        "StrategyEstimate",
        "ComparisonEstimate",
        "PointDifference",
        "CI_Lower",
        "CI_Upper",
        "ProbabilityStrategyBetter",
        "BootstrapTwoSidedP",
        "StatisticallyClear95",
    ]

    print(
        key_comparison_table[
            key_display
        ].round(4)
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    save_statistical_results(
        confidence_intervals=(
            confidence_intervals
        ),
        comparison_table=(
            comparison_table
        ),
        key_comparison_table=(
            key_comparison_table
        ),
    )

    # --------------------------------------------------------
    # Plots
    # --------------------------------------------------------

    plot_strategy_sharpe_intervals(
        confidence_intervals
    )

    plot_sharpe_difference_intervals(
        comparison_table
    )

    plot_drawdown_difference_intervals(
        comparison_table
    )

    print(
        "\n" + "=" * 60
    )

    print(
        "PHASE 7A COMPLETE"
    )

    print(
        "=" * 60
    )

    return {
        "streams": aligned_streams,
        "common_index": common_index,
        "confidence_intervals": (
            confidence_intervals
        ),
        "comparisons": (
            comparison_table
        ),
        "key_comparisons": (
            key_comparison_table
        ),
        "bootstrap_outputs": (
            bootstrap_outputs
        ),
        "difference_outputs": (
            difference_outputs
        ),
    }
