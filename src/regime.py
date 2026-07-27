import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

from src.config import (
    DATA_DIR,
    FIGURES_DIR,
    RESULTS_DIR,
    N_STATES,
    HMM_FEATURES,
    HMM_COVARIANCE_TYPE,
    HMM_N_ITER,
    HMM_TOL,
    HMM_RANDOM_SEEDS,
)


# ============================================================
# Feature Selection
# ============================================================

def select_hmm_features(features):
    """
    Select the subset of engineered features used by the HMM.

    The complete feature dataset is retained elsewhere. This
    function only selects the dimensions used for regime detection.
    """

    missing_columns = [
        column
        for column in HMM_FEATURES
        if column not in features.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing HMM features: {missing_columns}"
        )

    hmm_features = features[HMM_FEATURES].copy()

    if hmm_features.isna().any().any():
        raise ValueError(
            "HMM feature matrix contains missing values."
        )

    if not np.isfinite(hmm_features.to_numpy()).all():
        raise ValueError(
            "HMM feature matrix contains non-finite values."
        )

    return hmm_features


# ============================================================
# HMM Fitting
# ============================================================

def fit_best_hmm(hmm_features):
    """
    Standardize the full feature matrix and fit several Gaussian
    HMM initializations.

    The converged model with the highest log-likelihood is retained.

    IMPORTANT
    ---------
    This full-sample scaler and HMM are for exploratory regime
    analysis only.

    They must NOT be used to generate signals for the final
    walk-forward backtest.
    """

    print("\nScaling exploratory HMM features...")

    scaler = StandardScaler()

    X = scaler.fit_transform(
        hmm_features
    )

    best_model = None
    best_score = -np.inf
    best_seed = None

    fit_records = []

    print("\nFitting HMM across multiple initializations...")

    for seed in HMM_RANDOM_SEEDS:

        model = GaussianHMM(
            n_components=N_STATES,
            covariance_type=HMM_COVARIANCE_TYPE,
            n_iter=HMM_N_ITER,
            tol=HMM_TOL,
            random_state=seed,
        )

        try:

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")

                model.fit(X)

            converged = model.monitor_.converged

            score = model.score(X)

            fit_records.append(
                {
                    "Seed": seed,
                    "Converged": converged,
                    "LogLikelihood": score,
                }
            )

            print(
                f"Seed {seed:>3} | "
                f"Converged: {str(converged):<5} | "
                f"Log-likelihood: {score:.2f}"
            )

            if converged and score > best_score:

                best_model = model
                best_score = score
                best_seed = seed

        except Exception as error:

            fit_records.append(
                {
                    "Seed": seed,
                    "Converged": False,
                    "LogLikelihood": np.nan,
                }
            )

            print(
                f"Seed {seed:>3} | "
                f"FAILED | "
                f"{error}"
            )

    if best_model is None:
        raise RuntimeError(
            "No HMM initialization converged successfully."
        )

    fit_results = pd.DataFrame(
        fit_records
    )

    print("\nBest exploratory HMM:")
    print(f"Seed:           {best_seed}")
    print(f"Log-likelihood: {best_score:.2f}")

    return (
        best_model,
        scaler,
        X,
        fit_results,
    )


# ============================================================
# Decode Hidden States
# ============================================================

def decode_states(
    model,
    X,
    hmm_features,
):
    """
    Decode the most likely hidden-state sequence using Viterbi.
    """

    states = model.predict(X)

    state_series = pd.Series(
        states,
        index=hmm_features.index,
        name="State",
        dtype=int,
    )

    return state_series


# ============================================================
# State Statistics
# ============================================================

def calculate_state_statistics(
    features,
    states,
):
    """
    Calculate economically interpretable statistics for each
    hidden state using the original, unscaled features.
    """

    state_data = features.loc[
        states.index
    ].copy()

    state_data["State"] = states

    rows = []

    for state in sorted(
        state_data["State"].unique()
    ):

        subset = state_data[
            state_data["State"] == state
        ]

        rows.append(
            {
                "State": int(state),
                "Observations": len(subset),
                "Frequency": len(subset) / len(state_data),
                "MeanReturn": subset["EquityReturn"].mean(),
                "Momentum21": subset["Momentum_21"].mean(),
                "Momentum63": subset["Momentum_63"].mean(),
                "Volatility21": subset["Volatility_21"].mean(),
                "Volatility63": subset["Volatility_63"].mean(),
                "MeanVIX": subset["VIX"].mean(),
            }
        )

    statistics = pd.DataFrame(
        rows
    ).set_index("State")

    return statistics


# ============================================================
# Economic Regime Mapping
# ============================================================

def map_states_to_regimes(
    state_statistics,
):
    """
    Map anonymous HMM state numbers to Bull, Bear, and Crisis.

    Mapping logic
    -------------
    Crisis:
        State with the highest average 21-observation volatility.

    Bull vs Bear:
        Of the remaining states, the state with the higher average
        63-observation momentum is Bull and the other is Bear.

    This keeps the mapping deterministic while using economically
    meaningful state characteristics.
    """

    if len(state_statistics) != 3:
        raise ValueError(
            "Expected exactly three HMM states."
        )

    crisis_state = (
        state_statistics["Volatility21"]
        .idxmax()
    )

    remaining_states = [
        state
        for state in state_statistics.index
        if state != crisis_state
    ]

    bull_state = (
        state_statistics
        .loc[remaining_states, "Momentum63"]
        .idxmax()
    )

    bear_state = [
        state
        for state in remaining_states
        if state != bull_state
    ][0]

    mapping = {
        int(bull_state): "Bull",
        int(bear_state): "Bear",
        int(crisis_state): "Crisis",
    }

    return mapping


# ============================================================
# Attach Regime Labels
# ============================================================

def create_regime_labels(
    states,
    mapping,
):
    """
    Convert numerical HMM states into economic regime labels.
    """

    regimes = states.map(
        mapping
    )

    regimes.name = "Regime"

    if regimes.isna().any():
        raise RuntimeError(
            "Some HMM states could not be mapped to regimes."
        )

    return regimes


# ============================================================
# Transition Matrix
# ============================================================

def build_transition_matrix(
    model,
    mapping,
):
    """
    Return the HMM transition-probability matrix with economic
    regime labels.
    """

    state_order = list(
        range(N_STATES)
    )

    labels = [
        mapping[state]
        for state in state_order
    ]

    transition_matrix = pd.DataFrame(
        model.transmat_,
        index=labels,
        columns=labels,
    )

    transition_matrix.index.name = "From"
    transition_matrix.columns.name = "To"

    return transition_matrix


# ============================================================
# Regime Diagnostics
# ============================================================

def print_regime_diagnostics(
    state_statistics,
    mapping,
    transition_matrix,
    regimes,
):
    """
    Print state interpretation and regime diagnostics.
    """

    print("\n" + "=" * 60)
    print("HMM STATE STATISTICS")
    print("=" * 60)

    display_statistics = (
        state_statistics.copy()
    )

    display_statistics["Regime"] = [
        mapping[int(state)]
        for state in display_statistics.index
    ]

    print(
        display_statistics.round(4)
    )

    print("\nState mapping:")

    for state in sorted(mapping):
        print(
            f"  State {state} -> "
            f"{mapping[state]}"
        )

    print("\n" + "=" * 60)
    print("TRANSITION PROBABILITY MATRIX")
    print("=" * 60)

    print(
        transition_matrix.round(4)
    )

    print("\n" + "=" * 60)
    print("REGIME FREQUENCIES")
    print("=" * 60)

    regime_counts = (
        regimes
        .value_counts()
    )

    regime_frequency = (
        regimes
        .value_counts(normalize=True)
    )

    regime_summary = pd.DataFrame(
        {
            "Observations": regime_counts,
            "Frequency": regime_frequency,
        }
    )

    regime_summary = regime_summary.reindex(
        [
            "Bull",
            "Bear",
            "Crisis",
        ]
    )

    print(
        regime_summary.round(4)
    )


# ============================================================
# Save HMM Results
# ============================================================

def save_regime_results(
    fit_results,
    state_statistics,
    mapping,
    transition_matrix,
    states,
    regimes,
):
    """
    Save exploratory HMM results to disk.
    """

    os.makedirs(
        DATA_DIR,
        exist_ok=True,
    )

    os.makedirs(
        RESULTS_DIR,
        exist_ok=True,
    )

    regime_output = pd.DataFrame(
        {
            "State": states,
            "Regime": regimes,
        }
    )

    regime_output.to_csv(
        os.path.join(
            DATA_DIR,
            "exploratory_regimes.csv",
        )
    )

    fit_results.to_csv(
        os.path.join(
            RESULTS_DIR,
            "hmm_initializations.csv",
        ),
        index=False,
    )

    statistics_output = (
        state_statistics.copy()
    )

    statistics_output["Regime"] = [
        mapping[int(state)]
        for state in statistics_output.index
    ]

    statistics_output.to_csv(
        os.path.join(
            RESULTS_DIR,
            "hmm_state_statistics.csv",
        )
    )

    transition_matrix.to_csv(
        os.path.join(
            RESULTS_DIR,
            "hmm_transition_matrix.csv",
        )
    )

    print("\nSaved HMM results:")
    print("  data/exploratory_regimes.csv")
    print("  results/hmm_initializations.csv")
    print("  results/hmm_state_statistics.csv")
    print("  results/hmm_transition_matrix.csv")


# ============================================================
# Regime Price Plot
# ============================================================

def plot_regimes(
    clean_data,
    regimes,
):
    """
    Plot NIFTY 50 with background bands representing the inferred
    exploratory market regime.
    """

    os.makedirs(
        FIGURES_DIR,
        exist_ok=True,
    )

    price = clean_data.loc[
        regimes.index,
        "Equity",
    ]

    fig, ax = plt.subplots(
        figsize=(15, 7)
    )

    ax.plot(
        price.index,
        price,
        linewidth=1.2,
        label="NIFTY 50",
    )

    regime_colors = {
        "Bull": "green",
        "Bear": "orange",
        "Crisis": "red",
    }

    start = 0

    for i in range(
        1,
        len(regimes) + 1,
    ):

        regime_changed = (
            i == len(regimes)
            or regimes.iloc[i]
            != regimes.iloc[start]
        )

        if regime_changed:

            regime = regimes.iloc[start]

            start_date = regimes.index[start]

            if i < len(regimes):
                end_date = regimes.index[i]
            else:
                end_date = regimes.index[-1]

            ax.axvspan(
                start_date,
                end_date,
                alpha=0.15,
                color=regime_colors[regime],
            )

            start = i

    ax.set_title(
        "NIFTY 50 with Exploratory HMM Market Regimes"
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("NIFTY 50")

    ax.grid(
        True,
        alpha=0.25,
    )

    # Create legend entries for regimes.

    for regime, color in regime_colors.items():

        ax.axvspan(
            price.index[0],
            price.index[0],
            color=color,
            alpha=0.15,
            label=regime,
        )

    ax.legend()

    fig.tight_layout()

    path = os.path.join(
        FIGURES_DIR,
        "hmm_regimes.png",
    )

    fig.savefig(
        path,
        dpi=150,
    )

    plt.close(fig)

    print(f"Saved: {path}")


# ============================================================
# Crisis Zoom Plot
# ============================================================

def plot_covid_regimes(
    clean_data,
    regimes,
):
    """
    Plot inferred HMM regimes around the 2020 COVID crash.
    """

    start_date = "2019-10-01"
    end_date = "2020-09-30"

    period_regimes = regimes.loc[
        start_date:end_date
    ]

    if period_regimes.empty:
        return

    price = clean_data.loc[
        period_regimes.index,
        "Equity",
    ]

    regime_colors = {
        "Bull": "green",
        "Bear": "orange",
        "Crisis": "red",
    }

    fig, ax = plt.subplots(
        figsize=(13, 6)
    )

    ax.plot(
        price.index,
        price,
        linewidth=1.3,
        label="NIFTY 50",
    )

    start = 0

    for i in range(
        1,
        len(period_regimes) + 1,
    ):

        regime_changed = (
            i == len(period_regimes)
            or period_regimes.iloc[i]
            != period_regimes.iloc[start]
        )

        if regime_changed:

            regime = period_regimes.iloc[start]

            start_time = period_regimes.index[start]

            if i < len(period_regimes):
                end_time = period_regimes.index[i]
            else:
                end_time = period_regimes.index[-1]

            ax.axvspan(
                start_time,
                end_time,
                alpha=0.18,
                color=regime_colors[regime],
            )

            start = i

    ax.set_title(
        "Exploratory HMM Regimes Around the 2020 COVID Crash"
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("NIFTY 50")

    ax.grid(
        True,
        alpha=0.25,
    )

    for regime, color in regime_colors.items():

        ax.axvspan(
            price.index[0],
            price.index[0],
            color=color,
            alpha=0.18,
            label=regime,
        )

    ax.legend()

    fig.tight_layout()

    path = os.path.join(
        FIGURES_DIR,
        "hmm_regimes_covid_2020.png",
    )

    fig.savefig(
        path,
        dpi=150,
    )

    plt.close(fig)

    print(f"Saved: {path}")


# ============================================================
# Complete Phase 3 Pipeline
# ============================================================

def build_exploratory_regime_model(
    clean_data,
    features,
):
    """
    Execute the complete exploratory HMM pipeline.

    Returns
    -------
    model
        Best fitted Gaussian HMM.

    scaler
        Full-sample exploratory StandardScaler.

    states : pd.Series
        Numerical HMM states.

    regimes : pd.Series
        Bull/Bear/Crisis labels.

    transition_matrix : pd.DataFrame
        HMM transition probabilities.

    state_statistics : pd.DataFrame
        Economic statistics for each state.
    """

    print("\nSelecting HMM features...")

    hmm_features = select_hmm_features(
        features
    )

    print(
        f"HMM observations: {len(hmm_features)}"
    )

    print(
        f"HMM dimensions:   {hmm_features.shape[1]}"
    )

    print("\nHMM features:")

    for column in hmm_features.columns:
        print(f"  {column}")

    (
        model,
        scaler,
        X,
        fit_results,
    ) = fit_best_hmm(
        hmm_features
    )

    print("\nDecoding hidden states using Viterbi...")

    states = decode_states(
        model,
        X,
        hmm_features,
    )

    state_statistics = (
        calculate_state_statistics(
            features,
            states,
        )
    )

    mapping = map_states_to_regimes(
        state_statistics
    )

    regimes = create_regime_labels(
        states,
        mapping,
    )

    transition_matrix = (
        build_transition_matrix(
            model,
            mapping,
        )
    )

    print_regime_diagnostics(
        state_statistics,
        mapping,
        transition_matrix,
        regimes,
    )

    save_regime_results(
        fit_results,
        state_statistics,
        mapping,
        transition_matrix,
        states,
        regimes,
    )

    plot_regimes(
        clean_data,
        regimes,
    )

    plot_covid_regimes(
        clean_data,
        regimes,
    )

    return (
        model,
        scaler,
        states,
        regimes,
        transition_matrix,
        state_statistics,
    )
