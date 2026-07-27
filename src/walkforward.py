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
    WALK_FORWARD_MIN_TRAIN,
    WALK_FORWARD_REFIT_FREQUENCY,
    WALK_FORWARD_RANDOM_SEEDS,
)


# ============================================================
# Fit HMM on Training Data Only
# ============================================================

def fit_training_hmm(
    train_features,
):
    """
    Fit a StandardScaler and Gaussian HMM using ONLY the supplied
    training observations.

    Multiple random initializations are attempted and the
    converged model with the highest training log-likelihood is
    retained.

    No future observations are used here.
    """

    scaler = StandardScaler()

    X_train = scaler.fit_transform(
        train_features
    )

    best_model = None
    best_score = -np.inf
    best_seed = None

    for seed in WALK_FORWARD_RANDOM_SEEDS:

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

                model.fit(X_train)

            if not model.monitor_.converged:
                continue

            score = model.score(
                X_train
            )

            if score > best_score:

                best_model = model
                best_score = score
                best_seed = seed

        except Exception:
            continue

    if best_model is None:

        raise RuntimeError(
            "No walk-forward HMM initialization converged."
        )

    return (
        best_model,
        scaler,
        X_train,
        best_score,
        best_seed,
    )


# ============================================================
# Training-Window State Statistics
# ============================================================

def calculate_training_state_statistics(
    model,
    X_train,
    train_features,
):
    """
    Decode the training sequence and calculate state statistics
    using ONLY information from the training window.

    These statistics are used to map anonymous HMM states to
    Bull/Bear/Crisis without using future data.
    """

    train_states = model.predict(
        X_train
    )

    state_data = train_features.copy()

    state_data["State"] = train_states

    rows = []

    for state in range(N_STATES):

        subset = state_data[
            state_data["State"] == state
        ]

        if subset.empty:

            raise RuntimeError(
                f"HMM state {state} has no training observations."
            )

        rows.append(
            {
                "State": state,
                "Observations": len(subset),
                "MeanReturn": subset[
                    "EquityReturn"
                ].mean(),
                "Momentum21": subset[
                    "Momentum_21"
                ].mean(),
                "Momentum63": subset[
                    "Momentum_63"
                ].mean(),
                "Volatility21": subset[
                    "Volatility_21"
                ].mean(),
                "MeanVIX": subset[
                    "VIX"
                ].mean(),
            }
        )

    statistics = pd.DataFrame(
        rows
    ).set_index("State")

    return statistics


# ============================================================
# State-to-Regime Mapping
# ============================================================

def map_training_states_to_regimes(
    state_statistics,
):
    """
    Map HMM state numbers to economic regime labels using only
    training-window statistics.

    Crisis:
        Highest average 21-observation volatility.

    Bull:
        Among the remaining states, highest average 63-observation
        momentum.

    Bear:
        Remaining state.
    """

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
        .loc[
            remaining_states,
            "Momentum63",
        ]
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
# Filtered State Probability
# ============================================================

def filtered_state_probability(
    model,
    scaler,
    history_features,
):
    """
    Compute the state probability for the LAST observation using
    only observations available through that date.

    This performs causal filtering rather than assigning the
    current day using a full-sample retrospective Viterbi path.

    Parameters
    ----------
    model
        HMM fitted on the most recent training window.

    scaler
        Scaler fitted on the same training window.

    history_features
        Feature observations beginning at the model's training
        start and ending on the day whose state is required.

    Returns
    -------
    probabilities : np.ndarray
        Posterior probabilities for the final observation.
    """

    X_history = scaler.transform(
        history_features[HMM_FEATURES]
    )

    probabilities = model.predict_proba(
        X_history
    )

    return probabilities[-1]


# ============================================================
# Walk-Forward Regime Detection
# ============================================================

def run_walk_forward(
    features,
):
    """
    Generate leakage-free walk-forward regime predictions.

    Procedure
    ---------
    1. Wait until WALK_FORWARD_MIN_TRAIN observations exist.

    2. On a refit date, train the scaler and HMM using observations
       strictly BEFORE that prediction date.

    3. Derive Bull/Bear/Crisis state mapping using only that
       training sample.

    4. Between refits, keep model parameters fixed.

    5. For each date, calculate the filtered state probability
       using data available through that date.

    The resulting regime series is suitable for subsequent
    out-of-sample backtesting, subject to the execution lag applied
    during portfolio construction.
    """

    hmm_features = features[
        HMM_FEATURES
    ].copy()

    if len(hmm_features) <= WALK_FORWARD_MIN_TRAIN:

        raise ValueError(
            "Not enough observations for walk-forward validation."
        )

    predictions = []

    refit_records = []

    current_model = None
    current_scaler = None
    current_mapping = None
    current_train_start = None

    total_predictions = (
        len(hmm_features)
        - WALK_FORWARD_MIN_TRAIN
    )

    print("\nRunning walk-forward regime detection...")

    print(
        f"Minimum training observations: "
        f"{WALK_FORWARD_MIN_TRAIN}"
    )

    print(
        f"Refit frequency: "
        f"{WALK_FORWARD_REFIT_FREQUENCY} observations"
    )

    print(
        f"Expected OOS predictions: "
        f"{total_predictions}"
    )

    refit_number = 0

    for i in range(
        WALK_FORWARD_MIN_TRAIN,
        len(hmm_features),
    ):

        prediction_date = (
            hmm_features.index[i]
        )

        should_refit = (
            current_model is None
            or (
                i - WALK_FORWARD_MIN_TRAIN
            ) % WALK_FORWARD_REFIT_FREQUENCY == 0
        )

        if should_refit:

            # IMPORTANT:
            # iloc[:i] excludes observation i.
            #
            # Therefore the current prediction date is never
            # included in model fitting.

            train_features = (
                hmm_features.iloc[:i]
            )

            (
                current_model,
                current_scaler,
                X_train,
                training_score,
                best_seed,
            ) = fit_training_hmm(
                train_features
            )

            state_statistics = (
                calculate_training_state_statistics(
                    current_model,
                    X_train,
                    train_features,
                )
            )

            current_mapping = (
                map_training_states_to_regimes(
                    state_statistics
                )
            )

            current_train_start = (
                train_features.index[0]
            )

            refit_number += 1

            refit_records.append(
                {
                    "RefitNumber": refit_number,
                    "PredictionDate": prediction_date,
                    "TrainStart": train_features.index[0],
                    "TrainEnd": train_features.index[-1],
                    "TrainObservations": len(train_features),
                    "BestSeed": best_seed,
                    "TrainingLogLikelihood": training_score,
                    "BullState": next(
                        state
                        for state, regime
                        in current_mapping.items()
                        if regime == "Bull"
                    ),
                    "BearState": next(
                        state
                        for state, regime
                        in current_mapping.items()
                        if regime == "Bear"
                    ),
                    "CrisisState": next(
                        state
                        for state, regime
                        in current_mapping.items()
                        if regime == "Crisis"
                    ),
                }
            )

            print(
                f"Refit {refit_number:>3} | "
                f"Predict {prediction_date.date()} | "
                f"Train through "
                f"{train_features.index[-1].date()} | "
                f"N={len(train_features)} | "
                f"Seed={best_seed}"
            )

        # ----------------------------------------------------
        # Causal state inference
        # ----------------------------------------------------
        #
        # We use observations from the beginning of the model's
        # training history through the CURRENT date.
        #
        # Model parameters remain fixed between refits.
        #
        # The current observation influences its own filtered
        # state probability, but future observations do not.

        history_features = (
            hmm_features.loc[
                current_train_start:
                prediction_date
            ]
        )

        probabilities = (
            filtered_state_probability(
                current_model,
                current_scaler,
                history_features,
            )
        )

        state = int(
            np.argmax(probabilities)
        )

        regime = current_mapping[
            state
        ]

        predictions.append(
            {
                "Date": prediction_date,
                "State": state,
                "Regime": regime,
                "BullProbability": probabilities[
                    next(
                        s
                        for s, r
                        in current_mapping.items()
                        if r == "Bull"
                    )
                ],
                "BearProbability": probabilities[
                    next(
                        s
                        for s, r
                        in current_mapping.items()
                        if r == "Bear"
                    )
                ],
                "CrisisProbability": probabilities[
                    next(
                        s
                        for s, r
                        in current_mapping.items()
                        if r == "Crisis"
                    )
                ],
                "RefitNumber": refit_number,
            }
        )

    predictions = pd.DataFrame(
        predictions
    ).set_index("Date")

    refit_history = pd.DataFrame(
        refit_records
    )

    return (
        predictions,
        refit_history,
    )


# ============================================================
# Leakage Checks
# ============================================================

def validate_walk_forward(
    features,
    predictions,
    refit_history,
):
    """
    Perform explicit sanity checks on the walk-forward output.
    """

    print("\n" + "=" * 60)
    print("WALK-FORWARD VALIDATION")
    print("=" * 60)

    if predictions.empty:
        raise RuntimeError(
            "Walk-forward prediction set is empty."
        )

    if predictions.isna().any().any():
        raise RuntimeError(
            "Walk-forward predictions contain missing values."
        )

    probability_columns = [
        "BullProbability",
        "BearProbability",
        "CrisisProbability",
    ]

    probability_sum = (
        predictions[
            probability_columns
        ].sum(axis=1)
    )

    max_probability_error = (
        probability_sum - 1.0
    ).abs().max()

    print(
        f"\nMaximum probability-sum error: "
        f"{max_probability_error:.10f}"
    )

    if max_probability_error > 1e-6:

        raise RuntimeError(
            "Regime probabilities do not sum to one."
        )

    invalid_refits = (
        pd.to_datetime(
            refit_history["TrainEnd"]
        )
        >=
        pd.to_datetime(
            refit_history["PredictionDate"]
        )
    )

    if invalid_refits.any():

        raise RuntimeError(
            "Lookahead detected: training data reaches or exceeds "
            "the prediction date."
        )

    print(
        "Leakage check: PASS "
        "(every training window ends before prediction date)"
    )

    expected_first_position = (
        WALK_FORWARD_MIN_TRAIN
    )

    expected_first_date = (
        features[
            HMM_FEATURES
        ].index[
            expected_first_position
        ]
    )

    actual_first_date = (
        predictions.index[0]
    )

    print(
        f"Expected first OOS date: "
        f"{expected_first_date.date()}"
    )

    print(
        f"Actual first OOS date:   "
        f"{actual_first_date.date()}"
    )

    if expected_first_date != actual_first_date:

        raise RuntimeError(
            "Unexpected first walk-forward prediction date."
        )

    print("\nRegime counts:")

    print(
        predictions["Regime"]
        .value_counts()
        .reindex(
            [
                "Bull",
                "Bear",
                "Crisis",
            ]
        )
    )

    print("\nRegime frequencies:")

    print(
        predictions["Regime"]
        .value_counts(normalize=True)
        .reindex(
            [
                "Bull",
                "Bear",
                "Crisis",
            ]
        )
        .round(4)
    )

    print("\nAverage regime probabilities:")

    print(
        predictions[
            probability_columns
        ]
        .mean()
        .round(4)
    )

    print("\nFirst 10 OOS predictions:")

    print(
        predictions.head(10)
    )

    print("\nLast 10 OOS predictions:")

    print(
        predictions.tail(10)
    )


# ============================================================
# Save Results
# ============================================================

def save_walk_forward_results(
    predictions,
    refit_history,
):
    """
    Save walk-forward regime predictions and refit metadata.
    """

    os.makedirs(
        DATA_DIR,
        exist_ok=True,
    )

    os.makedirs(
        RESULTS_DIR,
        exist_ok=True,
    )

    predictions.to_csv(
        os.path.join(
            DATA_DIR,
            "walkforward_regimes.csv",
        )
    )

    refit_history.to_csv(
        os.path.join(
            RESULTS_DIR,
            "walkforward_refits.csv",
        ),
        index=False,
    )

    print("\nSaved walk-forward results:")
    print("  data/walkforward_regimes.csv")
    print("  results/walkforward_refits.csv")


# ============================================================
# Walk-Forward Regime Plot
# ============================================================

def plot_walk_forward_regimes(
    clean_data,
    predictions,
):
    """
    Plot NIFTY 50 with leakage-free walk-forward regime bands.
    """

    os.makedirs(
        FIGURES_DIR,
        exist_ok=True,
    )

    regimes = predictions[
        "Regime"
    ]

    price = clean_data.loc[
        regimes.index,
        "Equity",
    ]

    regime_colors = {
        "Bull": "green",
        "Bear": "orange",
        "Crisis": "red",
    }

    fig, ax = plt.subplots(
        figsize=(15, 7)
    )

    ax.plot(
        price.index,
        price,
        linewidth=1.2,
        label="NIFTY 50",
    )

    start = 0

    for i in range(
        1,
        len(regimes) + 1,
    ):

        changed = (
            i == len(regimes)
            or regimes.iloc[i]
            != regimes.iloc[start]
        )

        if changed:

            regime = regimes.iloc[
                start
            ]

            start_date = regimes.index[
                start
            ]

            if i < len(regimes):

                end_date = regimes.index[
                    i
                ]

            else:

                end_date = regimes.index[
                    -1
                ]

            ax.axvspan(
                start_date,
                end_date,
                color=regime_colors[
                    regime
                ],
                alpha=0.15,
            )

            start = i

    ax.set_title(
        "NIFTY 50 with Walk-Forward HMM Regimes"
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
            alpha=0.15,
            label=regime,
        )

    ax.legend()

    fig.tight_layout()

    path = os.path.join(
        FIGURES_DIR,
        "walkforward_regimes.png",
    )

    fig.savefig(
        path,
        dpi=150,
    )

    plt.close(fig)

    print(f"Saved: {path}")


# ============================================================
# COVID Walk-Forward Plot
# ============================================================

def plot_walk_forward_covid(
    clean_data,
    predictions,
):
    """
    Zoom into the COVID period using only walk-forward regimes.
    """

    start_date = "2019-10-01"
    end_date = "2020-09-30"

    period = predictions.loc[
        start_date:end_date
    ]

    if period.empty:
        return

    regimes = period[
        "Regime"
    ]

    price = clean_data.loc[
        regimes.index,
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
        len(regimes) + 1,
    ):

        changed = (
            i == len(regimes)
            or regimes.iloc[i]
            != regimes.iloc[start]
        )

        if changed:

            regime = regimes.iloc[
                start
            ]

            start_time = regimes.index[
                start
            ]

            if i < len(regimes):

                end_time = regimes.index[
                    i
                ]

            else:

                end_time = regimes.index[
                    -1
                ]

            ax.axvspan(
                start_time,
                end_time,
                color=regime_colors[
                    regime
                ],
                alpha=0.18,
            )

            start = i

    ax.set_title(
        "Walk-Forward HMM Regimes Around COVID-19"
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
        "walkforward_regimes_covid_2020.png",
    )

    fig.savefig(
        path,
        dpi=150,
    )

    plt.close(fig)

    print(f"Saved: {path}")


# ============================================================
# Complete Phase 4 Pipeline
# ============================================================

def build_walk_forward_regimes(
    clean_data,
    features,
):
    """
    Execute the complete Phase 4 walk-forward regime pipeline.
    """

    (
        predictions,
        refit_history,
    ) = run_walk_forward(
        features
    )

    validate_walk_forward(
        features,
        predictions,
        refit_history,
    )

    save_walk_forward_results(
        predictions,
        refit_history,
    )

    plot_walk_forward_regimes(
        clean_data,
        predictions,
    )

    plot_walk_forward_covid(
        clean_data,
        predictions,
    )

    return (
        predictions,
        refit_history,
    )
