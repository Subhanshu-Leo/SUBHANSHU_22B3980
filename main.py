from src.data import build_dataset
from src.features import build_feature_dataset
from src.regime import build_exploratory_regime_model
from src.walkforward import build_walk_forward_regimes
from src.portfolio import build_portfolio_backtest
from src.diagnostics import run_diagnostics
from src.robustness import run_robustness_analysis
from src.statistical import run_statistical_analysis
from src.interpretation import build_final_interpretation
from src.reporting import build_final_report


def main():

    print("=" * 60)
    print("SUMMER OF QUANT")
    print("Regime-Aware Portfolio Allocation")
    print("=" * 60)

    # ========================================================
    # Phase 1
    # ========================================================

    print("\nPHASE 1: DATA ACQUISITION AND EXPLORATION")

    clean_data, returns = build_dataset()

    print("\n" + "=" * 60)
    print("PHASE 1 COMPLETE")
    print("=" * 60)

    print(
        f"\nClean market observations: "
        f"{len(clean_data)}"
    )

    print(
        f"Return observations:       "
        f"{len(returns)}"
    )

    # ========================================================
    # Phase 2
    # ========================================================

    print("\n" + "=" * 60)
    print("PHASE 2: FEATURE ENGINEERING")
    print("=" * 60)

    features = build_feature_dataset(
        clean_data
    )

    print("\n" + "=" * 60)
    print("PHASE 2 COMPLETE")
    print("=" * 60)

    print(
        f"\nHMM-ready observations: "
        f"{len(features)}"
    )

    print(
        f"Engineered features:    "
        f"{features.shape[1]}"
    )

    # ========================================================
    # Phase 3
    # ========================================================

    print("\n" + "=" * 60)
    print("PHASE 3: EXPLORATORY HIDDEN MARKOV MODEL")
    print("=" * 60)

    (
        model,
        scaler,
        states,
        regimes,
        transition_matrix,
        state_statistics,
    ) = build_exploratory_regime_model(
        clean_data,
        features,
    )

    print("\n" + "=" * 60)
    print("PHASE 3 COMPLETE")
    print("=" * 60)

    print(
        f"\nExploratory regime observations: "
        f"{len(regimes)}"
    )

    # ========================================================
    # Phase 4
    # ========================================================

    print("\n" + "=" * 60)
    print("PHASE 4: WALK-FORWARD REGIME DETECTION")
    print("=" * 60)

    (
        walkforward_regimes,
        refit_history,
    ) = build_walk_forward_regimes(
        clean_data,
        features,
    )

    print("\n" + "=" * 60)
    print("PHASE 4 COMPLETE")
    print("=" * 60)

    print(
        f"\nOut-of-sample regime observations: "
        f"{len(walkforward_regimes)}"
    )

    print(
        f"HMM refits: "
        f"{len(refit_history)}"
    )

    # ========================================================
    # Phase 5
    # ========================================================

    print("\n" + "=" * 60)
    print("PHASE 5: REGIME-DEPENDENT PORTFOLIO BACKTEST")
    print("=" * 60)

    (
        asset_returns,
        weights,
        rebalances,
        strategy_results,
        benchmarks,
        performance_summary,
    ) = build_portfolio_backtest(
        clean_data,
        walkforward_regimes,
    )

    print("\n" + "=" * 60)
    print("PHASE 5 COMPLETE")
    print("=" * 60)

    print(
        f"\nBacktest observations: "
        f"{len(strategy_results)}"
    )

    print(
        f"Portfolio optimizations: "
        f"{len(rebalances)}"
    )

    # ========================================================
    # Phase 6A
    # ========================================================

    print("\n" + "=" * 60)
    print("PHASE 6A: STRATEGY DIAGNOSTICS")
    print("=" * 60)

    diagnostics = run_diagnostics(
        clean_data,
        walkforward_regimes,
        weights,
        rebalances,
        strategy_results,
        benchmarks,
    )

    # ========================================================
    # Phase 6B
    # ========================================================

    print("\n" + "=" * 60)
    print("PHASE 6B: ABLATION AND ROBUSTNESS")
    print("=" * 60)

    robustness = run_robustness_analysis(
        asset_returns,
        walkforward_regimes,
        strategy_results,
    )

    # ========================================================
    # Phase 7A
    # ========================================================

    print("\n" + "=" * 60)
    print("PHASE 7A: STATISTICAL EVALUATION")
    print("=" * 60)

    statistical = run_statistical_analysis(
        strategy_results,
        benchmarks,
        robustness,
    )

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE THROUGH PHASE 7A")
    print("=" * 60)

    print(
        "\nNext phase: "
        "Final interpretation, reporting, and project packaging"
    )
        # ========================================================
    # Phase 7B
    # ========================================================

    print("\n" + "=" * 60)
    print("PHASE 7B: FINAL RESEARCH INTERPRETATION")
    print("=" * 60)

    interpretation = build_final_interpretation()

    # ========================================================
    # Phase 7C
    # ========================================================

    print("\n" + "=" * 60)
    print("PHASE 7C: FINAL REPORTING AND PROJECT PACKAGING")
    print("=" * 60)

    final_report = build_final_report()

    # ========================================================
    # Project Complete
    # ========================================================

    print("\n" + "=" * 60)
    print("SUMMER OF QUANT PROJECT COMPLETE")
    print("=" * 60)

    print(
        "\nFull pipeline:"
        "\nData"
        " -> Features"
        " -> HMM"
        " -> Walk-Forward"
        " -> Optimization"
        " -> Backtest"
        " -> Diagnostics"
        " -> Robustness"
        " -> Statistical Evaluation"
        " -> Interpretation"
        " -> Reporting"
    )

if __name__ == "__main__":
    main()