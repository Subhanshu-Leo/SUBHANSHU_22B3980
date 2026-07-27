# src/interpretation.py

from pathlib import Path
import pandas as pd


RESULTS_DIR = Path("results")


def _safe_read_csv(path, index_col=None):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}\n"
            "Run the earlier phases of the pipeline first."
        )

    return pd.read_csv(path, index_col=index_col)


def _pct(x):
    return f"{100 * x:.2f}%"


def _num(x):
    return f"{x:.4f}"


def build_final_interpretation():

    print("\n" + "=" * 60)
    print("PHASE 7B: FINAL RESEARCH INTERPRETATION")
    print("=" * 60)

    # --------------------------------------------------------
    # Load results
    # --------------------------------------------------------

    performance = _safe_read_csv(
        RESULTS_DIR / "performance_summary.csv",
        index_col=0,
    )

    robustness = _safe_read_csv(
        RESULTS_DIR / "robustness_summary.csv",
        index_col=0,
    )

    statistical = _safe_read_csv(
        RESULTS_DIR / "statistical_paired_comparisons.csv"
    )

    stress = _safe_read_csv(
        RESULTS_DIR / "stress_period_summary.csv"
    )

    regime_weights = _safe_read_csv(
        RESULTS_DIR / "regime_mean_weights.csv",
        index_col=0,
    )

    response_delays = _safe_read_csv(
        RESULTS_DIR / "regime_response_delay_summary.csv"
    )

    # --------------------------------------------------------
    # Main strategy results
    # --------------------------------------------------------

    dynamic = performance.loc["Dynamic_Net"]
    static = performance.loc["Static_60_40"]
    equal = performance.loc["EqualWeight"]

    no_regime = robustness.loc["NoRegime_21d_5bps"]

    # --------------------------------------------------------
    # Helper for paired statistical comparison
    # --------------------------------------------------------

    def get_comparison(comparison, metric):

        row = statistical[
            (statistical["Comparison"] == comparison)
            & (statistical["Metric"] == metric)
        ]

        if len(row) != 1:
            raise ValueError(
                f"Could not uniquely identify comparison: "
                f"{comparison}, {metric}"
            )

        return row.iloc[0]

    static_vol = get_comparison(
        "Static60_40",
        "AnnualVolatility",
    )

    static_sharpe = get_comparison(
        "Static60_40",
        "Sharpe",
    )

    static_drawdown = get_comparison(
        "Static60_40",
        "MaxDrawdown",
    )

    equal_sharpe = get_comparison(
        "EqualWeight",
        "Sharpe",
    )

    equal_drawdown = get_comparison(
        "EqualWeight",
        "MaxDrawdown",
    )

    no_regime_sharpe = get_comparison(
        "NoRegime",
        "Sharpe",
    )

    no_regime_drawdown = get_comparison(
        "NoRegime",
        "MaxDrawdown",
    )

    # --------------------------------------------------------
    # Print headline performance
    # --------------------------------------------------------

    print("\nHEADLINE PERFORMANCE")
    print("-" * 60)

    headline = pd.DataFrame(
        {
            "DynamicNet": dynamic,
            "Static60_40": static,
            "EqualWeight": equal,
        }
    ).T

    columns = [
        "AnnualReturn",
        "AnnualVolatility",
        "Sharpe",
        "Sortino",
        "MaxDrawdown",
        "Calmar",
        "Turnover",
    ]

    print(
        headline[
            [c for c in columns if c in headline.columns]
        ].round(4)
    )

    # --------------------------------------------------------
    # Research question 1
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("RQ1: DOES THE DYNAMIC STRATEGY BEAT STATIC 60/40?")
    print("=" * 60)

    print(
        f"\nAnnual return:"
        f"\n  DynamicNet: {_pct(dynamic['AnnualReturn'])}"
        f"\n  Static60_40: {_pct(static['AnnualReturn'])}"
    )

    print(
        f"\nAnnual volatility:"
        f"\n  DynamicNet: {_pct(dynamic['AnnualVolatility'])}"
        f"\n  Static60_40: {_pct(static['AnnualVolatility'])}"
    )

    print(
        f"\nSharpe:"
        f"\n  DynamicNet: {_num(dynamic['Sharpe'])}"
        f"\n  Static60_40: {_num(static['Sharpe'])}"
    )

    print(
        f"\nMax drawdown:"
        f"\n  DynamicNet: {_pct(dynamic['MaxDrawdown'])}"
        f"\n  Static60_40: {_pct(static['MaxDrawdown'])}"
    )

    print("\nStatistical evidence:")

    print(
        f"  Volatility difference CI: "
        f"[{static_vol['CI_Lower']:.4f}, "
        f"{static_vol['CI_Upper']:.4f}]"
    )

    print(
        f"  Sharpe difference CI: "
        f"[{static_sharpe['CI_Lower']:.4f}, "
        f"{static_sharpe['CI_Upper']:.4f}]"
    )

    print(
        f"  Drawdown difference CI: "
        f"[{static_drawdown['CI_Lower']:.4f}, "
        f"{static_drawdown['CI_Upper']:.4f}]"
    )

    print(
        "\nInterpretation:\n"
        "The regime-aware strategy does not dominate static 60/40 "
        "on raw return. Its strongest advantage is risk control. "
        "The reduction in annual volatility is statistically clear "
        "at the 95% level. Sharpe and maximum-drawdown improvements "
        "are economically meaningful in the realized sample, but "
        "their bootstrap confidence intervals include zero."
    )

    # --------------------------------------------------------
    # Research question 2
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("RQ2: DOES THE STRATEGY BEAT EQUAL WEIGHT?")
    print("=" * 60)

    print(
        f"\nAnnual return:"
        f"\n  DynamicNet: {_pct(dynamic['AnnualReturn'])}"
        f"\n  EqualWeight: {_pct(equal['AnnualReturn'])}"
    )

    print(
        f"\nSharpe:"
        f"\n  DynamicNet: {_num(dynamic['Sharpe'])}"
        f"\n  EqualWeight: {_num(equal['Sharpe'])}"
    )

    print(
        f"\nMax drawdown:"
        f"\n  DynamicNet: {_pct(dynamic['MaxDrawdown'])}"
        f"\n  EqualWeight: {_pct(equal['MaxDrawdown'])}"
    )

    print(
        f"\nSharpe difference CI: "
        f"[{equal_sharpe['CI_Lower']:.4f}, "
        f"{equal_sharpe['CI_Upper']:.4f}]"
    )

    print(
        f"Drawdown difference CI: "
        f"[{equal_drawdown['CI_Lower']:.4f}, "
        f"{equal_drawdown['CI_Upper']:.4f}]"
    )

    print(
        "\nInterpretation:\n"
        "Equal weight produces higher unconditional return and Sharpe "
        "in the observed sample. DynamicNet experiences a smaller "
        "maximum drawdown, but the paired bootstrap does not establish "
        "a statistically clear difference at the 95% level. Therefore "
        "the dynamic strategy cannot be claimed to dominate the "
        "equal-weight benchmark."
    )

    # --------------------------------------------------------
    # Research question 3
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("RQ3: DOES REGIME CONDITIONING ITSELF ADD VALUE?")
    print("=" * 60)

    print(
        f"\nDynamicNet:"
        f"\n  Annual return: {_pct(dynamic['AnnualReturn'])}"
        f"\n  Sharpe: {_num(dynamic['Sharpe'])}"
        f"\n  Max drawdown: {_pct(dynamic['MaxDrawdown'])}"
        f"\n  Turnover: {_num(dynamic['Turnover'])}"
    )

    print(
        f"\nNoRegime:"
        f"\n  Annual return: {_pct(no_regime['AnnualReturn'])}"
        f"\n  Sharpe: {_num(no_regime['Sharpe'])}"
        f"\n  Max drawdown: {_pct(no_regime['MaxDrawdown'])}"
        f"\n  Turnover: {_num(no_regime['Turnover'])}"
    )

    print(
        f"\nSharpe difference CI: "
        f"[{no_regime_sharpe['CI_Lower']:.4f}, "
        f"{no_regime_sharpe['CI_Upper']:.4f}]"
    )

    print(
        f"Drawdown difference CI: "
        f"[{no_regime_drawdown['CI_Lower']:.4f}, "
        f"{no_regime_drawdown['CI_Upper']:.4f}]"
    )

    turnover_ratio = (
        dynamic["Turnover"]
        / no_regime["Turnover"]
    )

    print(
        f"\nRegime-aware turnover / NoRegime turnover: "
        f"{turnover_ratio:.2f}x"
    )

    print(
        "\nInterpretation:\n"
        "Regime conditioning changes the portfolio's risk profile, "
        "but its incremental value over a regime-agnostic optimizer "
        "is not statistically established. The realized strategy has "
        "a smaller drawdown and slightly higher annual return, but a "
        "slightly lower Sharpe ratio and substantially greater turnover."
    )

    # --------------------------------------------------------
    # Regime behavior
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("REGIME-DEPENDENT PORTFOLIO BEHAVIOR")
    print("=" * 60)

    print("\nMean optimizer weights:")
    print(regime_weights.round(4))

    print(
        "\nInterpretation:\n"
        "The optimizer behaves economically consistently with the "
        "inferred regimes. Bull states carry substantial risky-asset "
        "exposure, Bear states shift toward fixed income, and Crisis "
        "states become overwhelmingly defensive."
    )

    # --------------------------------------------------------
    # Stress periods
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("STRESS-PERIOD EVIDENCE")
    print("=" * 60)

    print(stress.round(4).to_string(index=False))

    print(
        "\nInterpretation:\n"
        "The strategy's primary practical benefit appears during "
        "stressed markets. It substantially reduces drawdowns relative "
        "to static 60/40 during both the COVID-19 shock and the 2022 "
        "stress episode, although equal weight remains a strong "
        "benchmark and no universal dominance is observed."
    )

    # --------------------------------------------------------
    # Response delay
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("REGIME RESPONSE DELAY")
    print("=" * 60)

    print(response_delays.round(4).to_string(index=False))

    print(
        "\nInterpretation:\n"
        "Periodic rebalancing creates a delay between regime detection "
        "and portfolio adjustment. This limits responsiveness but also "
        "reduces unnecessary trading. Earlier robustness experiments "
        "show that forcing additional regime-change rebalances improves "
        "some drawdown outcomes while sharply increasing turnover and "
        "reducing overall Sharpe."
    )

    # --------------------------------------------------------
    # Final conclusions
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("FINAL RESEARCH CONCLUSIONS")
    print("=" * 60)

    conclusions = [
        (
            "1. Hidden market regimes can be inferred in a strictly "
            "walk-forward framework without using future observations."
        ),
        (
            "2. Regime-dependent optimization produces economically "
            "interpretable allocations: aggressive in Bull regimes and "
            "strongly defensive during Crisis regimes."
        ),
        (
            "3. Relative to static 60/40, the dynamic strategy produces "
            "substantially lower realized volatility and drawdown."
        ),
        (
            "4. The volatility reduction relative to static 60/40 is "
            "statistically clear at the 95% level."
        ),
        (
            "5. Improvements in Sharpe, Calmar, and maximum drawdown "
            "relative to static 60/40 are not statistically conclusive "
            "under the moving-block bootstrap."
        ),
        (
            "6. Equal weight remains a strong benchmark and achieves "
            "higher unconditional return and Sharpe in this sample."
        ),
        (
            "7. Regime awareness does not statistically dominate the "
            "regime-agnostic optimizer."
        ),
        (
            "8. Increased regime responsiveness creates a tradeoff "
            "between downside protection, turnover, transaction costs, "
            "and risk-adjusted performance."
        ),
        (
            "9. The evidence therefore supports regime-aware allocation "
            "primarily as a risk-management framework rather than as a "
            "guaranteed return-enhancement mechanism."
        ),
    ]

    for conclusion in conclusions:
        print(conclusion)

    # --------------------------------------------------------
    # Limitations
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("LIMITATIONS")
    print("=" * 60)

    limitations = [
        "The analysis uses only three Indian asset classes.",
        "The HMM assumes a fixed three-state latent structure.",
        "Gaussian HMM emissions may not fully capture fat-tailed market returns.",
        "Transaction costs are simplified and do not model market impact.",
        "The strategy uses daily observations rather than intraday information.",
        "Portfolio constraints and objectives are design choices.",
        "Regime labels are latent statistical states, not objectively observed economic states.",
        "The sample contains a limited number of extreme crisis episodes.",
        "Results are specific to the chosen assets, period, features, and implementation.",
    ]

    for i, limitation in enumerate(limitations, start=1):
        print(f"{i}. {limitation}")

    # --------------------------------------------------------
    # Save interpretation
    # --------------------------------------------------------

    output = pd.DataFrame(
        {
            "Section": [
                "PrimaryFinding",
                "StaticBenchmark",
                "EqualWeightBenchmark",
                "RegimeAblation",
                "StressBehavior",
                "FinalConclusion",
            ],
            "Interpretation": [
                (
                    "Regime-aware allocation primarily improves "
                    "portfolio risk characteristics rather than raw return."
                ),
                (
                    "DynamicNet substantially reduces volatility and "
                    "drawdown relative to static 60/40."
                ),
                (
                    "Equal weight remains highly competitive and achieves "
                    "higher unconditional Sharpe in the observed sample."
                ),
                (
                    "The incremental benefit of regime conditioning over "
                    "a regime-agnostic optimizer is statistically inconclusive."
                ),
                (
                    "Dynamic allocation exhibits its strongest practical "
                    "advantages during stressed market periods."
                ),
                (
                    "Regime-aware allocation is best interpreted as a "
                    "dynamic risk-management framework rather than a "
                    "universally superior return-generating strategy."
                ),
            ],
        }
    )

    output.to_csv(
        RESULTS_DIR / "final_interpretation.csv",
        index=False,
    )

    print(
        "\nSaved: results/final_interpretation.csv"
    )

    print("\n" + "=" * 60)
    print("PHASE 7B COMPLETE")
    print("=" * 60)

    return output