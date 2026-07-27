# src/reporting.py

from pathlib import Path
import pandas as pd


RESULTS_DIR = Path("results")


def _read(path, index_col=None):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Missing required file: {path}\n"
            "Run the previous pipeline phases first."
        )

    return pd.read_csv(
        path,
        index_col=index_col,
    )


def build_final_report():

    print("\n" + "=" * 60)
    print("PHASE 7C: FINAL REPORTING AND PROJECT PACKAGING")
    print("=" * 60)

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ========================================================
    # Load results
    # ========================================================

    performance = _read(
        RESULTS_DIR / "performance_summary.csv",
        index_col=0,
    )

    robustness = _read(
        RESULTS_DIR / "robustness_summary.csv",
        index_col=0,
    )

    interpretation = _read(
        RESULTS_DIR / "final_interpretation.csv"
    )

    # ========================================================
    # Extract strategies
    # ========================================================

    dynamic = performance.loc["Dynamic_Net"]
    static = performance.loc["Static_60_40"]
    equal = performance.loc["EqualWeight"]

    no_regime = robustness.loc[
        "NoRegime_21d_5bps"
    ]

    # ========================================================
    # Final performance table
    # ========================================================

    rows = []

    strategies = [
        ("RegimeAware", dynamic),
        ("Static60_40", static),
        ("EqualWeight", equal),
        ("RegimeAgnostic", no_regime),
    ]

    for name, row in strategies:

        rows.append(
            {
                "Strategy": name,
                "AnnualReturn": row["AnnualReturn"],
                "AnnualVolatility": row["AnnualVolatility"],
                "Sharpe": row["Sharpe"],
                "Sortino": row["Sortino"],
                "MaxDrawdown": row["MaxDrawdown"],
                "Calmar": row["Calmar"],
                "Turnover": row["Turnover"],
            }
        )

    final_table = pd.DataFrame(rows)

    final_table.to_csv(
        RESULTS_DIR
        / "final_performance_table.csv",
        index=False,
    )

    print("\nFINAL PERFORMANCE TABLE")
    print("-" * 60)

    print(
        final_table
        .round(4)
        .to_string(index=False)
    )

    print(
        "\nSaved: "
        "results/final_performance_table.csv"
    )

    # ========================================================
    # Generate research summary
    # ========================================================

    summary_lines = [
        "SUMMER OF QUANT",
        "Regime-Aware Portfolio Allocation",
        "=" * 60,
        "",
        "RESEARCH QUESTION",
        "-" * 60,
        "",
        (
            "Can latent market regimes inferred from Indian financial "
            "data be used to dynamically allocate capital across equity, "
            "gold, and fixed income while improving portfolio risk "
            "characteristics relative to static allocation strategies?"
        ),
        "",
        "",
        "METHODOLOGY",
        "-" * 60,
        "",
        (
            "The project constructs an India-focused multi-asset "
            "portfolio using equity, gold, and fixed income."
        ),
        "",
        (
            "India VIX is included as an observable indicator of "
            "market stress."
        ),
        "",
        "The regime feature set contains:",
        "",
        "- Daily equity return",
        "- 5-day momentum",
        "- 21-day momentum",
        "- 63-day momentum",
        "- 21-day realized volatility",
        "- 63-day realized volatility",
        "- India VIX",
        "",
        (
            "A three-state Gaussian Hidden Markov Model is used to "
            "infer latent Bull, Bear, and Crisis market regimes."
        ),
        "",
        (
            "Regime inference is evaluated through walk-forward "
            "validation. The feature scaler and HMM are fitted using "
            "only information available before each out-of-sample "
            "prediction period."
        ),
        "",
        (
            "Portfolio weights are selected through convex optimization "
            "using regime-dependent objectives."
        ),
        "",
        (
            "The backtest incorporates transaction costs and compares "
            "the regime-aware strategy against static 60/40, equal "
            "weight, and regime-agnostic optimization."
        ),
        "",
        "",
        "MAIN RESULTS",
        "-" * 60,
        "",
        (
            f"Regime-aware annual return: "
            f"{dynamic['AnnualReturn']:.2%}"
        ),
        (
            f"Regime-aware annual volatility: "
            f"{dynamic['AnnualVolatility']:.2%}"
        ),
        (
            f"Regime-aware Sharpe ratio: "
            f"{dynamic['Sharpe']:.4f}"
        ),
        (
            f"Regime-aware Sortino ratio: "
            f"{dynamic['Sortino']:.4f}"
        ),
        (
            f"Regime-aware maximum drawdown: "
            f"{dynamic['MaxDrawdown']:.2%}"
        ),
        (
            f"Regime-aware Calmar ratio: "
            f"{dynamic['Calmar']:.4f}"
        ),
        "",
        (
            f"Static 60/40 annual return: "
            f"{static['AnnualReturn']:.2%}"
        ),
        (
            f"Static 60/40 annual volatility: "
            f"{static['AnnualVolatility']:.2%}"
        ),
        (
            f"Static 60/40 Sharpe ratio: "
            f"{static['Sharpe']:.4f}"
        ),
        (
            f"Static 60/40 maximum drawdown: "
            f"{static['MaxDrawdown']:.2%}"
        ),
        "",
        (
            f"Equal-weight annual return: "
            f"{equal['AnnualReturn']:.2%}"
        ),
        (
            f"Equal-weight annual volatility: "
            f"{equal['AnnualVolatility']:.2%}"
        ),
        (
            f"Equal-weight Sharpe ratio: "
            f"{equal['Sharpe']:.4f}"
        ),
        (
            f"Equal-weight maximum drawdown: "
            f"{equal['MaxDrawdown']:.2%}"
        ),
        "",
        (
            f"Regime-agnostic annual return: "
            f"{no_regime['AnnualReturn']:.2%}"
        ),
        (
            f"Regime-agnostic annual volatility: "
            f"{no_regime['AnnualVolatility']:.2%}"
        ),
        (
            f"Regime-agnostic Sharpe ratio: "
            f"{no_regime['Sharpe']:.4f}"
        ),
        (
            f"Regime-agnostic maximum drawdown: "
            f"{no_regime['MaxDrawdown']:.2%}"
        ),
        "",
        (
            "The regime-aware portfolio does not universally dominate "
            "simpler benchmarks on raw return or Sharpe ratio."
        ),
        "",
        (
            "Its strongest empirical advantage is downside-risk "
            "control relative to static 60/40."
        ),
        "",
        "",
        "STATISTICAL EVIDENCE",
        "-" * 60,
        "",
        (
            "Performance uncertainty is evaluated using a moving-block "
            "bootstrap designed to preserve short-range temporal "
            "dependence in portfolio returns."
        ),
        "",
        (
            "The Phase 7A experiment uses 5,000 bootstrap replications, "
            "21-observation blocks, and 95% confidence intervals."
        ),
        "",
        (
            "Relative to static 60/40, the regime-aware strategy "
            "exhibits a statistically clear reduction in annual "
            "volatility."
        ),
        "",
        (
            "Observed improvements in Sharpe ratio and maximum "
            "drawdown relative to static 60/40 are economically "
            "meaningful but not statistically conclusive at the "
            "95% confidence level."
        ),
        "",
        (
            "Relative to equal weight, the dynamic strategy experiences "
            "a smaller realized maximum drawdown but lower return and "
            "Sharpe ratio."
        ),
        "",
        (
            "Relative to the regime-agnostic optimizer, the incremental "
            "benefit of regime conditioning is statistically "
            "inconclusive."
        ),
        "",
        "",
        "ROBUSTNESS",
        "-" * 60,
        "",
        "The robustness analysis evaluates:",
        "",
        "- Multiple rebalance frequencies",
        "- Multiple transaction-cost assumptions",
        "- Regime-aware versus regime-agnostic optimization",
        "- Periodic versus regime-change-triggered rebalancing",
        "- COVID-19 stress performance",
        "- 2022 stress performance",
        "",
        (
            "Increasing regime responsiveness does not monotonically "
            "improve portfolio performance."
        ),
        "",
        (
            "Immediate regime-change rebalancing can reduce drawdowns, "
            "but it also substantially increases turnover and can "
            "reduce risk-adjusted performance."
        ),
        "",
        (
            "The experiments therefore reveal a tradeoff between "
            "adaptivity, downside protection, turnover, transaction "
            "costs, and risk-adjusted performance."
        ),
        "",
        "",
        "CONCLUSION",
        "-" * 60,
        "",
        (
            "The empirical evidence does not support the claim that "
            "regime-aware allocation universally outperforms simpler "
            "portfolio strategies."
        ),
        "",
        (
            "Instead, regime information appears most useful as a "
            "dynamic risk-management mechanism."
        ),
        "",
        (
            "The HMM identifies economically interpretable market "
            "states, and regime-dependent optimization shifts the "
            "portfolio toward defensive assets during stressed states."
        ),
        "",
        (
            "Relative to static 60/40, this behavior produces "
            "substantially lower realized volatility and maximum "
            "drawdown."
        ),
        "",
        (
            "However, equal weighting remains a strong benchmark, "
            "and regime conditioning does not statistically dominate "
            "the regime-agnostic optimizer."
        ),
        "",
        (
            "The project therefore demonstrates both the potential "
            "and limitations of regime-aware portfolio allocation: "
            "market-state information can materially alter portfolio "
            "risk, but additional model complexity does not "
            "automatically produce superior investment performance."
        ),
    ]

    summary = "\n".join(summary_lines)

    summary_path = (
        RESULTS_DIR
        / "final_project_summary.txt"
    )

    summary_path.write_text(
        summary,
        encoding="utf-8",
    )

    print(
        "Saved: "
        "results/final_project_summary.txt"
    )

    # ========================================================
    # Generate README
    # ========================================================

    readme_lines = [
        "# Regime-Aware Portfolio Allocation",
        "",
        "## Summer of Quant",
        "",
        (
            "A walk-forward regime-aware portfolio allocation framework "
            "for Indian financial markets using Hidden Markov Models "
            "and convex portfolio optimization."
        ),
        "",
        "## Overview",
        "",
        (
            "Traditional portfolios typically maintain fixed or "
            "periodically rebalanced asset allocations even when market "
            "conditions change substantially."
        ),
        "",
        (
            "This project investigates whether latent market regimes "
            "can be inferred from Indian financial data and used to "
            "dynamically allocate capital across equity, gold, and "
            "fixed income."
        ),
        "",
        "The complete pipeline is:",
        "",
        "```text",
        "Market Data",
        "    |",
        "    v",
        "Feature Engineering",
        "    |",
        "    v",
        "Hidden Markov Model",
        "    |",
        "    v",
        "Bull / Bear / Crisis",
        "    |",
        "    v",
        "Walk-Forward Regime Detection",
        "    |",
        "    v",
        "Regime-Dependent Portfolio Optimization",
        "    |",
        "    v",
        "Transaction-Cost-Aware Backtest",
        "    |",
        "    v",
        "Diagnostics and Stress Tests",
        "    |",
        "    v",
        "Ablation and Robustness Analysis",
        "    |",
        "    v",
        "Statistical Evaluation",
        "    |",
        "    v",
        "Final Interpretation",
        "```",
        "",
        "## Assets",
        "",
        (
            "The portfolio is India-focused and contains three "
            "asset classes:"
        ),
        "",
        "- Equity",
        "- Gold",
        "- Fixed income",
        "",
        (
            "India VIX is included as an additional market-stress "
            "indicator for regime detection."
        ),
        "",
        "## Features",
        "",
        "The regime model uses:",
        "",
        "- Daily equity return",
        "- 5-day momentum",
        "- 21-day momentum",
        "- 63-day momentum",
        "- 21-day realized volatility",
        "- 63-day realized volatility",
        "- India VIX",
        "",
        "## Hidden Markov Model",
        "",
        (
            "A three-state Gaussian Hidden Markov Model is used to "
            "infer latent market states."
        ),
        "",
        "The statistical states are interpreted as:",
        "",
        "- Bull",
        "- Bear",
        "- Crisis",
        "",
        (
            "The state numbers produced by the HMM are mapped to these "
            "economic labels using their return, momentum, volatility, "
            "and VIX characteristics."
        ),
        "",
        (
            "Historical days are not manually labelled Bull, Bear, "
            "or Crisis."
        ),
        "",
        "## Walk-Forward Validation",
        "",
        (
            "Avoiding lookahead bias is a central part of the project."
        ),
        "",
        (
            "Regime inference is therefore performed using a "
            "walk-forward framework."
        ),
        "",
        "For each out-of-sample period:",
        "",
        "1. Only historical observations are used for training.",
        (
            "2. Feature scaling is estimated only from the "
            "training sample."
        ),
        "3. The HMM is fitted using only historical data.",
        (
            "4. Regime predictions are generated for future "
            "out-of-sample observations."
        ),
        (
            "5. Portfolio decisions use information available at "
            "the decision date."
        ),
        "",
        (
            "This prevents future observations from influencing "
            "historical portfolio decisions."
        ),
        "",
        "## Portfolio Construction",
        "",
        (
            "Portfolio weights are determined using convex "
            "optimization."
        ),
        "",
        (
            "The optimization objective depends on the currently "
            "inferred regime."
        ),
        "",
        (
            "Bull regimes allow greater exposure to growth-oriented "
            "assets."
        ),
        "",
        (
            "Bear regimes shift the portfolio toward defensive "
            "allocation."
        ),
        "",
        (
            "Crisis regimes strongly prioritize capital preservation "
            "and low portfolio volatility."
        ),
        "",
        "## Transaction Costs",
        "",
        (
            "Portfolio turnover is explicitly measured and transaction "
            "costs are applied when portfolio weights change."
        ),
        "",
        (
            "Robustness experiments evaluate the sensitivity of the "
            "strategy to different cost assumptions."
        ),
        "",
        "## Benchmarks",
        "",
        "The regime-aware strategy is compared against:",
        "",
        "- Static 60/40",
        "- Equal weight",
        "- Regime-agnostic optimized allocation",
        "",
        "## Main Results",
        "",
        "| Strategy | Annual Return | Volatility | Sharpe | Max Drawdown |",
        "|---|---:|---:|---:|---:|",
        (
            f"| Regime Aware | "
            f"{dynamic['AnnualReturn']:.2%} | "
            f"{dynamic['AnnualVolatility']:.2%} | "
            f"{dynamic['Sharpe']:.4f} | "
            f"{dynamic['MaxDrawdown']:.2%} |"
        ),
        (
            f"| Static 60/40 | "
            f"{static['AnnualReturn']:.2%} | "
            f"{static['AnnualVolatility']:.2%} | "
            f"{static['Sharpe']:.4f} | "
            f"{static['MaxDrawdown']:.2%} |"
        ),
        (
            f"| Equal Weight | "
            f"{equal['AnnualReturn']:.2%} | "
            f"{equal['AnnualVolatility']:.2%} | "
            f"{equal['Sharpe']:.4f} | "
            f"{equal['MaxDrawdown']:.2%} |"
        ),
        (
            f"| Regime Agnostic | "
            f"{no_regime['AnnualReturn']:.2%} | "
            f"{no_regime['AnnualVolatility']:.2%} | "
            f"{no_regime['Sharpe']:.4f} | "
            f"{no_regime['MaxDrawdown']:.2%} |"
        ),
        "",
        (
            "The regime-aware strategy does not dominate every "
            "benchmark."
        ),
        "",
        (
            "Its strongest empirical advantage is downside-risk "
            "management relative to static 60/40."
        ),
        "",
        "## Statistical Evaluation",
        "",
        (
            "Performance uncertainty is evaluated using a moving-block "
            "bootstrap."
        ),
        "",
        "The statistical experiment uses:",
        "",
        "- 5,000 bootstrap replications",
        "- 21-observation moving blocks",
        "- 95% confidence intervals",
        "",
        (
            "The reduction in annual volatility relative to static "
            "60/40 is statistically clear at the 95% level."
        ),
        "",
        (
            "The observed Sharpe and maximum-drawdown improvements "
            "relative to static 60/40 are not statistically conclusive "
            "at the 95% level."
        ),
        "",
        (
            "The incremental performance benefit of regime conditioning "
            "relative to the regime-agnostic optimizer is also "
            "statistically inconclusive."
        ),
        "",
        "## Stress Testing",
        "",
        "The strategy is examined during:",
        "",
        "- COVID-19 market stress",
        "- 2022 market stress",
        "",
        (
            "The regime-aware allocation provides substantial downside "
            "protection relative to static 60/40 during these stressed "
            "periods."
        ),
        "",
        "## Robustness Analysis",
        "",
        "The project evaluates:",
        "",
        "- Multiple rebalance frequencies",
        "- Multiple transaction-cost assumptions",
        "- Removal of regime conditioning",
        "- Regime-change-triggered rebalancing",
        "- Stress-period performance",
        "",
        (
            "The experiments reveal an important tradeoff between "
            "regime responsiveness, turnover, transaction costs, "
            "downside protection, and risk-adjusted performance."
        ),
        "",
        "## Key Finding",
        "",
        (
            "Regime awareness is most useful as a dynamic "
            "risk-management mechanism rather than as a guaranteed "
            "source of excess return."
        ),
        "",
        (
            "The model identifies changing market conditions and "
            "changes portfolio risk accordingly, but greater model "
            "complexity does not automatically produce higher returns "
            "or Sharpe ratios."
        ),
        "",
        "## Project Structure",
        "",
        "```text",
        "summer-of-quant/",
        "|-- main.py",
        "|-- src/",
        "|   |-- __init__.py",
        "|   |-- data.py",
        "|   |-- features.py",
        "|   |-- regime.py",
        "|   |-- walkforward.py",
        "|   |-- portfolio.py",
        "|   |-- diagnostics.py",
        "|   |-- robustness.py",
        "|   |-- statistics.py",
        "|   |-- interpretation.py",
        "|   `-- reporting.py",
        "|-- data/",
        "|-- figures/",
        "|-- results/",
        "`-- README.md",
        "```",
        "",
        "## Tech Stack",
        "",
        "- Python",
        "- NumPy",
        "- Pandas",
        "- SciPy",
        "- Matplotlib",
        "- scikit-learn",
        "- hmmlearn",
        "- CVXPY",
        "- yfinance",
        "",
        "## Running the Project",
        "",
        "Create and activate a Python virtual environment.",
        "",
        "Install the required dependencies.",
        "",
        "Then run:",
        "",
        "```bash",
        "python main.py",
        "```",
        "",
        (
            "The pipeline performs data acquisition, feature "
            "engineering, exploratory regime analysis, walk-forward "
            "regime inference, portfolio optimization, backtesting, "
            "diagnostics, robustness experiments, statistical "
            "evaluation, and final reporting."
        ),
        "",
        "## Output",
        "",
        "Generated artifacts are stored in:",
        "",
        "- `data/` for cleaned datasets and features",
        "- `figures/` for plots",
        "- `results/` for performance and statistical results",
        "- `README.md` for the final project documentation",
        "",
        "## Conclusion",
        "",
        (
            "This project demonstrates how latent market-regime "
            "information can be incorporated into dynamic portfolio "
            "allocation while maintaining a strict out-of-sample "
            "evaluation framework."
        ),
        "",
        (
            "The resulting regime-aware strategy exhibits substantially "
            "lower downside risk than static 60/40."
        ),
        "",
        (
            "However, the empirical evidence does not support universal "
            "outperformance over simpler allocation strategies."
        ),
        "",
        (
            "The primary contribution is therefore a reproducible "
            "framework for studying how inferred market regimes affect "
            "portfolio risk, allocation, turnover, and performance."
        ),
    ]

    readme = "\n".join(readme_lines)

    Path("README.md").write_text(
        readme,
        encoding="utf-8",
    )

    print("Saved: README.md")

    # ========================================================
    # Print final interpretation
    # ========================================================

    print("\nFINAL INTERPRETATION SUMMARY")
    print("-" * 60)

    if (
        "Section" in interpretation.columns
        and "Interpretation" in interpretation.columns
    ):
        for _, row in interpretation.iterrows():

            print(
                f"\n{row['Section']}:"
            )

            print(
                row["Interpretation"]
            )

    else:
        print(
            interpretation.to_string(
                index=False
            )
        )

    # ========================================================
    # Complete
    # ========================================================

    print("\n" + "=" * 60)
    print("PHASE 7C COMPLETE")
    print("=" * 60)

    print(
        "\nGenerated final deliverables:"
    )

    print(
        "  results/final_performance_table.csv"
    )

    print(
        "  results/final_project_summary.txt"
    )

    print(
        "  README.md"
    )

    return final_table