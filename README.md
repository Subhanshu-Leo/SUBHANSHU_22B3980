# Regime-Aware Portfolio Allocation

## Summer of Quant

A walk-forward regime-aware portfolio allocation framework for Indian financial markets using Hidden Markov Models and convex portfolio optimization.

## Overview

Traditional portfolios typically maintain fixed or periodically rebalanced asset allocations even when market conditions change substantially.

This project investigates whether latent market regimes can be inferred from Indian financial data and used to dynamically allocate capital across equity, gold, and fixed income.

The complete pipeline is:

```text
Market Data
    |
    v
Feature Engineering
    |
    v
Hidden Markov Model
    |
    v
Bull / Bear / Crisis
    |
    v
Walk-Forward Regime Detection
    |
    v
Regime-Dependent Portfolio Optimization
    |
    v
Transaction-Cost-Aware Backtest
    |
    v
Diagnostics and Stress Tests
    |
    v
Ablation and Robustness Analysis
    |
    v
Statistical Evaluation
    |
    v
Final Interpretation
```

## Assets

The portfolio is India-focused and contains three asset classes:

- Equity
- Gold
- Fixed income

India VIX is included as an additional market-stress indicator for regime detection.

## Features

The regime model uses:

- Daily equity return
- 5-day momentum
- 21-day momentum
- 63-day momentum
- 21-day realized volatility
- 63-day realized volatility
- India VIX

## Hidden Markov Model

A three-state Gaussian Hidden Markov Model is used to infer latent market states.

The statistical states are interpreted as:

- Bull
- Bear
- Crisis

The state numbers produced by the HMM are mapped to these economic labels using their return, momentum, volatility, and VIX characteristics.

Historical days are not manually labelled Bull, Bear, or Crisis.

## Walk-Forward Validation

Avoiding lookahead bias is a central part of the project.

Regime inference is therefore performed using a walk-forward framework.

For each out-of-sample period:

1. Only historical observations are used for training.
2. Feature scaling is estimated only from the training sample.
3. The HMM is fitted using only historical data.
4. Regime predictions are generated for future out-of-sample observations.
5. Portfolio decisions use information available at the decision date.

This prevents future observations from influencing historical portfolio decisions.

## Portfolio Construction

Portfolio weights are determined using convex optimization.

The optimization objective depends on the currently inferred regime.

Bull regimes allow greater exposure to growth-oriented assets.

Bear regimes shift the portfolio toward defensive allocation.

Crisis regimes strongly prioritize capital preservation and low portfolio volatility.

## Transaction Costs

Portfolio turnover is explicitly measured and transaction costs are applied when portfolio weights change.

Robustness experiments evaluate the sensitivity of the strategy to different cost assumptions.

## Benchmarks

The regime-aware strategy is compared against:

- Static 60/40
- Equal weight
- Regime-agnostic optimized allocation

## Main Results

| Strategy | Annual Return | Volatility | Sharpe | Max Drawdown |
|---|---:|---:|---:|---:|
| Regime Aware | 8.68% | 6.41% | 1.3299 | -9.90% |
| Static 60/40 | 9.55% | 9.82% | 0.9789 | -24.67% |
| Equal Weight | 10.34% | 6.78% | 1.4868 | -15.92% |
| Regime Agnostic | 8.31% | 5.89% | 1.3836 | -13.90% |

The regime-aware strategy does not dominate every benchmark.

Its strongest empirical advantage is downside-risk management relative to static 60/40.

## Statistical Evaluation

Performance uncertainty is evaluated using a moving-block bootstrap.

The statistical experiment uses:

- 5,000 bootstrap replications
- 21-observation moving blocks
- 95% confidence intervals

The reduction in annual volatility relative to static 60/40 is statistically clear at the 95% level.

The observed Sharpe and maximum-drawdown improvements relative to static 60/40 are not statistically conclusive at the 95% level.

The incremental performance benefit of regime conditioning relative to the regime-agnostic optimizer is also statistically inconclusive.

## Stress Testing

The strategy is examined during:

- COVID-19 market stress
- 2022 market stress

The regime-aware allocation provides substantial downside protection relative to static 60/40 during these stressed periods.

## Robustness Analysis

The project evaluates:

- Multiple rebalance frequencies
- Multiple transaction-cost assumptions
- Removal of regime conditioning
- Regime-change-triggered rebalancing
- Stress-period performance

The experiments reveal an important tradeoff between regime responsiveness, turnover, transaction costs, downside protection, and risk-adjusted performance.

## Key Finding

Regime awareness is most useful as a dynamic risk-management mechanism rather than as a guaranteed source of excess return.

The model identifies changing market conditions and changes portfolio risk accordingly, but greater model complexity does not automatically produce higher returns or Sharpe ratios.

## Project Structure

```text
summer-of-quant/
|-- main.py
|-- src/
|   |-- __init__.py
|   |-- data.py
|   |-- features.py
|   |-- regime.py
|   |-- walkforward.py
|   |-- portfolio.py
|   |-- diagnostics.py
|   |-- robustness.py
|   |-- statistics.py
|   |-- interpretation.py
|   `-- reporting.py
|-- data/
|-- figures/
|-- results/
`-- README.md
```

## Tech Stack

- Python
- NumPy
- Pandas
- SciPy
- Matplotlib
- scikit-learn
- hmmlearn
- CVXPY
- yfinance

## Running the Project

Create and activate a Python virtual environment.

Install the required dependencies.

Then run:

```bash
python main.py
```

The pipeline performs data acquisition, feature engineering, exploratory regime analysis, walk-forward regime inference, portfolio optimization, backtesting, diagnostics, robustness experiments, statistical evaluation, and final reporting.

## Output

Generated artifacts are stored in:

- `data/` for cleaned datasets and features
- `figures/` for plots
- `results/` for performance and statistical results
- `README.md` for the final project documentation

## Conclusion

This project demonstrates how latent market-regime information can be incorporated into dynamic portfolio allocation while maintaining a strict out-of-sample evaluation framework.

The resulting regime-aware strategy exhibits substantially lower downside risk than static 60/40.

However, the empirical evidence does not support universal outperformance over simpler allocation strategies.

The primary contribution is therefore a reproducible framework for studying how inferred market regimes affect portfolio risk, allocation, turnover, and performance.