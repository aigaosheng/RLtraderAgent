# Finding alphas
## When the strategy performs outside its expected returns
- A **drawdown** </b>** exceeds the typical drawdowns observed previously.
- The strategy’s Sharpe ratio falls significantly.
- Rules that were initially observed in historical simulation are no longer valid in live trading.
## Alpha universe
The universe may be restricted along one or more dimensions, such as:
- Asset class (stocks, exchange-traded funds, futures, currencies, options, bonds, etc.)
- Region or country
- Sector or industry
- Individual instruments
## ALPHA PREDICTION FREQUENCY
- Tick. New predictions are triggered by events such as a trade in the market.
- Intraday. Predictions are generated multiple times at predetermined points during the day.
- Daily. One prediction per day, of which there are several typical subtypes:
-- Delay 1. Only data available before the current trading day may be used to make a prediction.
-- Delay 0 snapshot. Data before a specific time may be used to make a prediction.
-- MOO/MOC. Predictions are tied to the opening or closing auction.
-- Weekly or monthly.
## PRACTICAL ALPHA EVALUATION
- *Information ratio*: A reasonable annualized information ratio for a unique alpha with little fitting, observed over a **five-year period**, would be 1.0. In practice, alphas have some fitting and some correlation to existing alphas, so the information ratio is typically a bit higher than this.
- *Margin*: the amount of profit the alpha made in the simulation divided by the amount of trading that was done. For an average daily alpha, a margin of 5 basis points (0.05%, 1 base point = 0.0001 = 0.01%) typically is acceptable.
- *Correlation*: measures the uniqueness of an alpha and often is measured against the most correlated alpha that exists in the alpha pool. For an alpha whose characteristics are otherwise average, the following interpretation of the maximum correlation is
reasonable:
-- More than 0.7: Too high unless the alpha is significantly better than the existing alpha.
-- 0.5 to 0.7: Borderline. The alpha should be exceptional in some other metric.
-- 0.3 to 0.5: Generally acceptable.
-- Less than 0.3: Good.
## Dollar-neutral and market beta neutral
## Bootstrapping in measureing drawdown [Bootstrampping drawdown](https://github.com/edtechre/pybroker)
1. Measure the autocorrelations of the alpha’s PnL. Bootstrapping
makes sense when there is only a finite set of significant auto-
correlations.
2. Create 1,000 synthetic 10-year PnLs by randomly selecting PnL
snippets of lengths equal to the autocorrelation periods (with
replacement).
3. Plot the distribution of the max drawdowns of the synthetic PnLs.
The 90th percentile is the bootstrapped drawdown.
## Alpha search
- [Alpha evaluation](https://github.com/quantopian/alphalens)
