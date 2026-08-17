# LinkedIn post draft

*Replace the demo URL once GitHub Pages is enabled.*

---

I screened all 528 pairs in a 33-name US equity universe for cointegration. Thirty-one came back significant at 5%.

If nothing in that universe were cointegrated at all, the expected count is 26.4.

That is the whole problem with pairs trading research in one line. 33 tickers means 528 simultaneous tests, and a 5% threshold produces false positives at 5% by construction. After Benjamini–Hochberg — or Bonferroni, or Benjamini–Yekutieli — zero pairs survive. Storey's π₀ comes out at 1.28, meaning the p-value distribution looks like noise end to end.

The part I didn't expect: I ran the identical screen on 25 sets of independent random walks as a control, and it found 9.3 discoveries on average, not 26.4. Keeping the worse of the two Engle–Granger regression directions makes the test conservative relative to its nominal size. So the honest benchmark isn't the textbook number — you have to go and measure it.

I traded the near-misses anyway, with commission, slippage, stock borrow and a one-day execution lag. An equal-capital book of the best eight pairs: net Sharpe 0.27, standard error 0.26, over 15.6 years. The single best pair scores 0.49 — from one trade held for four days.

Filling at the signal's own close instead of the next one is worth +0.28 Sharpe on its own. More than any modelling decision in the project.

Everything is interactive: switch the correction on and off, move the entry band, watch the backtest rerun in the browser.

Live: https://codeebytee.github.io/07-statarb-cointegration/
Code: https://github.com/codeebytee/07-statarb-cointegration
