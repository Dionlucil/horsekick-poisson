# Horse kicks and the Poisson distribution

In 1898 Bortkiewicz tabulated deaths from horse kicks in the Prussian army: 14 army corps over the 20 years from 1875 to 1894. It became the textbook example of the Poisson distribution.

The full table has 196 deaths. Some years had 3 across the whole army, one had 18. That kind of swing can make people look for a cause, or it can be what rare random events do.

The question for this series: does pure chance explain the table, including the four corps the textbook version usually leaves out?

If deaths are rare, independent events with a common rate, the count in one corps in one year is Poisson: P(Y = k) = exp(-lambda) lambda^k / k!, where lambda is both the mean and the variance.

That gives a simple check, the dispersion index D = sum (y - mean)^2 / mean. D divided by n - 1 should be close to 1. Counts this small make the chi-square approximation shaky, so I checked the p-value with 20,000 simulated samples.

Then a Poisson regression, log lambda = mu + corps effect + year effect, to ask directly whether some corps or years differ, using likelihood ratio tests.

For 200 corps-years with 0.61 deaths each on average, observed against Poisson expected:
0 deaths: 109 vs 108.7
1 death: 65 vs 66.3
2 deaths: 22 vs 20.2
3 deaths: 3 vs 4.1
4 or more: 1 vs 0.7

The mean is 0.610 and the variance 0.611. It is hard to ask for better agreement.

With all 14 corps the dispersion ratio is 1.09, still not unusual for Poisson data (p = 0.15). On that check alone you would stop.

The regression sees more. Corps differ (p = 0.016), from 0.35 to 1.25 deaths a year, and years differ too (p = 0.005): 3 deaths in 1875 against 18 in 1880. A single overall check averages over structure that a model with the right terms can find.

Limits: the counts are small, and the model says that corps and years differ, not why.

## Files

- `horsekick_poisson.ipynb` notebook with equations and all outputs
- `build.py` builds the notebook, `cards.py` draws the cards
- `data/` the data (from Rdatasets)
- `figures/`, `cards/`

Run: `python build.py`, then `jupyter nbconvert --to notebook --execute --inplace horsekick_poisson.ipynb`.
