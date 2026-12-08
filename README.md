# Geometric Asian Call Options: Pricing and Hedging

Python implementation of pricing and hedging strategies for a **geometric Asian call option**, ported from an original MATLAB project. The code simulates stock price paths under geometric Brownian motion and compares the cost of two hedging strategies (**delta hedging** and **stop-loss hedging**) with the option's theoretical price.

The project contains two implementations of the same ideas:

| File | Style | Contents |
|---|---|---|
| `asian_options.py` | Vectorised (NumPy arrays, no loops) | Path simulation, delta hedging, stop-loss hedging |
| `asian_geometric.py` | Explicit `for` loops | Closed-form price, Monte Carlo price with confidence interval, path simulation, delta hedging, stop-loss hedging |

## Background

An Asian option's payoff depends on the **average** price of the underlying over the option's life rather than only on the final price. For a geometric Asian call with discrete monitoring at times $t_1, \dots, t_n$:

$$
\text{Payoff} = \max\left(G_T - K,\ 0\right), \qquad G_T = \left(\prod_{i=1}^{n} S_{t_i}\right)^{1/n}
$$

Because the geometric average of log-normal prices is itself log-normal, the option has a closed-form price. This makes it a good benchmark for testing Monte Carlo methods and hedging strategies.

The stock follows geometric Brownian motion under the risk-neutral measure:

$$
S_{t+\Delta t} = S_t \exp\left[\left(r - \tfrac{1}{2}\sigma^2\right)\Delta t + \sigma\sqrt{\Delta t}\, Z\right], \qquad Z \sim N(0,1)
$$

## Hedging strategies

**Delta hedging.** At each time step the writer of the option holds $\Delta$ shares of the stock, where $\Delta$ comes from the closed-form delta of the geometric Asian call. After each observation, part of the average is already known, so the delta uses an **effective strike** and an adjusted volatility and drift for the remaining observations. The position is rebalanced at every step, and at maturity the shares are sold and the payoff is paid. The average discounted cost over all paths estimates the option price. As rebalancing becomes more frequent, this cost converges to the theoretical price.

**Stop-loss hedging.** A simpler strategy: hold one share whenever the running average is above the strike and no shares when it is below. The writer buys a share when the average crosses above $K$ and sells it when the average falls below $K$. The strategy is cheap to run but does not replicate the option exactly, so its cost differs from the theoretical price.

## `asian_options.py` (vectorised)

All paths and time steps are processed at once with NumPy array operations, with no Python loops. Running averages, effective strikes, deltas and cash flows are computed as whole matrices.

- `paths_asv(S0, r, sigma, T, NSteps, NRepl, seed=None)`: simulates `NRepl` GBM paths with `NSteps` steps. Returns an array of shape `(NRepl, NSteps + 1)`.
- `geometric_asian_delta_hedging_asv(S0, K, sigma, r, T, Paths)`: average discounted cost of delta hedging.
- `geometric_asian_stop_loss_v(S0, K, sigma, r, T, Paths)`: average discounted cost of stop-loss hedging.

Note: in this version the geometric average includes the initial price $S_0$ ($n+1$ points), while the closed-form delta formulas assume $n$ observations. This causes a small bias that shrinks as the number of steps grows.

## `asian_geometric.py` (for loops)

The same logic is written with explicit loops over paths and time steps. This version is easier to follow step by step and mirrors the way the strategy would be executed in practice. The average is computed over $t_1, \dots, t_n$ (excluding $S_0$), which matches the closed-form formula exactly.

- `asian_geometric_call(S0, K, r, sigma, T, NSteps)`: closed-form price of the discretely monitored geometric Asian call.
- `asset_paths_asian(S0, mu, sigma, T, NSteps, NRepl, Z)`: simulates GBM paths from a given matrix `Z` of standard normal draws.
- `asian_monte_carlo_price_and_ci(S0, K, r, sigma, T, NSteps, NRepl, Z)`: Monte Carlo price with a 95% confidence interval.
- `delta_hedging_as(K, r, sigma, T, Paths)`: average discounted cost of delta hedging.
- `stop_loss_as(T, r, Paths, K)`: average discounted cost of stop-loss hedging.

## Results

Parameters: $S_0 = K = 50$, $\sigma = 40\%$, $r = 10\%$, $T = 5$ months, 100 time steps, 10,000 paths.

| | Vectorised | Loops |
|---|---|---|
| Closed-form price | — | 3.2829 |
| Monte Carlo price | 3.2091 | 3.2445 (95% CI: 3.1481 – 3.3409) |
| Delta hedging cost | 3.2703 | 3.2862 |
| Stop-loss cost | 3.2344 | 3.2845 |

The two files use different random draws and, as noted above, a slightly different definition of the average, so their numbers are not directly comparable. In the loop version the delta hedging cost (3.2862) is very close to the closed-form price (3.2829).

### Speed

Same inputs (10,000 paths, 100 steps):

| Task | Vectorised | Loops | Speed-up |
|---|---|---|---|
| Path simulation | 0.03 s | 0.23 s | ~9× |
| Delta hedging | 0.06 s | 0.83 s | ~13× |
| Stop-loss hedging | 0.02 s | 0.10 s | ~6× |

## Usage

Requires Python 3 with NumPy and SciPy.

```bash
pip install numpy scipy
python asian_options.py      # vectorised version
python asian_geometric.py    # loop version
```

Example:

```python
import numpy as np
from asian_geometric import asian_geometric_call, asset_paths_asian, delta_hedging_as

S0, K, r, sigma, T = 50, 50, 0.10, 0.40, 5/12
NSteps, NRepl = 100, 10000

Z = np.random.default_rng(42).standard_normal((NRepl, NSteps))
Paths = asset_paths_asian(S0, r, sigma, T, NSteps, NRepl, Z)

print(asian_geometric_call(S0, K, r, sigma, T, NSteps))  # theoretical price
print(delta_hedging_as(K, r, sigma, T, Paths))           # delta hedging cost
```
