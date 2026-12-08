"""
Geometric Asian Call: path simulation, delta hedging and stop-loss hedging.
Python port of PathsASV.m, GeometricAsianDeltaHedgingASV.m and
GeometricAsianStopLossV.m. The logic matches the MATLAB code line by line.
"""

import numpy as np  # Arrays and vectorised operations
from scipy.stats import norm  # Standard normal distribution (cdf)


def paths_asv(S0, r, sigma, T, NSteps, NRepl, seed=None):
    """Equivalent of PathsASV.m: geometric Brownian motion paths (risk-neutral)."""

    # Random number generator (seed for reproducibility)
    rng = np.random.default_rng(seed)

    # Length of each time step
    dt = T / NSteps

    # Drift of the log-price under the risk-neutral measure
    nudt = (r - 0.5 * sigma**2) * dt

    # Random (diffusion) part of the motion
    sidt = sigma * np.sqrt(dt)

    # Matrix of standard normal random variables
    RandomShocks = rng.standard_normal((NRepl, NSteps))

    # Log-increments for all paths and all steps
    LogIncrements = nudt + sidt * RandomShocks

    # Prepend log(S0) and take the cumulative sum along each row
    LogPaths = np.cumsum(
        np.hstack([np.full((NRepl, 1), np.log(S0)), LogIncrements]), axis=1
    )

    # Convert log-prices back to stock prices
    SPaths = np.exp(LogPaths)

    # Make sure the first column is exactly S0
    SPaths[:, 0] = S0

    # Return the simulated paths
    return SPaths


def geometric_asian_delta_hedging_asv(S0, K, sigma, r, T, Paths):
    """Equivalent of GeometricAsianDeltaHedgingASV.m: cost of delta hedging."""

    # Number of paths and time points
    NRepl, NStepsPlusOne = Paths.shape

    # Number of time steps is the number of columns minus 1
    NSteps = NStepsPlusOne - 1

    # Length of each time step
    dt = T / NSteps

    # Cash flow matrix
    CashFlows = np.zeros((NRepl, NSteps + 1))

    # Discount factors
    DiscountFactors = np.exp(-r * np.arange(NSteps + 1) * dt)

    # Total number of observations
    n = NSteps

    # Running geometric average for every path and every time point
    GeoAverageAll = np.exp(np.cumsum(np.log(Paths), axis=1) / np.arange(1, NSteps + 2))

    # Stock prices up to (but excluding) maturity
    SCurrent = Paths[:, :NSteps]

    # Number of observations already made
    mVec = np.arange(NSteps)

    # Number of observations remaining
    nRemain = n - mVec

    # Time remaining to maturity
    Tau = T - mVec * dt

    # Current geometric average
    Acurr = GeoAverageAll[:, :NSteps]

    # No repmat needed in NumPy: vectors are broadcast across all paths

    # Effective strike, adjusted for the part of the average already realised
    Keff = (K * Acurr ** (-mVec / n)) ** (n / nRemain)

    # Adjusted volatility of the geometric average
    sigmaStar = sigma * np.sqrt((nRemain + 1) * (2 * nRemain + 1) / (6 * nRemain**2))

    # Adjusted drift of the geometric average
    bStar = (r - 0.5 * sigma**2) * (nRemain + 1) / (2 * nRemain) + 0.5 * sigmaStar**2

    # Compute d1
    d1 = (np.log(SCurrent / Keff) + (bStar + 0.5 * sigmaStar**2) * Tau) / (
        sigmaStar * np.sqrt(Tau)
    )

    # Delta of the geometric Asian call (closed form)
    DeltaPaths = np.exp((bStar - r) * Tau) * norm.cdf(d1)

    # Initial purchase of Delta shares
    CashFlows[:, 0] = -DeltaPaths[:, 0] * Paths[:, 0]

    # Change in delta from step to step
    DeltaChanges = DeltaPaths[:, 1:] - DeltaPaths[:, :-1]

    # Cash flows from rebalancing
    CashFlows[:, 1:NSteps] = -DeltaChanges * Paths[:, 1:NSteps]

    # Final stock price
    ST = Paths[:, NSteps]

    # Final geometric average
    GeoAverageS = GeoAverageAll[:, -1]

    # Payoff of the geometric Asian call
    Payoff = np.maximum(GeoAverageS - K, 0)

    # Final cash flow: liquidate the position and pay the payoff
    CashFlows[:, NSteps] = DeltaPaths[:, -1] * ST - Payoff

    # Discount the cash flows
    Cost = -CashFlows @ DiscountFactors

    # Average over all paths
    return Cost.mean()


def geometric_asian_stop_loss_v(S0, K, sigma, r, T, Paths):
    """Equivalent of GeometricAsianStopLossV.m: cost of stop-loss hedging."""

    # Number of paths and time points
    NRepl, NStepsPlusOne = Paths.shape

    # Number of time steps is the number of columns minus 1
    NSteps = NStepsPlusOne - 1

    # Length of each time step
    dt = T / NSteps

    # Cash flow matrix
    CashFlows = np.zeros((NRepl, NSteps + 1))

    # Discount factors for each time point
    DiscountFactors = np.exp(-r * np.arange(NSteps + 1) * dt)

    # Log of the paths, for the geometric average
    LogPaths = np.log(Paths)

    # Cumulative sum of the logs along each row
    CumLogSum = np.cumsum(LogPaths, axis=1)

    # Time points 1,2,...,NSteps+1
    TimeSteps = np.arange(1, NSteps + 2)

    # Running geometric average
    RunningAverage = np.exp(CumLogSum / TimeSteps)

    # Keep the averages up to (but excluding) maturity
    CurrentAverage = RunningAverage[:, :NSteps]

    # Previous average, to detect crossings
    OldAverage = np.hstack([np.zeros((NRepl, 1)), CurrentAverage[:, :-1]])

    # Points where the average crosses above the strike
    UpTimes = (CurrentAverage >= K) & (OldAverage < K)

    # Points where the average falls below the strike
    DownTimes = (CurrentAverage < K) & (OldAverage >= K)

    # Buy when it crosses above K, sell when it falls below K
    # (cast to float, since NumPy does not allow "-" on a boolean array)
    CashFlows[:, :NSteps] = (-UpTimes.astype(float) + DownTimes) * Paths[:, :NSteps]

    # Flag for whether we hold the stock at the end:
    # if the last average before maturity is above K, we are covered
    CoveredFlag = (CurrentAverage[:, -1] >= K).astype(float)

    # Final stock price
    ST = Paths[:, NSteps]

    # Final geometric average
    GeoAverageS = RunningAverage[:, -1]

    # Payoff of the geometric Asian call
    Payoff = np.maximum(GeoAverageS - K, 0)

    # Final cash flow: sell the stock position and pay the payoff
    CashFlows[:, NSteps] = CoveredFlag * ST - Payoff

    # Discount all cash flows
    Cost = -CashFlows @ DiscountFactors

    # Average over all paths
    return Cost.mean()


if __name__ == "__main__":
    # Option and market parameters
    S0, K, sigma, r, T = 50, 50, 0.4, 0.1, 5 / 12

    # Number of time steps and number of simulated paths
    NSteps, NRepl = 100, 10000

    # Simulated paths with a fixed seed for reproducibility
    Paths = paths_asv(S0, r, sigma, T, NSteps, NRepl, seed=42)

    # Geometric average of each path (all points, including S0)
    GeoAvg = np.exp(np.log(Paths).mean(axis=1))

    # Plain Monte Carlo price of the payoff, for comparison
    MC = np.exp(-r * T) * np.maximum(GeoAvg - K, 0).mean()

    # Print the results
    print(f"Monte Carlo price:    {MC:.4f}")
    print(f"Delta hedging cost:   {geometric_asian_delta_hedging_asv(S0, K, sigma, r, T, Paths):.4f}")
    print(f"Stop-loss cost:       {geometric_asian_stop_loss_v(S0, K, sigma, r, T, Paths):.4f}")
