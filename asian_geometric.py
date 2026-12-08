"""
Geometric Asian Call: closed-form price, Monte Carlo with confidence interval,
delta hedging and stop-loss hedging.
Python port of asian_geometric_call.m, AssetPathsAsian.m,
AsianMonteCarloPriceandCI.m, DeltaHedgingAS.m and StopLossAS.m.
The logic (including the loops) follows the MATLAB code line by line.
"""

import math  # Scalar math functions (exp, log, sqrt, erfc)
import numpy as np  # Arrays and vectorised operations
from scipy.stats import norm  # Standard normal distribution (cdf)


def normcdf(x):
    """Fast scalar normcdf, for use inside the loops."""
    # Standard normal CDF written with the complementary error function
    return 0.5 * math.erfc(-x / math.sqrt(2))


def asian_geometric_call(S0, K, r, sigma, T, NSteps):
    """Equivalent of asian_geometric_call.m: closed-form price (discrete geometric average)."""
    # Number of averaging dates
    n = NSteps

    # Length of each time step
    h = T / n

    # Variance of the log of the geometric average
    var_G = (sigma**2 * h * (2 * n + 1) * (n + 1)) / (6 * n)

    # Standard deviation of the log of the geometric average
    sigma_G = math.sqrt(var_G)

    # Mean of the log of the geometric average
    mu_G = math.log(S0) + 0.5 * (r - 0.5 * sigma**2) * (T + h)

    # d1 of the Black-Scholes-type formula
    d1 = (mu_G - math.log(K) + var_G) / sigma_G

    # d2 of the Black-Scholes-type formula
    d2 = d1 - sigma_G

    # Discounted expected payoff: E[G]·N(d1) - K·N(d2)
    return math.exp(-r * T) * (math.exp(mu_G + 0.5 * var_G) * norm.cdf(d1) - K * norm.cdf(d2))


def asset_paths_asian(S0, mu, sigma, T, NSteps, NRepl, Z):
    """Equivalent of AssetPathsAsian.m. Z is an NRepl x NSteps matrix of N(0,1) draws."""
    # Matrix of prices: one row per path, one column per time point
    SPaths = np.zeros((NRepl, 1 + NSteps))

    # Every path starts at S0
    SPaths[:, 0] = S0

    # Length of each time step
    dt = T / NSteps

    # Drift of the log-price per step
    nudt = (mu - 0.5 * sigma**2) * dt

    # Volatility of the log-price per step
    sidt = sigma * math.sqrt(dt)

    # Loop over all paths
    for i in range(NRepl):
        # Loop over all time steps
        for j in range(NSteps):
            # Next price = current price times a log-normal shock
            SPaths[i, j + 1] = SPaths[i, j] * math.exp(nudt + sidt * Z[i, j])

    # Return the simulated paths
    return SPaths


def asian_monte_carlo_price_and_ci(S0, K, r, sigma, T, NSteps, NRepl, Z):
    """Equivalent of AsianMonteCarloPriceandCI.m: price and 95% confidence interval."""
    # Simulate the stock price paths
    SPaths = asset_paths_asian(S0, r, sigma, T, NSteps, NRepl, Z)

    # Geometric average of each path, excluding S0
    geom_means = np.exp(np.mean(np.log(SPaths[:, 1:]), axis=1))

    # Discounted payoff of the call on each path
    discounted_payoffs = math.exp(-r * T) * np.maximum(geom_means - K, 0)

    # Monte Carlo price = average discounted payoff
    price = np.mean(discounted_payoffs)

    # Sample standard deviation (ddof=1 matches MATLAB's std)
    s = np.std(discounted_payoffs, ddof=1)

    # Standard error of the Monte Carlo estimate
    SE = s / math.sqrt(NRepl)

    # Lower bound of the 95% confidence interval
    CI_lower = price - 1.96 * SE

    # Upper bound of the 95% confidence interval
    CI_upper = price + 1.96 * SE

    # Pack the interval as a tuple
    CI = (CI_lower, CI_upper)

    # Return the price and the confidence interval
    return price, CI


def delta_hedging_as(K, r, sigma, T, Paths):
    """Equivalent of DeltaHedgingAS.m: cost of delta hedging."""
    # Number of paths and number of time points
    NRepl, NStepsPlus1 = Paths.shape

    # Number of time steps (= number of averaging dates)
    n = NStepsPlus1 - 1

    # Length of each time step
    dt = T / n

    # Hedging cost of each path
    Cost = np.zeros(NRepl)

    # Discount factors for each time point
    DiscountFactors = np.exp(-r * np.arange(n + 1) * dt)

    # Prices after time 0 (the ones that enter the average)
    FuturePaths = Paths[:, 1:NStepsPlus1]

    # Log of those prices
    LogPaths = np.log(FuturePaths)

    # Cumulative sum of the logs along each path
    CumLogSum = np.cumsum(LogPaths, axis=1)

    # Number of observations at each date: 1, 2, ..., n
    t_steps = np.arange(1, n + 1)

    # Running geometric average at each date
    RunningAverage = np.exp(CumLogSum / t_steps)

    # Loop over all paths
    for i in range(NRepl):
        # Current path
        Path = Paths[i, :]

        # Cash flows of this path at each time point
        CashFlows = np.zeros(n + 1)

        # Stock price at time 0
        Scurr = Path[0]

        # At time 0 all n observations are still ahead
        n_remain = n

        # Time to maturity at time 0
        tau = T

        # Adjusted volatility for the remaining observations
        sigma_star = sigma * math.sqrt((n_remain + 1) * (2 * n_remain + 1) / (6 * n_remain**2))

        # Adjusted drift for the remaining observations
        b_star = (r - 0.5 * sigma**2) * (n_remain + 1) / (2 * n_remain) + 0.5 * sigma_star**2

        # d1 at time 0 (no average realised yet, so the strike is K)
        d1 = (math.log(Scurr / K) + (b_star + 0.5 * sigma_star**2) * tau) / (sigma_star * math.sqrt(tau))

        # Initial delta of the geometric Asian call
        Delta = math.exp((b_star - r) * tau) * normcdf(d1)

        # Buy Delta shares: cash outflow at time 0
        CashFlows[0] = -Delta * Scurr

        # Current number of shares held
        Position = Delta

        # Rebalancing dates j = 1..n-1 (array indices are shifted by 1 from MATLAB)
        for j in range(1, n):
            # Time remaining to maturity
            tau = T - j * dt

            # Number of observations already made
            m = j

            # Number of observations remaining
            n_remain = n - m

            # Geometric average realised so far
            Acurr = RunningAverage[i, j - 1]

            # Current stock price
            Scurr = Path[j]

            # Effective strike, adjusted for the part of the average already known
            Keff = (K / (Acurr ** (m / n))) ** (n / n_remain)

            # Adjusted volatility for the remaining observations
            sigma_star = sigma * math.sqrt((n_remain + 1) * (2 * n_remain + 1) / (6 * n_remain**2))

            # Adjusted drift for the remaining observations
            b_star = (r - 0.5 * sigma**2) * (n_remain + 1) / (2 * n_remain) + 0.5 * sigma_star**2

            # d1 with the effective strike
            d1 = (math.log(Scurr / Keff) + (b_star + 0.5 * sigma_star**2) * tau) / (sigma_star * math.sqrt(tau))

            # New delta, scaled by the share of the average still to come
            NewDelta = (n_remain / n) * math.exp((b_star - r) * tau) * normcdf(d1)

            # Cash flow from rebalancing: sell (or buy) the difference in shares
            CashFlows[j] = (Position - NewDelta) * Scurr

            # Update the number of shares held
            Position = NewDelta

        # Final geometric average of this path
        GT = RunningAverage[i, n - 1]

        # Payoff of the call at maturity
        Payoff = max(GT - K, 0)

        # Final cash flow: sell the shares and pay the payoff
        CashFlows[n] = Position * Path[n] - Payoff

        # Present value of the hedging cost for this path
        Cost[i] = -np.dot(CashFlows, DiscountFactors)

    # Average hedging cost over all paths
    return np.mean(Cost)


def stop_loss_as(T, r, Paths, K):
    """Equivalent of StopLossAS.m: cost of stop-loss hedging."""
    # Number of paths and number of time points
    NRepl, NStepsPlus1 = Paths.shape

    # Number of time steps
    NSteps = NStepsPlus1 - 1

    # Length of each time step
    dt = T / NSteps

    # Hedging cost of each path
    Cost = np.zeros(NRepl)

    # Discount factors for each time point
    DiscountFactors = np.exp(-r * np.arange(NSteps + 1) * dt)

    # Prices after time 0
    FuturePaths = Paths[:, 1:]

    # Log of those prices
    LogPaths = np.log(FuturePaths)

    # Cumulative sum of the logs along each path
    CumLogSum = np.cumsum(LogPaths, axis=1)

    # Number of observations at each date: 1, 2, ..., NSteps
    t_steps = np.arange(1, NSteps + 1)

    # Running geometric average after time 0
    RunningAverageFuture = np.exp(CumLogSum / t_steps)

    # Add S0 as the "average" at time 0, so columns line up with Paths
    RunningAverage = np.hstack([Paths[:, [0]], RunningAverageFuture])

    # Loop over all paths
    for k in range(NRepl):
        # Cash flows of this path at each time point
        CashFlows = np.zeros(NStepsPlus1)

        # 1 if we hold the share, 0 if not
        Covered = 0

        # At time 0: if S0 is at or above the strike, buy one share
        if Paths[k, 0] >= K:
            # Mark the position as covered
            Covered = 1

            # Cash outflow for buying the share
            CashFlows[0] = -Paths[k, 0]

        # Dates t = 2..NSteps in MATLAB -> 1..NSteps-1 in Python
        for t in range(1, NSteps):
            # Covered and the average fell below the strike
            if Covered == 1 and RunningAverage[k, t] < K:
                # Close the position
                Covered = 0

                # Cash inflow from selling the share
                CashFlows[t] = Paths[k, t]

            # Not covered and the average rose to or above the strike
            elif Covered == 0 and RunningAverage[k, t] >= K:
                # Open the position
                Covered = 1

                # Cash outflow for buying the share
                CashFlows[t] = -Paths[k, t]

        # Final geometric average of this path
        FinalAverage = RunningAverage[k, NSteps]

        # Stock price at maturity
        FinalStockPrice = Paths[k, NSteps]

        # Payoff of the call at maturity
        Payoff = max(FinalAverage - K, 0)

        # If we hold the share at maturity
        if Covered == 1:
            # Sell the share and pay the payoff
            CashFlows[NSteps] = FinalStockPrice - Payoff

        # If we do not hold the share
        else:
            # Only pay the payoff
            CashFlows[NSteps] = -Payoff

        # Present value of the hedging cost for this path
        Cost[k] = -np.dot(DiscountFactors, CashFlows)

    # Average hedging cost over all paths
    return np.mean(Cost)


if __name__ == "__main__":
    # Option and market parameters
    S0, K, r, sigma, T = 50, 50, 0.1, 0.4, 5 / 12

    # Number of time steps and number of simulated paths
    NSteps, NRepl = 100, 10000

    # Random number generator with a fixed seed for reproducibility
    rng = np.random.default_rng(42)

    # Matrix of standard normal draws
    Z = rng.standard_normal((NRepl, NSteps))

    # Theoretical (closed-form) price
    exact = asian_geometric_call(S0, K, r, sigma, T, NSteps)

    # Monte Carlo price and 95% confidence interval
    price, CI = asian_monte_carlo_price_and_ci(S0, K, r, sigma, T, NSteps, NRepl, Z)

    # Simulated paths (same Z as the Monte Carlo price)
    Paths = asset_paths_asian(S0, r, sigma, T, NSteps, NRepl, Z)

    # Print the results
    print(f"Closed-form price:    {exact:.4f}")
    print(f"Monte Carlo price:    {price:.4f}   95% CI: [{CI[0]:.4f}, {CI[1]:.4f}]")
    print(f"Delta hedging cost:   {delta_hedging_as(K, r, sigma, T, Paths):.4f}")
    print(f"Stop-loss cost:       {stop_loss_as(T, r, Paths, K):.4f}")
