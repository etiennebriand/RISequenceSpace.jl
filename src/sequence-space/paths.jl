#==============================================================================
  Paths.  A path is the impulse response of a variable to each aggregate shock, an ns × T matrix
  (rows = shocks, columns = horizons, t = 1 is impact).  Blocks are linear maps on paths built
  from the operators below, which act on every row.
==============================================================================#

"""
    lead(P)

The path one period ahead, `P_{t+1}` (zero after the horizon).
"""
lead(P::AbstractMatrix) = hcat(P[:, 2:end], zeros(size(P, 1)))
"""
    lag(P)

The path one period back, `P_{t−1}` (zero on impact).
"""
lag(P::AbstractMatrix) = hcat(zeros(size(P, 1)), P[:, 1:end-1])
"""
    cumsum_path(P)

The cumulated path, `Σ_{s ≤ t} P_s` (e.g. the price level from inflation).
"""
cumsum_path(P::AbstractMatrix) = cumsum(P; dims = 2)
"""
    tailsum(P)

The sum of the path from each date on, `Σ_{s ≥ t} P_s` (forward solution, e.g. an Euler equation with c → 0).
"""
tailsum(P::AbstractMatrix) = reverse(cumsum(reverse(P; dims = 2); dims = 2); dims = 2)

"""
    ar_filter(ρ, U)

The path `x` that solves `x_t = ρ x_{t−1} + u_t`, `x_0 = 0`, given the path `U` of `u`.
"""
function ar_filter(ρ, U::AbstractMatrix)
    X = similar(U, Float64); X[:, 1] = U[:, 1]
    for t in 2:size(U, 2); X[:, t] = ρ .* X[:, t-1] .+ U[:, t]; end
    X
end

"""
    ar1_path(ρ, σ, k, ns, T)

Path of an AR(1) shock with persistence `ρ` and innovation standard deviation `σ`: an `ns × T` matrix whose
row `k` is `σ ρ^(t−1)` and whose other rows are zero (the shock is the `k`-th of the model's `ns` shocks).
"""
function ar1_path(ρ, σ, k, ns, T)
    P = zeros(ns, T); P[k, :] = [σ * ρ^(t - 1) for t in 1:T]
    P
end
