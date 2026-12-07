#==============================================================================
  Beliefs of an inattentive agent about other variables: forecasts, forecast errors,
  Coibion–Gorodnichenko regressions.  The observables are given as a state space (A_obs, B_obs) on
  the same innovations as the agent's state, with the observables in its first nv rows (e.g. a VARMA
  fitted with VARMAToolbox).
==============================================================================#

"""
    augment_state_space(sol, A_obs, B_obs, nv) -> NamedTuple

Stack the agent's state and an observable state driven by the same innovations,

    ζ_aug = [ζ; ζ_obs],   A_aug = blockdiag(A, A_obs),   B_aug = [B; B_obs],

with the agent's signals loading only on its own state (`Γ_aug = [Γ 0]`), and solve the steady-state
filter.  Returns `A_aug`, `B_aug`, `Γ_aug`, `K_aug`, `Σ₋_aug` (prior covariance), `Σ_aug` (posterior
covariance), `Σ_struct` (the part of the posterior due to the innovations only, for aggregate
forecast errors), `var_idx` (rows of the observables in `ζ_aug`), `ρ_max` (spectral radius of
`A_obs`) and the last change `dist` of the Riccati iteration.
"""
function augment_state_space(sol::RISolution, A_obs, B_obs, nv::Int)
    A, B, s = sol.problem.A, sol.problem.B, sol.signal
    n, no, r = size(A, 1), size(A_obs, 1), size(s)
    ρ_max = maximum(abs, eigvals(A_obs))
    ρ_max ≥ 1 && @warn "observable state space is not stable (ρ_max = $ρ_max)"
    A_aug = [A zeros(n, no); zeros(no, n) A_obs]
    B_aug = [B; B_obs]
    Γ_aug = [s.Γ zeros(r, no)]
    Σ₋init = [sol.Σ₋ zeros(n, no); zeros(no, n) lyapunov(A_obs, B_obs * B_obs')]
    K_aug, Σ₋_aug, Σ_aug, dist = kalman_riccati(A_aug, B_aug, Γ_aug, s.Σν; Σ₋init = Σ₋init, maxit = 10_000)
    dist > 1e-8 && @warn "Riccati did not converge (dist = $dist)"
    IKΓ = I - K_aug * Γ_aug
    Σ_struct = lyapunov(IKΓ * A_aug, IKΓ * B_aug * B_aug' * IKΓ')
    (A_aug = A_aug, B_aug = B_aug, Γ_aug = Γ_aug, K_aug = K_aug, Σ₋_aug = Σ₋_aug, Σ_aug = Σ_aug,
     Σ_struct = Σ_struct, var_idx = n .+ (1:nv), ρ_max = ρ_max, dist = dist)
end

"""
    forecast_irf(ζ, ζ̂, A, var_idx; h = 3) -> (forecasts, fe)

h-step-ahead forecasts `A^h ζ̂_t` of the variables `var_idx` and forecast errors `ζ_{t+h} − A^h ζ̂_t`
along impulse responses (ζ, ζ̂: n × shocks × T).  Arrays are nv × shocks × T × h (errors NaN past T).
"""
function forecast_irf(ζ, ζ̂, A, var_idx; h = 3)
    nv, ns, T = length(var_idx), size(ζ, 2), size(ζ, 3)
    forecasts = zeros(nv, ns, T, h); fe = fill(NaN, nv, ns, T, h)
    Ah = Matrix{Float64}(I, size(A)...)
    for hh in 1:h
        Ah = A * Ah
        for k in 1:ns, t in 1:T
            f = (Ah * ζ̂[:, k, t])[var_idx]
            forecasts[:, k, t, hh] = f
            t + hh ≤ T && (fe[:, k, t, hh] = ζ[var_idx, k, t+hh] - f)
        end
    end
    (forecasts = forecasts, fe = fe)
end

"""
    cg_beta(ζ, ζ̂, A, var_idx; h = 1:4) -> nv × length(h)

Coibion–Gorodnichenko coefficient cov(FE, FR)/var(FR) of the h-step forecast error
`FE = ζ_{t+h} − E_t ζ_{t+h}` on the revision `FR = E_t ζ_{t+h} − E_{t−1} ζ_{t+h}`, pooled over the
impulse responses.  A positive coefficient: under-reaction.
"""
function cg_beta(ζ, ζ̂, A, var_idx; h = 1:4)
    hs = collect(h); nv, ns, T = length(var_idx), size(ζ, 2), size(ζ, 3)
    coef = zeros(nv, length(hs))
    for (j, hh) in enumerate(hs)
        Ah = A^hh
        for (vi, v) in enumerate(var_idx)
            fe = Float64[]; fr = Float64[]
            for k in 1:ns, t in 2:T-hh
                push!(fe, ζ[v, k, t+hh] - (Ah * ζ̂[:, k, t])[v])
                push!(fr, (Ah * (ζ̂[:, k, t] - A * ζ̂[:, k, t-1]))[v])
            end
            vfr = var(fr)
            coef[vi, j] = vfr > 1e-12 ? cov(fe, fr) / vfr : 0.0
        end
    end
    coef
end

"""
    forecast_mae(A, B, Σ, var_idx; h = 0:4) -> (MAE, FEvar)

Mean absolute h-step forecast error from the steady-state posterior covariance `Σ`:
`Var(FE_h) = A^h Σ A^h′ + Σ_{j<h} A^j BB′ A^j′`,  MAE = √(2/π)·√Var (Gaussian).
"""
function forecast_mae(A, B, Σ, var_idx; h = 0:4)
    hs = collect(h); BB = B * B'
    FEvar = zeros(length(var_idx), length(hs))
    for (j, hh) in enumerate(hs)
        V = A^hh * Σ * (A^hh)' + sum((A^i * BB * (A^i)' for i in 0:hh-1); init = zero(BB))
        FEvar[:, j] = diag(V)[var_idx]
    end
    (MAE = sqrt(2 / π) .* sqrt.(max.(FEvar, 0.0)), FEvar = FEvar)
end

"""
    forecast_mae_irf(ζ, ζ̂, A, var_idx, nε; h = 0:4) -> (MAE, FEvar, var_est, var_fut)

`forecast_mae` computed from impulse responses by Parseval.  `ζ`, `ζ̂` must contain the responses to
all shocks: the innovations (columns 1:nε) and the noise in the signals (the rest).
"""
function forecast_mae_irf(ζ, ζ̂, A, var_idx, nε; h = 0:4)
    hs = collect(h); nv, nsh, T = length(var_idx), size(ζ, 2), size(ζ, 3)
    var_est = zeros(nv, length(hs)); var_fut = zeros(nv, length(hs))
    for (j, hh) in enumerate(hs)
        Ah = A^hh
        for k in 1:nsh, t in 1:T-hh
            f = (Ah * ζ̂[:, k, t])[var_idx]
            var_est[:, j] .+= (ζ[var_idx, k, t+hh] - f) .^ 2
        end
        for k in 1:nε, τ in 1:hh
            var_fut[:, j] .+= ζ[var_idx, k, τ] .^ 2
        end
    end
    FEvar = var_est + var_fut
    (MAE = sqrt(2 / π) .* sqrt.(FEvar), FEvar = FEvar, var_est = var_est, var_fut = var_fut)
end

"""
    forecast_mae_cumsum(A, B, Σ, var_idx; horizons = 1:4) -> (MAE, FEvar, var_est, var_fut)

MAE of the forecast of the sum `Σ_{h ∈ horizons} ζ_{t+h}` (e.g. annual inflation from quarterly
rates), with the full covariance of the per-horizon errors:
`FE = A_sum (ζ_t − ζ̂_t) + Σ_k A_k B ε_{t+k}`,  `A_sum = Σ_h A^h`,  `A_k = Σ_{h ≥ k} A^{h−k}`.
"""
function forecast_mae_cumsum(A, B, Σ, var_idx; horizons = 1:4)
    hs = collect(horizons); @assert all(≥(1), hs) "horizons must be ≥ 1"
    BB = B * B'; hmax = maximum(hs)
    A_sum = sum(A^h for h in hs)
    V_fut = zero(BB)
    for k in 1:hmax
        A_k = sum((A^(h - k) for h in hs if h ≥ k); init = zero(A))
        V_fut += A_k * BB * A_k'
    end
    V_est = A_sum * Σ * A_sum'
    var_est = diag(V_est)[var_idx]; var_fut = diag(V_fut)[var_idx]; FEvar = var_est + var_fut
    (MAE = sqrt(2 / π) .* sqrt.(max.(FEvar, 0.0)), FEvar = FEvar, var_est = var_est, var_fut = var_fut)
end

"""
    cross_sectional_covariance(K, Γ, Σν, A, Ψ; tol = 1e-8, maxit = 1000) -> (ΨVΨ′, V, dist)

Cross-sectional covariance `V` of the agents' estimates induced by the idiosyncratic noise in their
signals, V = (I − KΓ) A V A′ (I − KΓ)′ + K Σν K′, and that of their actions, ΨVΨ′.  (For idiosyncratic
shocks, the cross-sectional covariance is the covariance of the process itself.)
"""
function cross_sectional_covariance(K, Γ, Σν, A, Ψ; tol = 1e-8, maxit = 1000)
    IKΓ = I - K * Γ; Q = K * Σν * K'
    V = Q; dist = Inf
    for _ in 1:maxit
        Vn = IKΓ * A * V * A' * IKΓ' + Q
        dist = maximum(abs, Vn - V); V = Vn
        dist < tol && break
    end
    Ψ * V * Ψ', V, dist
end
