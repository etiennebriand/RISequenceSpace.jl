"""
    kalman_riccati(A, B, Γ, Σν; Σ₋init, Kinit, tol = 1e-10, maxit = 20_000) -> (K, Σ₋, Σ, dist)

Steady-state Kalman filter for the state `ζ_t = A ζ_{t−1} + B ε_t` observed through the signals
`S_t = Γ ζ_t + ν_t`, `ν_t ~ N(0, Σν)` (Γ is r × n).  Returns the gain `K = Σ₋Γ′(ΓΣ₋Γ′ + Σν)⁻¹` (n × r),
the prior covariance `Σ₋ = AΣA′ + BB′`, the posterior covariance `Σ = Σ₋ − KΓΣ₋` and the last change
`dist` of the Riccati iteration.
"""
function kalman_riccati(A, B, Γ, Σν; Σ₋init = nothing, Kinit = nothing, tol = 1e-10, maxit = 20_000)
    n, r = size(A, 1), size(Γ, 1)
    BB = B * B'
    r == 0 && return zeros(n, 0), Matrix{Float64}(BB), Matrix{Float64}(BB), 0.0    # no signal: the gain is all that matters
    Σ₋ = Σ₋init === nothing ? Matrix{Float64}(BB) : copy(Σ₋init)
    K = Kinit === nothing ? (Σ₋ * Γ') / (Γ * Σ₋ * Γ' + Σν) : copy(Kinit)
    dist = Inf
    for _ in 1:maxit
        Σ₋n = A * (Σ₋ - K * Γ * Σ₋) * A' + BB
        Σ₋n = (Σ₋n + Σ₋n') / 2
        Kn = (Σ₋n * Γ') / (Γ * Σ₋n * Γ' + Σν)
        dist = max(maximum(abs, Kn - K), maximum(abs, Σ₋n - Σ₋))
        Σ₋, K = Σ₋n, Kn
        dist < tol && break
    end
    Σ = Σ₋ - K * Γ * Σ₋
    K, Σ₋, (Σ + Σ') / 2, dist
end

"""
    lyapunov(A, Q; tol = 1e-14, maxit = 10_000)

Solution of `Σ = A Σ A′ + Q` by iteration (A stable).
"""
function lyapunov(A, Q; tol = 1e-14, maxit = 10_000)
    Σ = Matrix{Float64}(Q)
    for _ in 1:maxit
        Σn = A * Σ * A' + Q
        Σn = (Σn + Σn') / 2
        norm(Σn - Σ) < tol * max(1.0, norm(Σ)) && return Σn
        Σ = Σn
    end
    Σ
end
