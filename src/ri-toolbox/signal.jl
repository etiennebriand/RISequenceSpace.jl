"""
    optimal_signal(prob, Σ₋, Ω; gain = :direct, tol = 1e-10, maxit = 2000) -> Signal

Signals `S = Γζ + ν` that move the prior covariance `Σ₋` to the optimal posterior (Maćkowiak, Matějka
and Wiederholt 2018):  Γ′Σν⁻¹Γ = Σ⁻¹ − Σ₋⁻¹ = Σ₋^-½ U max(0, 2D/λ − 1) U′ Σ₋^-½, whose rank r (the
number of eigenvalues D > λ/2) is the number of signals.  The gain: `gain = :direct` (default) takes
the closed form K = Σ₋Γ′(ΓΣ₋Γ′ + Σν)⁻¹ at the solution's prior (the stationary prior of these signals
when the problem is solved tightly, as it is here); `gain = :riccati` runs the Riccati equation of
these signals to its steady state instead, started at `Σ₋` (and at the warm-start gain, if any), which
is exact even when the problem was solved loosely, at one n³ step per iteration.
"""
function optimal_signal(prob::RIProblem, Σ₋, Ω; gain = :direct, tol = 1e-10, maxit = 2000)
    gain in (:riccati, :direct) || throw(ArgumentError("gain must be :riccati or :direct"))
    n, λ = size(Σ₋, 1), prob.λ
    _, Rinv, U, D = benefit_decomposition(Σ₋, Ω)
    r = count(>(λ / 2), D)
    r == 0 && return no_signal(n)
    eig = eigen(Symmetric(sym(Rinv * U * Diagonal(max.(2 .* D ./ λ .- 1, 0.0)) * U' * Rinv)); sortby = -)
    Γ = Matrix(eig.vectors[:, 1:r]')
    Σν = Matrix(Diagonal(1 ./ eig.values[1:r]))
    if gain === :direct
        K = (Σ₋ * Γ') / Symmetric(Γ * Σ₋ * Γ' + Σν)
    else
        Kinit = prob.Kinit !== nothing && size(prob.Kinit, 2) == r ? prob.Kinit : nothing
        K, _, _, _ = kalman_riccati(prob.A, prob.B, Γ, Σν; Σ₋init = Σ₋, Kinit = Kinit, tol = tol, maxit = maxit)
    end
    Signal(Γ, Σν, K)
end
