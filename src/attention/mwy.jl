#==============================================================================
  The steady-state iteration of Miao, Wu and Young (2022), as in their code (RI_SS_FOC).
  The map is the one of `solve_foc` and of Afrouzi–Yang (with the prior's square root Σ₋^½ and
  Σ₋^½ Ω Σ₋^½ = U D U′, the posterior Σ = Σ₋^½ U min(λ/(2D), 1) U′ Σ₋^½, the next prior AΣA′ + BB′ and
  the next benefit Ω0 + β A′ Σ₋^-½ U min(D, λ/2) U′ Σ₋^-½ A) in their order: the new prior is damped
  first and its square root updated, the new Ω is built with that updated root (and the current
  U, D), then damped.  Both are damped with weight w on the new iterate (default 0.5, as for every
  method; their code uses 0.2); convergence is judged on the relative change of (Σ₋, Ω), and the
  iterate with the smallest error is returned at the cap.
==============================================================================#

"""
    solve_foc_mwy(prob; tol = 1e-7, w = 0.5, maxit = 100_000)

The Miao–Wu–Young iteration on the first-order conditions (see the file header).  Returns the
NamedTuple of `solve_foc`: (Σ, Σ₋, Ω, Λ, bits, err, iter, converged).
"""
function solve_foc_mwy(prob::RIProblem; tol = 1e-7, w = 0.5, maxit = 100_000)
    λ, β, A, BB, Ω0 = prob.λ, prob.β, prob.A, prob.BB, prob.Ω0
    Σ₋, Ω = sym(prob.Σ₋init), sym(prob.Ωinit)
    R, Rinv = sqrt_psd(Σ₋)
    err, iter, best = Inf, 0, (Inf, Σ₋, Ω)
    while err > tol && iter < maxit
        iter += 1
        eig = eigen(Symmetric(sym(R * Ω * R))); U = eig.vectors; D = max.(eig.values, 0.0)
        shrink = [d ≥ λ / 2 ? λ / (2d) : 1.0 for d in D]
        Σ = sym(R * U * Diagonal(shrink) * U' * R)
        Σ₋n = sym(A * Σ * A' + BB)
        errΣ = norm(Σ₋n - Σ₋) / max(norm(Σ₋), 1e-300)
        Σ₋ = sym(w * Σ₋n + (1 - w) * Σ₋)                                       # the prior first, then its root
        R, Rinv = sqrt_psd(Σ₋)
        Ωn = sym(Ω0 + β * (A' * Rinv) * U * Diagonal(min.(D, λ / 2)) * U' * (Rinv * A))   # with the updated root
        err = errΣ + norm(Ωn - Ω) / max(norm(Ω), 1e-300)
        Ω = sym(w * Ωn + (1 - w) * Ω)
        err < best[1] && (best = (err, Σ₋, Ω))
    end
    converged = err ≤ tol
    converged || ((err, Σ₋, Ω) = best)
    _, _, Σ, d = foc_map(prob, Σ₋, Ω)
    Λ = sym(d.Rinv * d.U * Diagonal(max.(λ / 2 .- d.D, 0.0)) * d.U' * d.Rinv)
    (Σ = Σ, Σ₋ = Σ₋, Ω = Ω, Λ = Λ, bits = -sum(log2, d.shrink) / 2, err = err, iter = iter, converged = converged)
end
