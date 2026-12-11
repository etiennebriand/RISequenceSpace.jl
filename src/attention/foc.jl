"""
    solve_ri(prob; method = :damped, tol, w, maxit, capacity = nothing, criterion = :signal, gain = :direct,
             verbose = false) -> RISolution

Solve the steady state of the attention problem, then extract the optimal signals and their Kalman
gain (`optimal_signal`: `gain = :direct`, default, the closed form at the solution's prior;
`:riccati`, iterated to the Riccati steady state).  Every method runs by default at the same step
(w = 0.5), tolerance (1e-7) and iteration cap (100 000), so that they differ only in the iteration
itself.  `criterion`: convergence judged on the signals (`:signal`, default) or on (Σ₋, Ω)
(`:state`).  `method`:
* `:damped` — `solve_foc` (`criterion`: `:signal`, default, or `:state`);
* `:fast` — the damped iteration with the Cholesky factor of the prior and the attended eigenpairs
  only, `solve_foc_fast` (same fixed point, cheaper steps);
* `:afrouzi_yang` — the iteration of DRIPs.jl, `solve_foc_afrouzi_yang`; `capacity` (bits) solves
  with a fixed information flow instead of a fixed λ (the solution's problem then carries the
  implied λ);
* `:mwy` — the iteration of Miao, Wu and Young (2022) as in their code, `solve_foc_mwy` (the same
  map; the prior is damped and its root updated before the new Ω is built).
"""
function solve_ri(prob::RIProblem; method = :damped, tol = nothing, w = nothing, maxit = nothing, capacity = nothing,
                  criterion = :signal, verbose = false, gain = :direct)
    if method === :afrouzi_yang
        foc = solve_foc_afrouzi_yang(prob; tol = something(tol, 1e-7), w = something(w, 0.5),
                                     maxit = something(maxit, 100_000), capacity = capacity, criterion = criterion)
        foc.λ == prob.λ || (prob = with_cost(prob, foc.λ))
    elseif method === :mwy
        capacity === nothing || throw(ArgumentError("capacity is only available with method = :afrouzi_yang"))
        foc = solve_foc_mwy(prob; tol = something(tol, 1e-7), w = something(w, 0.5), maxit = something(maxit, 100_000))
    elseif method === :fast
        capacity === nothing || throw(ArgumentError("capacity is only available with method = :afrouzi_yang"))
        foc = solve_foc_fast(prob; tol = something(tol, 1e-7), w = something(w, 0.5), maxit = something(maxit, 100_000))
    else
        capacity === nothing || throw(ArgumentError("capacity is only available with method = :afrouzi_yang"))
        method === :damped || throw(ArgumentError("method must be :damped, :fast, :afrouzi_yang or :mwy"))
        foc = solve_foc(prob; tol = something(tol, 1e-7), w = something(w, 0.5), maxit = something(maxit, 100_000), criterion = criterion)
    end
    verbose && println("attention problem ($method): $(foc.iter) iterations, error $(foc.err), converged $(foc.converged)")
    sig = optimal_signal(prob, foc.Σ₋, foc.Ω; gain = gain)
    RISolution(prob, foc.Σ, foc.Σ₋, foc.Ω, foc.Λ, foc.bits, sig, foc.err, foc.iter, foc.converged)
end

sym(M) = (M + M') / 2

"Symmetric square root of a positive semidefinite matrix and its (pseudo-)inverse."
function sqrt_psd(M)
    eig = eigen(Symmetric(sym(M)))
    s = sqrt.(max.(eig.values, 0.0)); sinv = [x > 1e-12 * maximum(s) ? 1 / x : 0.0 for x in s]
    eig.vectors * Diagonal(s) * eig.vectors', eig.vectors * Diagonal(sinv) * eig.vectors'
end

"""
Eigendecomposition of the benefit of information in the prior's metric,  Σ₋^½ Ω Σ₋^½ = U D U′.
Directions with D > λ/2 are attended; the posterior shrinks them to λ/(2D) of the prior.
Returns Σ₋^½, Σ₋^-½, U and D.
"""
function benefit_decomposition(Σ₋, Ω)
    R, Rinv = sqrt_psd(Σ₋)
    eig = eigen(Symmetric(sym(R * Ω * R)))
    R, Rinv, eig.vectors, max.(eig.values, 0.0)
end

"One evaluation of the fixed-point map (Σ₋, Ω) ↦ (Σ₋′, Ω′), plus the posterior and the shrinkage factors."
function foc_map(prob::RIProblem, Σ₋, Ω)
    λ, A = prob.λ, prob.A
    R, Rinv, U, D = benefit_decomposition(Σ₋, Ω)
    shrink = [d > λ / 2 ? λ / (2d) : 1.0 for d in D]
    RU = R * U
    Σ = sym(RU * Diagonal(shrink) * RU')
    Ωn = sym(prob.Ω0 + prob.β * (A' * Rinv) * U * Diagonal(min.(D, λ / 2)) * U' * (Rinv * A))
    sym(A * Σ * A' + prob.BB), Ωn, Σ, (Rinv = Rinv, U = U, D = D, shrink = shrink)
end

"""
The signals' information matrix Γ′Σν⁻¹Γ = Σ⁻¹ − Σ₋⁻¹ = Σ₋^-½ U max(2D/λ − 1, 0) U′ Σ₋^-½ at a point of
the iteration, from which the optimal signals are built (`optimal_signal`).  Bounded even when the
prior is not (the variance of an unattended unit-root direction grows every iteration, so a
criterion on Σ₋ never settles although the signals have).
"""
information_matrix(prob::RIProblem, d) = sym(d.Rinv * d.U * Diagonal(max.(2 .* d.D ./ prob.λ .- 1, 0.0)) * d.U' * d.Rinv)

"""
    solve_foc(prob; tol, w, maxit, criterion = :signal)

Fixed point of the first-order conditions of the attention problem in (Σ₋, Ω) by the damped
iteration z ← (1 − w)z + w·f(z).  Convergence (`criterion`): `:signal` (default), the relative change of
the signals' information matrix Σ⁻¹ − Σ₋⁻¹ (`information_matrix`) and of the benefit Ω, i.e. of what
the optimal signals are built from; `:state`, the relative change of (Σ₋, Ω), which never settles
when an unattended direction has a unit root.  If `maxit` is reached, the iterate with the smallest
error is returned.  Returns a NamedTuple (Σ, Σ₋, Ω, Λ, bits, err, iter, converged).
"""
function solve_foc(prob::RIProblem; tol = 1e-7, w = 0.5, maxit = 100_000, criterion = :signal)
    criterion in (:signal, :state) || throw(ArgumentError("criterion must be :signal or :state"))
    n = size(prob.A, 1)
    pack(Σ₋, Ω) = vcat(vec(Σ₋), vec(Ω))
    unpack(z) = (sym(reshape(z[1:n^2], n, n)), sym(reshape(z[n^2+1:end], n, n)))
    z = pack(sym(prob.Σ₋init), sym(prob.Ωinit))
    err, iter, best = Inf, 0, (Inf, copy(z))
    Mprev = nothing
    while iter < maxit
        iter += 1
        Σ₋, Ω = unpack(z)
        Σ₋n, Ωn, _, d = foc_map(prob, Σ₋, Ω)
        fz = pack(Σ₋n, Ωn)
        if criterion === :state
            err = norm(Σ₋n - Σ₋) / max(norm(Σ₋), 1e-12) + norm(Ωn - Ω) / max(norm(Ω), 1e-12)
        else
            M = information_matrix(prob, d)
            err = Mprev === nothing ? Inf : norm(M - Mprev) / max(norm(M), norm(Mprev), 1e-12) + norm(Ωn - Ω) / max(norm(Ω), 1e-12)
            Mprev = M
        end
        err < best[1] && (best = (err, copy(fz)))
        err < tol && (z = fz; break)                  # return the updated iterate, never the stale starting point
        z = (1 - w) * z + w * fz
    end
    converged = err < tol
    converged || (z = best[2]; err = best[1])
    Σ₋, Ω = unpack(z)
    _, _, Σ, d = foc_map(prob, Σ₋, Ω)
    Λ = sym(d.Rinv * d.U * Diagonal(max.(prob.λ / 2 .- d.D, 0.0)) * d.U' * d.Rinv)
    bits = -sum(log2, d.shrink) / 2               # ½ log2 det(Σ₋)/det(Σ)
    (Σ = Σ, Σ₋ = Σ₋, Ω = Ω, Λ = Λ, bits = bits, err = err, iter = iter, converged = converged)
end
