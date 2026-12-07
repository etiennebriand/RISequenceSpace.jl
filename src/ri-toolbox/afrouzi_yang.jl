#==============================================================================
  The steady-state algorithm of Afrouzi and Yang (DRIPs.jl), returning the same objects as
  `solve_foc`: `solve_ri(prob; method = :afrouzi_yang)` works with the rest of the toolbox
  (optimal_signal, ri_irf, beliefs, the sequence-space agents).

  It iterates on the same first-order conditions as `solve_foc` (with the prior's square root
  Σ₋^½ and Σ₋^½ Ω Σ₋^½ = U D U′, the posterior is Σ = Σ₋^½ U min(λ/(2D), 1) U′ Σ₋^½, the next prior
  AΣA′ + BB′ and the next benefit Ω0 + β A′ Σ₋^-½ U min(D, λ/2) U′ Σ₋^-½ A) in the order of DRIPs.jl:
  the posterior is built from the square root of the previous prior, the square root is updated
  afterwards, convergence is judged on the relative change of (Σ₋, Ω) in the 1-norm
  (`criterion = :state`; `solve_ri` passes `:signal`, the change of the signals' information matrix),
  and entries of Ω below 1e-10 are set to zero.
==============================================================================#

"""
    solve_foc_afrouzi_yang(prob; tol = 1e-7, w = 0.5, maxit = 100_000, capacity = nothing, criterion = :state,
                           adaptive = false, patience = 25, w_min = 0.1)

The Afrouzi–Yang iteration on (Σ₋, Ω) (see the file header).  `w` is the weight on the new iterate
(the default of DRIPs.jl is 1; here 0.5, as for every method); with `adaptive` the weight is halved,
down to `w_min`, whenever the error has not fallen for `patience` iterations (an iteration with a
large weight can oscillate between two attended sets).  `capacity` (bits): solve instead with a fixed
information flow, λ being adjusted each iteration so that ½ log2 det(Σ₋)/det(Σ) = capacity; the
implied λ is returned.  Returns the NamedTuple of `solve_foc`, plus `λ`.
"""
function solve_foc_afrouzi_yang(prob::RIProblem; tol = 1e-7, w = 0.5, maxit = 100_000, capacity = nothing, criterion = :state,
                                adaptive = false, patience = 25, w_min = 0.1)
    criterion in (:signal, :state) || throw(ArgumentError("criterion must be :signal or :state"))
    A, BB, Ω0, β = prob.A, prob.BB, prob.Ω0, prob.β
    n = size(A, 1)
    λ = prob.λ
    Σ₋, Ω = sym(prob.Σ₋init), sym(prob.Ωinit)
    R = sqrt_psd(Σ₋)[1]
    Σ₋n, Ωn = Σ₋, Ω
    err, iter = Inf, 0
    Mprev = nothing
    errprev, rising = Inf, 0
    while err > tol && iter < maxit
        eig = eigen(Symmetric(sym(R * Ω * R))); D = max.(eig.values, 0.0); U = eig.vectors
        # fixed capacity: the λ at which the attended directions deliver `capacity` bits
        capacity === nothing || (λ = 2 * (2^(2capacity) / prod(max.(D, λ / 2)))^(-1 / n))
        Σ = sym(R * U * Diagonal(min.(λ ./ (2 .* max.(D, eps())), 1.0)) * U' * R)
        R, Rinv = sqrt_psd(Σ₋)
        Σ₋n = sym(A * Σ * A' + BB)
        Ωn = sym(Ω0 + β * A' * Rinv * U * Diagonal(min.(D, λ / 2)) * U' * Rinv * A)
        if criterion === :state
            err = norm(Σ₋n - Σ₋, 1) / norm(Σ₋, 1) + norm(Ωn - Ω, 1) / norm(Ω, 1)
        else
            M = sym(Rinv * U * Diagonal(max.(2 .* D ./ λ .- 1, 0.0)) * U' * Rinv)
            err = Mprev === nothing ? Inf : norm(M - Mprev, 1) / max(norm(M, 1), norm(Mprev, 1), 1e-12) + norm(Ωn - Ω, 1) / norm(Ω, 1)
            Mprev = M
        end
        # adaptive weight: an iteration that oscillates (the error has not fallen over `patience`
        # iterations) gets a smaller weight, down to w_min; the fixed point is the same
        if adaptive && w > w_min
            rising = err ≥ errprev ? rising + 1 : 0
            rising ≥ patience && (w = max(w / 2, w_min); rising = 0)
            errprev = min(errprev, err)
        end
        Σ₋ = w * Σ₋n + (1 - w) * Σ₋
        Ω = w * Ωn + (1 - w) * Ω
        Ω = (abs.(Ω) .> 1e-10) .* Ω
        iter += 1
    end
    p = λ == prob.λ ? prob : with_cost(prob, λ)
    _, _, Σ, d = foc_map(p, Σ₋n, Ωn)            # posterior and multiplier at the returned (Σ₋, Ω)
    Λ = sym(d.Rinv * d.U * Diagonal(max.(λ / 2 .- d.D, 0.0)) * d.U' * d.Rinv)
    (Σ = Σ, Σ₋ = Σ₋n, Ω = Ωn, Λ = Λ, bits = -sum(log2, d.shrink) / 2, err = err, iter = iter,
     converged = err ≤ tol, λ = λ)
end
