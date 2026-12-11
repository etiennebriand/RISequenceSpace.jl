#==============================================================================
  fast_foc.jl — the iteration with the structure of the problem exploited (`method = :fast`).
  Same fixed point as `solve_foc`; cheaper steps.

  One step of `foc_map` eigendecomposes the prior (for its symmetric square root Σ₋^½) and then the
  matrix Σ₋^½ Ω Σ₋^½, two dense n³ operations.  Two facts remove both:
    * any square root of the prior will do: with its Cholesky factor C (Σ₋ = CC′), the matrix C′ΩC has
      the same eigenvalues as Σ₋^½ Ω Σ₋^½, and its attended eigenvectors give the same posterior — a
      third of n³ instead of an eigendecomposition;
    * only the attended eigenpairs (D_a, U_a) matter: the posterior Σ = Σ₋ − C U_a (I − λ/2 D_a⁻¹) U_a′ C′,
      the next benefit Ω′ = Ω0 + β A′ (Ω − C⁻ᵀ U_a (D_a − λ/2 I) U_a′ C⁻¹) A and the signals' information
      matrix Σ⁻¹ − Σ₋⁻¹ = C⁻ᵀ U_a (2/λ D_a − I) U_a′ C⁻¹ are all rank-r updates, r the number of
      eigenvalues of C′ΩC above λ/2.
  The number of attended directions (signals) never exceeds the number of actions na (Afrouzi and
  Yang 2021), so a basis V of na + 1 vectors is enough: the top na + 1 eigenpairs are found by
  subspace iteration on v ↦ C′Ω(Cv), without forming C′ΩC, starting from the basis found at the
  previous step, and the (na+1)-th computed eigenvalue below λ/2 indicates that no attended direction
  is missed.  The two products with the transition matrix, AΣA′ and A′(·)A, are done with A stored as
  sparse when at most a tenth of its entries are nonzero (`transition_pair`; the history of
  innovations is a shift), so that they cost O(n²).  A step then costs n³/3 (Cholesky) + O(na n²).

  The iteration itself is the damped one of `solve_foc`.  The signals are extracted at the end as for
  every method (`optimal_signal`).
==============================================================================#

"A fixed, full-rank n × p starting basis (deterministic: the same solve gives the same iterations and timings every run)."
start_basis(n, p) = [sin(0.7i + 1.3j + 0.1i * j) for i in 1:n, j in 1:p]

"""
    transition_pair(A) -> (A, A′)

The transition matrix and its transpose as the fast map multiplies by them: sparse when at most a
tenth of the entries of `A` are nonzero, as given otherwise.  The products are the same; only their
cost changes (O(n²) instead of n³ for a history of innovations, whose transition is a shift).
"""
transition_pair(A::AbstractMatrix) = count(!iszero, A) ≤ length(A) ÷ 10 ? (sparse(A), sparse(A')) : (A, A')

"""
Workspace of the fast map: the current orthonormal basis `V` of the subspace iteration, the number
of attended directions `r`, and the transition matrix and its transpose as the map multiplies by
them (`transition_pair`).
"""
mutable struct FastWorkspace
    V::Matrix{Float64}
    r::Int
    projections::Int                                 # how many steps needed the prior projected back onto the positive definite matrices
    A::AbstractMatrix{Float64}
    At::AbstractMatrix{Float64}
end
FastWorkspace(A::AbstractMatrix) = FastWorkspace(zeros(size(A, 1), 0), 1, 0, transition_pair(A)...)

"""
    top_eigs!(ws, apply!, n, p; tol, maxit) -> (vals, V)

The `p` largest eigenpairs of a symmetric positive semidefinite operator (`apply!(Y, V)` writes the
operator applied to the columns of V into Y), by subspace iteration with Rayleigh–Ritz, starting
from `ws.V`.  `vals` descending, `V` orthonormal (n × p).
"""
function top_eigs!(ws::FastWorkspace, apply!, n::Int, p::Int; tol = 1e-10, maxit = 400)
    V0 = ws.V
    if size(V0, 1) == n && size(V0, 2) > 0
        p > size(V0, 2) && (V0 = hcat(V0, start_basis(n, p)[:, size(V0, 2)+1:p]))
        V = Matrix(qr(V0[:, 1:p]).Q)
    else
        V = Matrix(qr(start_basis(n, p)).Q)
    end
    Y = similar(V); vals = fill(Inf, p)
    for _ in 1:maxit
        apply!(Y, V)
        eig = eigen(Symmetric(sym(V' * Y)))                             # Rayleigh–Ritz on the current basis
        new = reverse(eig.values); rot = eig.vectors[:, end:-1:1]
        done = maximum(abs.(new .- vals) ./ max.(abs.(new), 1e-300)) < tol
        vals = new
        V = Matrix(qr(Y * rot).Q)                                       # next basis: the operator applied, Ritz-rotated
        done && break
    end
    ws.V = V
    (vals, V)
end

"""
    foc_map_fast(prob, Σ₋, Ω, ws) -> (Σ₋′, Ω′, Σ, d)

One step of the fixed-point map using the Cholesky factor of the prior and the attended eigenpairs
only (see the file header).  `d` carries what the rest of the iteration needs: the signals'
information matrix `M`, the bits, `r`, the attended eigenvalues `Da`, the signal loadings
`Γa = C⁻ᵀU_a` and the Cholesky factor `C`.
"""
function foc_map_fast(prob::RIProblem, Σ₋, Ω, ws::FastWorkspace)
    λ, BB, Ω0, β = prob.λ, prob.BB, prob.Ω0, prob.β
    A, At = ws.A, ws.At                                                  # sparse where that pays (`transition_pair`)
    n = size(A, 1)
    Σs = sym(Σ₋); ridge = 1e-13 * tr(Σs) / n
    chol = cholesky(Symmetric(Σs + ridge * I); check = false)
    issuccess(chol) || (chol = cholesky(Symmetric(Σs + 1e6 * ridge * I); check = false))
    if !issuccess(chol)                                                  # the prior left the positive definite matrices (cancellation at
        eig = eigen(Symmetric(Σs)); floor = 1e-10 * max(maximum(eig.values), eps())   # extreme attention): projected back by flooring its
        Σs = sym(eig.vectors * Diagonal(max.(eig.values, floor)) * eig.vectors')       # eigenvalues, rare (counted in `ws.projections`)
        ws.projections += 1
        chol = cholesky(Symmetric(Σs); check = false); issuccess(chol) || throw(PosDefException(1))
    end
    C = chol.L
    apply!(Y, V) = (Y .= C' * (Ω * (C * V)))
    na = size(prob.Ψ, 1); p = min(na + 1, n)                             # at most na signals (Afrouzi and Yang 2021), one more to check
    vals, V = top_eigs!(ws, apply!, n, p)
    r = count(>(λ / 2), vals)
    r ≤ na || @warn "fast map: $r eigenvalues above λ/2 with $na actions (more signals than actions; the basis has $p vectors)" maxlog = 3
    r = min(r, na)
    Ua = V[:, 1:r]; Da = max.(vals[1:r], λ / 2)
    CUa = C * Ua                                                         # n × r
    Σ = sym(Σs - CUa * Diagonal(1 .- λ ./ (2 .* Da)) * CUa')           # the posterior: a rank-r update of the prior (as factored)
    Σ₋n = sym(A * Σ * At + BB)
    Γa = C' \ Ua                                                         # C⁻ᵀ U_a, n × r
    Ωn = sym(Ω0 + β * At * (Ω - Γa * Diagonal(Da .- λ / 2) * Γa') * A)
    M = sym(Γa * Diagonal(2 .* Da ./ λ .- 1) * Γa')                      # the signals' information matrix Σ⁻¹ − Σ₋⁻¹
    bits = sum(log2.(2 .* Da ./ λ)) / 2
    ws.r = r
    Σ₋n, Ωn, Σ, (M = M, bits = bits, r = r, Da = Da, Γa = Γa, C = C)
end

"""
    solve_foc_fast(prob; tol = 1e-7, w = 0.5, maxit = 100_000)

The fixed point with `foc_map_fast` steps, by the damped iteration z ← (1 − w) z + w f(z).
Convergence on the signals' information matrix and Ω, as the `:signal` criterion of `solve_foc`.
Returns the NamedTuple of `solve_foc`.
"""
function solve_foc_fast(prob::RIProblem; tol = 1e-7, w = 0.5, maxit = 100_000)
    n = size(prob.A, 1); ws = FastWorkspace(prob.A)
    pack(Σ₋, Ω) = vcat(vec(Σ₋), vec(Ω))
    unpack(z) = (sym(reshape(z[1:n^2], n, n)), sym(reshape(z[n^2+1:end], n, n)))
    Mprev = Ref{Union{Nothing,Matrix{Float64}}}(nothing)
    function step(z)
        Σ₋, Ω = unpack(z)
        Σ₋n, Ωn, _, d = try foc_map_fast(prob, Σ₋, Ω, ws) catch ex
            ex isa PosDefException || rethrow()
            error("solve_foc_fast: the prior left the positive definite matrices (step w = $w too large for this problem; lower it)")
        end
        err = Mprev[] === nothing ? Inf : norm(d.M - Mprev[]) / max(norm(d.M), norm(Mprev[]), 1e-12) + norm(Ωn - Ω) / max(norm(Ω), 1e-12)
        Mprev[] = d.M
        (pack(Σ₋n, Ωn), err)
    end
    z = pack(sym(prob.Σ₋init), sym(prob.Ωinit)); err = Inf; iter = 0; best = (Inf, copy(z))
    while iter < maxit
        iter += 1; fz, err = step(z)
        err < best[1] && (best = (err, copy(fz)))
        err < tol && (z = fz; break)
        z = (1 - w) * z + w * fz
    end
    err < tol || (z = best[2]; err = best[1])
    Σ₋, Ω = unpack(z)
    _, _, Σ, d = foc_map_fast(prob, Σ₋, Ω, ws)
    # the no-forgetting multiplier Λ = C⁻ᵀ (λ/2 I − C′ΩC)₊ C⁻¹ = λ/2 Σ₋⁻¹ − Ω + C⁻ᵀ U_a (D_a − λ/2 I) U_a′ C⁻¹
    Σ₋inv = d.C' \ (d.C \ Matrix(1.0I, n, n))
    Λ = sym(prob.λ / 2 .* Σ₋inv .- Ω .+ d.Γa * Diagonal(d.Da .- prob.λ / 2) * d.Γa')
    (Σ = Σ, Σ₋ = Σ₋, Ω = Ω, Λ = Λ, bits = d.bits, err = err, iter = iter, converged = err < tol)
end
