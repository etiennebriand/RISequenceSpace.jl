#==============================================================================
  Approximating impulse responses by finite state spaces.

  Three sources of spurious complex roots in unrestricted VARMA projections:
  (1) nodes on the real segment discount long horizons
  geometrically and spend half the grid on the Nyquist end; (2) the linearized (equation-error)
  fit creates near-cancelling pole–zero pairs; (3) low-order rational approximants of a delay have
  complex poles.  Accordingly:
    * with the impulse responses in hand, fit in the time domain (equal weight per horizon);
    * with values at nodes, put the nodes on a circle of radius close to one;
    * restrict the admissible set: `real_poles = true` rejects fits with complex poles.
==============================================================================#

"Nodes on the circle of radius r (equal weight per frequency, no geometric discounting of horizons)."
circle_nodes(N::Int = 128; r = 0.98) = [r * cis(2π * k / N) for k in 0:N-1]
"Equispaced nodes on the real segment [−0.99, 0.99]."
real_nodes(N::Int = 50) = collect(range(-0.99, 0.99; length = N))

"True if the transition matrix `A` has eigenvalues z with `|imag(z)| > tol_ratio·|z|`."
has_complex_poles(A; tol_ratio = 0.05) = any(z -> abs(z) > 1e-12 && abs(imag(z)) > tol_ratio * abs(z), eigvals(A))

"""
    fit_varma(irs, (P, Q)) -> Varma

Time-domain VARMA(P,Q) fit of impulse responses `irs` (nv × ns × T), valid for any P, Q:
AR from the pure-AR tail `ψ_k = Σ_j AR_j ψ_{k−j}` (k ≥ max(Q+2, P+1)) by least squares, then
`MA_{k−1} = ψ_k − Σ_j AR_j ψ_{k−j}` for k = 1…Q+1 (exact head).
"""
function fit_varma(irs::AbstractArray{<:Real,3}, order)
    P, Q = order
    m, n, T = size(irs)
    ψ(k) = irs[:, :, k]
    AR = Matrix{Float64}[]
    if P > 0
        ks = max(Q + 2, P + 1):T
        length(ks) * n ≥ P * m || throw(ArgumentError("horizon too short to identify AR($P) with Q = $Q"))
        Y = hcat((ψ(k) for k in ks)...)
        X = hcat((vcat((ψ(k - j) for j in 1:P)...) for k in ks)...)
        S = Y / X
        AR = [S[:, (j-1)*m+1:j*m] for j in 1:P]
    end
    MA = [ψ(k) - sum((AR[j] * ψ(k - j) for j in 1:min(P, k - 1)); init = zeros(m, n)) for k in 1:Q+1]
    Varma(AR, MA)
end

"""
    fit_varma_nodes(fz, z, P, Q; rtol = 1e-6, atol = 0.0) -> Varma

VARMA(P,Q) with real coefficients fitted to values of a transfer function at nodes `z` (fz is
m × n × nz, complex for complex nodes), by the linearized criterion
`Σ_j ‖Ψ(z_j) − Σ_i AR_i z_j^i Ψ(z_j) − Σ_i MA_i z_j^i‖²` (real and imaginary parts stacked;
singular values below `max(rtol·σ_max, atol)` truncated).  Prefer nodes on a circle
(`circle_nodes`) to nodes on the real segment (`real_nodes`).
"""
function fit_varma_nodes(fz::AbstractArray{<:Number,3}, z::AbstractVector, P::Int, Q::Int; rtol = 1e-6, atol = 0.0)
    m, n, nz = size(fz)
    Y = hcat((fz[:, :, j] for j in 1:nz)...)                                        # m × n·nz
    R = hcat((vcat((z[j]^i * fz[:, :, j] for i in 1:P)..., (z[j]^i * I(n) for i in 0:Q)...) for j in 1:nz)...)
    Yr, Rr = [real(Y) imag(Y)], [real(R) imag(R)]
    sv = svd(Rr)
    keep = sv.S .> max(rtol * sv.S[1], atol)
    X = Yr * sv.V[:, keep] * Diagonal(1 ./ sv.S[keep]) * sv.U[:, keep]'
    Varma([X[:, (i-1)*m+1:i*m] for i in 1:P], [X[:, P*m+i*n+1:P*m+(i+1)*n] for i in 0:Q])
end

difference_irf(irs) = cat(irs[:, :, 1:1], diff(irs; dims = 3); dims = 3)
"""
Unit root: some response settles away from zero — at the last horizon it is more than `rtol` of its
peak and flat (it moved by less than `ftol` of its value over the last `window` horizons).  A slowly
decaying response that is only not quite back to zero at T is stationary.
"""
function has_unit_root(irs; rtol = 0.05, ftol = 0.05, window = max(1, size(irs, 3) ÷ 10))
    T = size(irs, 3); T > window || return false; pk = maximum(abs, irs)
    any(abs(irs[v, k, T]) > rtol * pk && abs(irs[v, k, T] - irs[v, k, T-window]) < ftol * abs(irs[v, k, T])
        for v in axes(irs, 1), k in axes(irs, 2))
end
"""
    add_step(ss, s) -> StateSpace

`ss` plus a permanent step per shock: one unit-root state per shock (`ζ_t = ζ_{t−1} + ε_t`), loaded
with `s` (nv × ns, the responses' long-run levels).
"""
function add_step(ss::StateSpace, s::AbstractMatrix)
    ns, nx = size(ss.B, 2), nstates(ss)
    StateSpace([Matrix(1.0I, ns, ns) zeros(ns, nx); zeros(nx, ns) ss.A], [Matrix(1.0I, ns, ns); ss.B], [s ss.H])
end
fit_error(ss, irs) = sum(abs2, irf(ss, size(irs, 3)) - irs)

"""
    fit_irf(irs; method = :varma, kwargs...) -> (ss::StateSpace, err, spec)

Approximate impulse responses `irs` (nv × ns × T, or a vector of nv ns×T matrices) by a finite
state space whose variables `x` are the nv variables.  `err` is the sum of squared errors of the fitted
responses — of the first differences when `difference = true` (what is actually fitted; errors in
levels accumulate the differences' errors); `spec` the retained order.

* `method = :varma`: unrestricted VARMA, time-domain fit (`fit_varma`), over `orders`
  (default (1,0), (2,1), …, (5,4)), keeping the best acceptable fit (stops once err ≤ `tol`).
  A fit is acceptable if finite and stable and if `accept(ss)` holds; complex poles are allowed
  by default (`real_poles = true` rejects them).  `form`: the realization (`:observer`, default, or
  `:innovations`, which carries lagged innovations in the state and handles any (p, q)).
* `method = :freq`: the same selection, but each VARMA is fitted in the frequency domain at
  `nodes` (default `circle_nodes(256)`) with `fit_varma_nodes` (`rtol`, `atol`).
* `difference`: `:auto` (default) treats the responses as having a unit root when they settle away
  from zero (`has_unit_root`), and fits the levels otherwise; `true` / `false` force either.
  `unit_root`: how a unit root is handled — `:difference` (default: fit the first differences,
  integrate back) or `:step` (fit the responses minus their long-run level, in levels, and add one
  step state per shock carrying that level: the long-run level is exact, not a sum of fitted terms).
"""
function fit_irf(irs::AbstractArray{<:Real,3}; method = :varma, difference = :auto,
                 orders = [(p, p - 1) for p in 1:5], real_poles = false, tol = 1e-10, accept = ss -> true,
                 nodes = circle_nodes(256), rtol = 1e-6, atol = 0.0, form = :observer,
                 unit_root = :difference)
    unit_root in (:difference, :step) || throw(ArgumentError("unit_root must be :difference or :step"))
    difference === :auto && (difference = has_unit_root(irs))
    step = difference && unit_root === :step
    s = irs[:, :, end]
    target = !difference ? irs : step ? irs .- s : difference_irf(irs)
    wrap(ss) = !difference ? ss : step ? add_step(ss, s) : integrate(ss)
    method in (:varma, :freq) || throw(ArgumentError("method must be :varma or :freq"))
    fz = method === :freq ? transfer(Varma(Matrix{Float64}[], [target[:, :, t] for t in axes(target, 3)]), nodes) : nothing
    fitone(order) = method === :freq ? fit_varma_nodes(fz, nodes, order...; rtol = rtol, atol = atol) : fit_varma(target, order)
    best = (nothing, Inf, nothing)
    for order in orders
        vfit = try fitone(order) catch; continue end
        ss = realization(vfit; form = form)
        all(isfinite, ss.A) && all(isfinite, ss.B) || continue                       # before any eigenvalue: a NaN fit is skipped, not thrown
        Aar = isempty(vfit.AR) ? nothing : realization(Varma(vfit.AR, [vfit.MA[1]])).A
        Aar === nothing || all(isfinite, Aar) && maximum(abs, eigvals(Aar)) < 1 || continue   # stability: AR roots
        real_poles && Aar !== nothing && has_complex_poles(Aar) && continue
        err = fit_error(ss, target)                       # on what is fitted (the differences, if `difference`)
        ss = wrap(ss)
        accept(ss) || continue
        err < best[2] && (best = (ss, err, order))
        err ≤ tol && break
    end
    best[1] === nothing && error("fit_irf: no acceptable VARMA among orders $orders")
    best
end
fit_irf(irs::AbstractVector{<:AbstractMatrix}; kw...) = fit_irf(permutedims(cat(irs...; dims = 3), (3, 1, 2)); kw...)
