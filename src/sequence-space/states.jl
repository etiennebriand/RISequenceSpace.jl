#==============================================================================
  The inattentive agent's state and the law of motion it is given.

  The state on which an agent's attention problem is solved (the expectation matrix that goes into the DAG is
  built from the solution in the same way for every state, see agents.jl).

  The agent learns about the innovation histories of the aggregate shocks.  A `StateBasis` is a
  fixed (equilibrium-independent) linear state driven by those innovations, one block of nb
  coordinates per shock; any path P loads on it through its impulse response
  (ψ = loading(state, P)), so the agent's perception of *every* path is defined, and the state and
  its transition are the same in every round of the attention fixed point.

    MAWindow(q)        the last q innovations of each shock, plus one accumulator of the innovations that
                       have left the window, loaded by a target with a permanent response (`level = :auto`,
                       default, decided per target; `true` or `false` force it, a tuple sets it by target).  With q equal to the horizon nothing is approximated: the exact state.
                       Nothing is fitted; the window has to cover the horizons that carry variance.
    FittedVARMA(...)   the RI problem is solved on a VARMA fitted to the targets each round (the
                       method of the paper, the default); the agents' response to any path is the
                       fixed-lag smoother on that state (their estimate of every past innovation)
==============================================================================#

abstract type LawOfMotion end
abstract type StateBasis <: LawOfMotion end

"""
    MAWindow(q; level = :auto)

State, per shock: the last q innovations (an MA(q) window) and one more state accumulating every
innovation that has left the window (the Afrouzi–Yang accumulator).  What a target loads on the
accumulator is decided per target and per shock: a target with a permanent response (a price level)
is held beyond the window at its value at quarter q + 1; a target with a stationary response loads
nothing on it — beyond the window it is zero.  `level = :auto` (default) decides from each response
(`has_unit_root`); `true` / `false` force every target; a tuple of Bools, one per target in the
order of the agent's targets, sets each (e.g. `(true, false)`: the first target permanent, the second
stationary).  With `false` the accumulator is not built.

With q = T (the horizon) the state is exact: every innovation of the horizon is its own coordinate.
That is the reference solution, and on the persistent medium-scale model the only construction that
converges to it: every stand-in for the part of the target beyond a shorter window (fitted tails,
fixed decay rates, joins, glued responses) either failed to converge or moved the loop to another
resting point.  A window shorter than the horizon is right only when the
target carries no variance beyond it (Afrouzi–Yang: their responses are over by 40 quarters).

The agent's expectation matrix is its estimate of every past innovation (`smoother_matrix`), so its response to
a target is defined at every horizon of the path, inside and beyond the window.
"""
struct MAWindow <: StateBasis
    q::Int
    level::Union{Bool,Symbol,Tuple{Vararg{Bool}}}
end
function MAWindow(q::Int; level = :auto)
    level isa Bool || level === :auto || (level isa Tuple && all(x -> x isa Bool, level)) || level isa AbstractVector && all(x -> x isa Bool, level) ||
        throw(ArgumentError("level must be :auto, true, false, or one Bool per target, e.g. (true, false)"))
    MAWindow(q, level isa AbstractVector ? Tuple(Bool.(level)) : level)
end
"Whether the basis carries the accumulator state."
has_accumulator(b::MAWindow) = b.level !== false

"""
    FittedVARMA(; orders = [(p, p−1) for p in 2:10], real_poles = false, difference = :auto, tol_fit = 1e-4,
                  switch_gain = 10, fixed = nothing, fit_options...)

Law of motion fitted to the agent's targets each round with `VARMAToolbox.fit_irf` (a time-domain
VARMA over `orders`, the lowest order within tolerance — a high ceiling costs nothing where low orders fit, and
the news-shock case of MW section 6 needs (9, 8)–(10, 9); real poles only if `real_poles`, by default a fit with complex poles is
accepted when it is the lowest order within tolerance; `fit_options` go to `fit_irf`, e.g. `form`
(`:observer`, default, or `:innovations`, which carries lagged innovations and handles any (p, q),
e.g. news shocks) and `unit_root` (`:difference`, default, or `:step`)).  In the observer form the
orders must satisfy q < p (the attention solver needs the prior AΣA′ + BB′ invertible).  The lowest order in
`orders` whose fit error is below `tol_fit` is taken (the best one if none is; the default search
starts at (2, 1)), in first differences integrated back when the target has a unit root, in levels
otherwise (`difference = :auto`; `true`/`false` force either).  The order chosen in a round is kept
in the following rounds — the state's coordinates stay the same and the warm start applies — as long
as its fit error stays within `tol_fit` (or within `switch_gain` times the error it had when chosen,
if that is larger); only then are the orders searched again, and the order switches only if another
fits `switch_gain` times better.  The attention problem is solved on the stacked fitted states.

`fixed = [(p₁, q₁), (p₂, q₂), …]`, one order per target in the order of the agent's targets, fits each
target at exactly that order every round — no search, no tolerance (the fit error is only recorded in
`sol.fiterr`), the innovations form where q ≥ p — for replicating a published ARMA parameterisation
(e.g. Maćkowiak–Wiederholt 2025, section 6: firms `fixed = [(2, 4), (2, 5)]`, households `[(2, 10)]`).

A low-order fit can imply a little attention just above the cost at which an agent truly stops
attending: check a solution near such a threshold with `MAWindow` (the exact state) or a tighter `tol_fit`.
"""
struct FittedVARMA <: LawOfMotion
    orders::Vector{Tuple{Int,Int}}
    real_poles::Bool
    difference::Union{Bool,Symbol}
    tol_fit::Float64
    switch_gain::Float64
    fit_options::NamedTuple
    fixed::Union{Nothing,Vector{Tuple{Int,Int}}}
end
function FittedVARMA(; orders = [(p, p - 1) for p in 2:10], real_poles = false, difference = :auto, tol_fit = 1e-4,
                     switch_gain = 10.0, fixed = nothing, fit_options...)
    form = get(fit_options, :form, :observer)
    bad = filter(o -> o[2] ≥ o[1], orders)
    fixed === nothing && form === :observer && !isempty(bad) &&
        throw(ArgumentError("VARMA orders $bad have q ≥ p: in the observer form the RI prior needs q < p (use form = :innovations for any (p, q))"))
    FittedVARMA(orders, real_poles, difference, tol_fit, switch_gain, NamedTuple(fit_options), fixed === nothing ? nothing : Tuple{Int,Int}[Tuple(o) for o in fixed])
end


"""
    Idiosyncratic(A, B, g)
    Idiosyncratic(ρ, σ, g)                      # an AR(1)
    Idiosyncratic([id1, id2, …])                # several processes, stacked

Idiosyncratic processes of an agent (any agent): a linear state `z_t = A z_{t−1} + B η_t` with
its own shocks η, entering the agent's targets with loadings g (ni × number of actions; a vector for
a single action).  They are part of the agent's RI
problem (they compete for attention and so shape its signal and its expectations of the aggregate
innovations) but wash out of aggregates: they never enter the DAG.
"""
struct Idiosyncratic
    A::Matrix{Float64}
    B::Matrix{Float64}
    g::Matrix{Float64}
end
Idiosyncratic(A::AbstractMatrix, B::AbstractMatrix, g::AbstractVector) = Idiosyncratic(A, B, reshape(Float64.(g), :, 1))
Idiosyncratic(ρ::Real, σ::Real, g) = Idiosyncratic(fill(Float64(ρ), 1, 1), fill(Float64(σ), 1, 1), g isa Real ? [Float64(g)] : reshape(Float64.(g), 1, :))
function Idiosyncratic(list::AbstractVector{Idiosyncratic})
    n = [size(i.A, 1) for i in list]; e = [size(i.B, 2) for i in list]
    A = zeros(sum(n), sum(n)); B = zeros(sum(n), sum(e))
    for (j, i) in enumerate(list)
        r = sum(n[1:j-1]) .+ (1:n[j]); c = sum(e[1:j-1]) .+ (1:e[j])
        A[r, r] = i.A; B[r, c] = i.B
    end
    Idiosyncratic(A, B, vcat((i.g for i in list)...))
end
nidio(::Nothing) = (0, 0)
nidio(i::Idiosyncratic) = size(i.B)

"Loadings of the idiosyncratic processes on the targets of an agent with `nact` actions (ni × nact)."
function idio_loadings(id::Idiosyncratic, nact::Int)
    size(id.g, 2) == nact && return id.g
    throw(ArgumentError("give the idiosyncratic loadings g as an ni × $nact matrix, one column per action"))
end

"Append idiosyncratic processes to a state (A, B, with the aggregate innovations) and their loadings to Ψ (one row per action)."
function append_idio(A, B, Ψ, id)
    id === nothing && return A, B, Ψ
    Ψ = Ψ isa AbstractVector ? reshape(Ψ, 1, :) : Ψ
    n, nε = size(A, 1), size(B, 2); ni, ne = nidio(id)
    [A zeros(n, ni); zeros(ni, n) id.A], [B zeros(n, ne); zeros(ni, nε) id.B], [Ψ permutedims(idio_loadings(id, size(Ψ, 1)))]
end

"Per-shock block of a basis: transition A (nb × nb) and innovation loading b."
function shock_block(b::MAWindow, k)
    q = b.q; acc = has_accumulator(b); n = q + acc
    A = zeros(n, n)
    for h in 1:q-1; A[h+1, h] = 1.0; end
    acc && (A[n, n] = 1.0; A[n, q] = 1.0)                                # the accumulator: fed by the innovation leaving the window
    A, [1.0; zeros(n - 1)]
end
"Loading operator (nb × T): maps a row of a path (length T) to its loading on the block."
function loading_operator(b::MAWindow, Φ)
    T = size(Φ, 1); q = b.q
    q ≤ T || throw(ArgumentError("the window q = $q is longer than the horizon T = $T"))
    acc = has_accumulator(b); L = zeros(q + acc, T)
    for h in 1:q; L[h, h] = 1.0; end
    acc && (L[q+1, min(q + 1, T)] = 1.0)                                 # held at the value just past the window (at T for the full window)
    L
end
"Impulse responses Φ (T × nb) and loading operator L (nb × T) of one shock's block."
function block_operators(b::StateBasis, k, T)
    Ab, bb = shock_block(b, k); Φ = zeros(T, length(bb)); s = bb
    for t in 1:T; Φ[t, :] = s; s = Ab * s; end
    Φ, loading_operator(b, Φ)
end

"""
    AgentState(basis, ns, T; idio = nothing)

The agent's state: ns blocks of the basis (one per aggregate shock, the same basis) and, if `idio` is given, its
idiosyncratic processes as the last coordinates.  Fields: transition `A`, innovation loading
`B` (aggregate innovations first, then the idiosyncratic ones), and for each shock k the basis
impulse responses `Φ[k]` (T × nb) and the loading operator `L[k]` (nb × T).
"""
struct AgentState
    basis::StateBasis
    ns::Int
    T::Int
    nb::Int
    nx::Int
    idio::Union{Nothing,Idiosyncratic}
    A::Matrix{Float64}
    B::Matrix{Float64}
    Φ::Vector{Matrix{Float64}}
    L::Vector{Matrix{Float64}}
end
function AgentState(basis::StateBasis, ns::Int, T::Int; idio = nothing)
    blocks = [shock_block(basis, k) for k in 1:ns]; nb = length(blocks[1][2])
    A = zeros(ns * nb, ns * nb); B = zeros(ns * nb, ns)
    for k in 1:ns
        r = (k - 1) * nb .+ (1:nb)
        A[r, r] = blocks[k][1]; B[r, k] = blocks[k][2]
    end
    if idio !== nothing
        ni, ne = nidio(idio); n = ns * nb
        A = [A zeros(n, ni); zeros(ni, n) idio.A]; B = [B zeros(n, ne); zeros(ni, ns) idio.B]
    end
    ops = [block_operators(basis, k, T) for k in 1:ns]
    AgentState(basis, ns, T, nb, size(A, 1), idio, A, B, first.(ops), last.(ops))
end
shock_rows(st::AgentState, k) = (k - 1) * st.nb .+ (1:st.nb)

"""
    loading(st, P; j = 1) -> ψ (length nx)

Loading of an aggregate path P (ns × T) on the state: `P_t ≈ Σ_k ψ[block k]′ (response of the state to innovation k at t)`.  Zero on the idiosyncratic coordinates.  On an `MAWindow` with the accumulator, the target
loads it only where its response is permanent (`level`: per target j, or per shock from the response
itself with `:auto`); a stationary response is zero beyond the window.
"""
function loading(st::AgentState, P::AbstractMatrix; j::Int = 1)
    ψ = zeros(st.nx)
    for k in 1:st.ns; ψ[shock_rows(st, k)] = st.L[k] * P[k, :]; end
    b = st.basis
    if b isa MAWindow && has_accumulator(b) && b.level !== true
        for k in 1:st.ns
            permanent = b.level === :auto ? VARMAToolbox.has_unit_root(reshape(P[k:k, :], 1, 1, st.T)) : b.level[j]
            permanent || (ψ[shock_rows(st, k)[end]] = 0.0)
        end
    end
    ψ
end
"""
    target_loading(st, targets) -> Ψ (number of actions × nx)

The mapping from the state to the agent's targets, `x*_t = Ψ ζ_t` (the targets: one ns × T path, or a
NamedTuple of them, one per action): one row per target, with its loading on the aggregate state and
the loadings of the idiosyncratic processes on it.
"""
target_loading(st::AgentState, P::AbstractMatrix) = target_loading(st, (action = P,))
function target_loading(st::AgentState, targets::NamedTuple)
    b = st.basis
    b isa MAWindow && b.level isa Tuple && length(b.level) != length(targets) &&
        throw(ArgumentError("MAWindow: `level` has $(length(b.level)) entries for $(length(targets)) targets $(keys(targets))"))
    Ψ = permutedims(hcat((loading(st, P; j = j) for (j, P) in enumerate(targets))...))
    if st.idio !== nothing
        ni = nidio(st.idio)[1]
        Ψ[:, end-ni+1:end] = permutedims(idio_loadings(st.idio, length(targets)))
    end
    Ψ
end
"The path implied by the loading of P (to check the basis): Φ applied to its loading on each shock's block, as the attention problem sees it."
function represented(st::AgentState, P::AbstractMatrix; j::Int = 1)
    ψ = loading(st, P; j = j)
    vcat(((st.Φ[k] * ψ[shock_rows(st, k)])' for k in 1:st.ns)...)
end
