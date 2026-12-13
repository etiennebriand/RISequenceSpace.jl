#==============================================================================
  Agents with information frictions, and the block they contribute to the DAG.

  One construction for every representation.  The law of motion (a fitted VARMA, an MA truncation)
  only defines the state on which the agent's attention problem is solved — it has to be good enough
  to get the signal right.  Given the signal, the agent's block in the DAG is always the same object,
  built the same way: the agents' estimate, at each date, of every past aggregate innovation
  (`smoother_matrix`, the expectations matrix).  Applied to a target path it gives the action path:
  the target's response to each past innovation, weighted by the estimate of that innovation.  It
  responds to a target at every horizon, so it is the agent's behaviour for whatever path the
  equilibrium solve tries.  The agent's idiosyncratic processes (if any) are part of its attention
  problem — they compete for attention and so shape the signal — but they do not enter the DAG.
==============================================================================#

# ── the agent's expectations ──────────────────────────────────────────────────────

abstract type Expectations end

"Perfect information: the action is the target."
struct PerfectExpectations <: Expectations end

"Sticky information: the informed share 1 − (1−θ)^t times the target."
struct StickyExpectations <: Expectations
    θ::Float64
end

"The agent enters as an exogenous input: its actions are these given paths (one per action, by name), whatever the prices."
struct GivenPath <: Expectations
    paths::NamedTuple
end
GivenPath(P::AbstractMatrix) = GivenPath((action = Matrix{Float64}(P),))

"""
    ExpectationsByShock(expectations)

One expectation matrix per aggregate shock (the agent solved one RI problem per shock): shock k's row of a
target path goes through `expectations[k]` (one-shock expectations); no cross-shock terms.
"""
struct ExpectationsByShock <: Expectations
    expectations::Vector{Expectations}
end

"""
    ExpectationsByAction(expectations)

One expectation matrix per action (the agent solved one RI problem per action): `expectations` is a NamedTuple of
expectations keyed by action name.
"""
struct ExpectationsByAction <: Expectations
    expectations::NamedTuple
end

"The expectation matrix `ℰ` of a group (ns·T × ns·T, on vec(P)): the average action is ℰ·vec(target)."
struct ExpectationMatrix <: Expectations
    ℰ::Matrix{Float64}
    ns::Int
end

"""
    apply(f, P) -> ns × T
    apply(f, action, P)

The agents' (average) action when their target is the path P.  For an agent with several actions,
name the action (`apply(expectations[:households], :w, v.wstar)`): the same expectations apply to every
target; only a given path (`GivenPath`) needs the name.
"""
apply(::PerfectExpectations, P::AbstractMatrix) = Matrix{Float64}(P)
apply(f::StickyExpectations, P::AbstractMatrix) = P .* (1 .- (1 - f.θ) .^ (1:size(P, 2)))'
apply(f::GivenPath, P::AbstractMatrix) = length(f.paths) == 1 ? only(f.paths) :
    throw(ArgumentError("this agent has several actions: use apply(expectations, action, target)"))
apply(f::GivenPath, action::Symbol, P::AbstractMatrix) = length(f.paths) == 1 ? only(f.paths) : f.paths[action]
apply(f::Expectations, action::Symbol, P::AbstractMatrix) = apply(f, P)
apply(f::ExpectationsByShock, P::AbstractMatrix) = vcat((apply(g, P[k:k, :]) for (k, g) in enumerate(f.expectations))...)
apply(f::ExpectationsByAction, P::AbstractMatrix) = length(f.expectations) == 1 ? apply(only(f.expectations), P) :
    throw(ArgumentError("this agent has one expectation matrix per action: use apply(expectations, action, target)"))
apply(f::ExpectationsByAction, action::Symbol, P::AbstractMatrix) = apply(f.expectations[action], P)
apply(f::ExpectationMatrix, P::AbstractMatrix) = reshape(f.ℰ * vec(P), size(P))

"The expectations as a matrix on vec(P) (P is ns × T, column-major): vec(apply(f, P)) = ℰ·vec(P)."
expectation_matrix(f::ExpectationMatrix) = f.ℰ
expectation_matrix(f::Expectations, action::Symbol) = expectation_matrix(f)
expectation_matrix(f::ExpectationsByAction, action::Symbol) = expectation_matrix(f.expectations[action])
"Expectations of the whole path: the one-shock expectations placed on the diagonal (no cross-shock terms)."
function expectation_matrix(f::ExpectationsByShock)
    ns = length(f.expectations); ℰs = [expectation_matrix(g) for g in f.expectations]; T = size(ℰs[1], 1)
    ℰ = zeros(ns * T, ns * T)
    for k in 1:ns, t in 1:T, s in 1:T; ℰ[k+(t-1)*ns, k+(s-1)*ns] = ℰs[k][t, s]; end
    ℰ
end

# ── expectations as vectors (the attention fixed point iterates on them) ───────────

"""
    expectation_vector(f) -> Vector

The free coefficients of the expectations as one vector (the matrix of a `ExpectationMatrix`, the paths of a `GivenPath`, the pieces of `ExpectationsByShock` / `ExpectationsByAction`
concatenated).  `with_vector(f, v)` is the inverse: the same kind of expectations with coefficients `v`.
"""
expectation_vector(f::ExpectationMatrix) = vec(f.ℰ)
expectation_vector(f::GivenPath) = vcat((vec(P) for P in f.paths)...)
expectation_vector(f::ExpectationsByShock) = vcat((expectation_vector(g) for g in f.expectations)...)
expectation_vector(f::ExpectationsByAction) = vcat((expectation_vector(g) for g in f.expectations)...)
with_vector(f::ExpectationMatrix, v) = ExpectationMatrix(reshape(collect(v), size(f.ℰ)), f.ns)
function with_vector(f::GivenPath, v)
    i = 0
    GivenPath(map(P -> (Q = reshape(collect(v[i+1:i+length(P)]), size(P)); i += length(P); Q), f.paths))
end
function split_vector(fs, v)
    i = 0
    [(n = length(expectation_vector(g)); w = v[i+1:i+n]; i += n; with_vector(g, w)) for g in fs]
end
with_vector(f::ExpectationsByShock, v) = ExpectationsByShock(split_vector(f.expectations, v))
with_vector(f::ExpectationsByAction, v) = ExpectationsByAction(NamedTuple{keys(f.expectations)}(Tuple(split_vector(collect(f.expectations), v))))

"Damped update of the expectations (the attention fixed point is damped on the expectation matrices themselves)."
damp(old::Expectations, new::Expectations, step) = with_vector(new, (1 - step) .* expectation_vector(old) .+ step .* expectation_vector(new))

"""
    perfect_like(f) -> expectations

Perfect-information expectations written in the same form as `f` (identity matrices), so that the very
first step of the attention loop, from perfect information to the first expectations under attention, can be
damped like every other step.
"""
perfect_like(f::ExpectationMatrix) = ExpectationMatrix(Matrix{Float64}(I, size(f.ℰ)...), f.ns)
perfect_like(f::ExpectationsByShock) = ExpectationsByShock(Expectations[perfect_like(g) for g in f.expectations])
perfect_like(f::ExpectationsByAction) = ExpectationsByAction(map(perfect_like, f.expectations))
perfect_like(f::Expectations) = f

"""
    signal_expectations(st, Γ, Σν; Σ₋init = nothing) -> (f, Σ₋)

Expectations given the signals `S_t = Γ ζ_t + ν_t` (Γ: r × nx on the agent's state, ν ~ N(0, Σν)): the
agents' estimate of every past aggregate innovation under the steady-state Kalman filter
(`smoother_matrix`).  `Σ₋` is the steady-state prior covariance, to start the Riccati iteration of
nearby signals (`Σ₋init`).
"""
function signal_expectations(st::AgentState, Γ::AbstractMatrix, Σν::AbstractMatrix; Σ₋init = nothing)
    Σ₋init = Σ₋init isa AbstractMatrix && size(Σ₋init, 1) == st.nx ? Σ₋init : nothing
    K, Σ₋, _, _ = kalman_riccati(st.A, st.B, Γ, Σν; Σ₋init = Σ₋init)
    ExpectationMatrix(smoother_matrix(st.A, st.B[:, 1:st.ns], Γ, K, Σ₋, Σν, st.T), st.ns), Σ₋
end

"""
    ri_expectations(st, targets, Θ, λ, β; warm, kwargs...) -> (f, bits, sol)

Solve the attention problem of an agent with the given `targets` (one path, or a NamedTuple of paths,
one per action; loss `½ (x − x*)′ Θ (x − x*)`, see `Agent`; marginal cost of attention λ, discount
factor β) on its state, including its idiosyncratic processes, if any, and return the expectation
matrix that its optimal signals imply (the agents' estimate of every past aggregate innovation,
`smoother_matrix`), the information flow (bits per period) and the solution of the attention problem
(to start the next one from).  `kwargs` go to `solve_ri`.
"""
function ri_expectations(st::AgentState, targets, Θ, λ, β; warm = nothing, kwargs...)
    Ψ = target_loading(st, targets)
    ri_expectations_loading(st, Ψ, loss_matrix(Θ, size(Ψ, 1)), λ, β; warm = warm, kwargs...)
end
"""
    solve_ri_floor(prob; floor = 0.0, kwargs...) -> RISolution

`solve_ri`, with a floor on attention: if the solution at the agent's marginal cost of attention
processes fewer than `floor` bits per period, the problem is solved again with a fixed information
flow of `floor` bits (the fixed-capacity problem; the solution then carries the implied, lower,
marginal cost).  `floor = 0` (default): no floor.
"""
function solve_ri_floor(prob; floor = 0.0, kwargs...)
    sol = solve_ri(prob; kwargs...)
    (floor > 0 && sol.bits < floor) || return sol
    solve_ri(prob; kwargs..., method = :afrouzi_yang, capacity = floor, w = nothing)                 # its own step (1.0), not the damped one
end

"The same from the mapping Ψ from the state to the targets (actions × nx, idiosyncratic columns included) and the matrix Θ."
function ri_expectations_loading(st::AgentState, Ψ::AbstractMatrix, Θ::AbstractMatrix, λ, β; warm = nothing, kwargs...)
    sol = solve_ri_floor(RIProblem(λ = λ, β = β, A = st.A, B = st.B, Ψ = Ψ, Θ = Θ, warm = warm); kwargs...)
    (f = ExpectationMatrix(smoother_matrix(sol, st.ns, st.T), st.ns), bits = sol.bits, sol = sol)
end

# ── information specifications and agents ─────────────────────────────────────

abstract type Information end

"Perfect information."
struct PerfectInfo <: Information end

"""
    RationalInattention(λ; separate = (), method = :damped, tol = 1e-7, w = nothing, maxit = 200_000, gain = :direct, floor = 0.0, grid = 4096)

Optimal signals at the marginal cost of attention λ (per nat, in the units of the loss).
`separate` makes the agent's RI problems independent:
* `:shocks` — one RI problem per aggregate shock, on that shock's history (plus the agent's
  idiosyncratic processes, unless `:idio`); the expectation matrix has no cross-shock terms (with every RI agent
  separated by shock, the model splits into one DAG per shock);
* `:idio` — the agent's idiosyncratic processes in an RI problem of their own (Maćkowiak–Wiederholt's
  separate attention to aggregate and idiosyncratic conditions): the aggregate problems are solved
  without them, and this problem only adds its bits (it does not move the aggregates);
* `:actions` — one RI problem per action, with that action's target and diagonal entry of Θ
  (the off-diagonal entries of Θ are then ignored), each over all aggregate shocks;
* any combination, e.g. `(:shocks, :actions)`, `(:shocks, :idio)`.
`method, tol, w, maxit` control the attention solver (the fixed-point map on the first-order conditions):
`:damped` (default), `:fast` (the same map with the Cholesky factor and the attended eigenpairs only; fastest on large
states), `:afrouzi_yang` (the DRIPs.jl iteration) or `:mwy` (the Miao–Wu–Young iteration, as in their code), warm-started from the previous round's solution.  `w = nothing`:
step 0.5, the same for every method (tolerance 1e-7, cap 100 000 likewise).  `gain`: the Kalman gain of the optimal signal, `:direct` (default,
K = Σ₋Γ′(ΓΣ₋Γ′ + Σν)⁻¹ at the solution's prior) or `:riccati` (iterated to the Riccati steady state).
`floor` (bits per period, default 0 = none): a floor on attention.  Whenever the solution at cost λ
processes fewer bits than the floor, the agent's problem is solved with a fixed information flow
equal to the floor instead (e.g. `floor = 0.1`), so the agent never ignores its environment.

`method = :frequency` solves the attention problem in the frequency domain instead (`Attention.solve_frequency`),
from the impulse responses of the targets: the agent's `law` is not used and no state is built.  It
solves one shock at a time (`separate = :shocks` in a model with several shocks), for agents with
β = 1 and no idiosyncratic processes, without a floor; `tol` and `maxit` apply to its iteration,
and `grid` is its number of frequencies (a power of two, at least twice the horizon).
"""
struct RationalInattention <: Information
    λ::Float64
    separate::Tuple
    options::NamedTuple
    grid::Int
end
RationalInattention(λ, separate::Tuple, options::NamedTuple) = RationalInattention(λ, separate, options, 4096)
function RationalInattention(λ::Real; separate = (), tol = 1e-7, w = nothing, maxit = 200_000, method = :damped, floor = 0.0, gain = :direct, grid = 4096)
    sep = separate isa Symbol ? (separate,) : Tuple(separate)
    all(in((:shocks, :actions, :idio)), sep) || throw(ArgumentError("separate: any of :shocks, :actions, :idio"))
    method in (:afrouzi_yang, :damped, :fast, :mwy, :frequency) || throw(ArgumentError("method must be :damped, :fast, :afrouzi_yang, :mwy or :frequency"))
    method === :frequency && floor > 0 && throw(ArgumentError("method = :frequency has no floor on attention"))
    floor ≥ 0 || throw(ArgumentError("floor (bits) must be non-negative"))
    gain in (:riccati, :direct) || throw(ArgumentError("gain must be :riccati (the Riccati steady state of the signals) or :direct (K = Σ₋Γ′(ΓΣ₋Γ′ + Σν)⁻¹ at the solution's prior)"))
    RationalInattention(λ, sep, (tol = tol, w = w, maxit = maxit, method = method, floor = Float64(floor), gain = gain), grid)
end

"""
    NoisySignal(:name => about, …; sd)        NoisySignal(:name => about, …; Σν)
    NoisySignal(about, noise)

Given signals `S_t = Γ ξ_t + ν_t`, `ν_t ~ N(0, Σν)`: each agent observes, every period, each listed variable plus its own noise
(Gaussian white noise, independent across agents and over time — it averages out of the aggregates).

* `about`: what the signal loads on — a function `v -> path` of the solved paths (ns × T; e.g.
  `v -> v.p`, `v -> lag(v.y)`, `v -> v.w .+ v.n`: a signal on an endogenous variable, iterated like
  attention) or a given path.
* `sd`: the noise standard deviations, one per signal, in the units of the signal's variable (the
  units of the paths, e.g. percent); `Σν`: the covariance matrix of the noise instead (correlated noise).
  A public signal — noise common to all agents — is an aggregate shock of the model on which the
  signal loads, with sd 0.

Example (Maćkowiak–Wiederholt 2011, eq. 98):
    NoisySignal(:p => v -> v.p, :a => v -> v.a, :sales₋₁ => v -> lag(v.y), :wagebill₋₁ => v -> lag(v.w .+ v.n);
                sd = [2.0, 1.5, 70.0, 100.0])

The positional form takes `about` as one path (ns × T), several (r × ns × T) or a function of the
paths returning either, and `noise` as one sd or the covariance matrix.
"""
struct NoisySignal <: Information
    about::Any
    Σν::Matrix{Float64}
    names::Vector{Symbol}
end
NoisySignal(about, Σν::AbstractMatrix) = NoisySignal(about, Matrix{Float64}(Σν), Symbol[])
NoisySignal(about, sd::Real) = NoisySignal(about, fill(Float64(sd)^2, 1, 1))
function NoisySignal(signals::Pair{Symbol}...; sd = nothing, Σν = nothing)
    (sd === nothing) == (Σν === nothing) && throw(ArgumentError("give either sd (one per signal) or Σν"))
    r = length(signals)
    Σνm = sd === nothing ? Matrix{Float64}(Σν) : Matrix(Diagonal(Float64.(sd) .^ 2))
    size(Σνm) == (r, r) || throw(DimensionMismatch("$r signals but a $(size(Σνm)) noise covariance"))
    srcs = last.(signals)
    stackr(ps) = permutedims(cat(ps...; dims = 3), (3, 1, 2))                  # r × ns × T
    about = any(x -> x isa Function, srcs) ? (v -> stackr([x isa Function ? x(v) : x for x in srcs])) : stackr(collect(srcs))
    NoisySignal(about, Σνm, collect(first.(signals)))
end

"Sticky information with updating probability θ."
struct StickyInfo <: Information
    θ::Float64
end

"Do the agent's expectations depend on the equilibrium paths (and so need the fixed-point loop)?"
endogenous(::Information) = false
endogenous(::RationalInattention) = true
endogenous(s::NoisySignal) = s.about isa Function

"""
    Agent(name, info; target, Θ = -2.0, β = 0.99, law = FittedVARMA(), idio = nothing)

A group of agents.  `target(v)` picks from the solved paths `v` the group's target `x*` (the action
under perfect information): one ns × T path, or a NamedTuple of paths, one per action
(`v -> (c = v.cstar, w = v.wstar)`).  `Θ` is the matrix of the loss, `½ (x − x*)′ Θ (x − x*)` per
period, negative definite: a number (one action), a vector (a diagonal Θ, no interactions between
the actions) or a full matrix (e.g. a microfounded Hessian); the default, `Θ = -2`, is the loss
`(x − x*)²`.  `β` is the discount factor;
`law` the state on which its attention problem is solved: `FittedVARMA()` (default), a VARMA
fitted to the targets each round (small: the method of the paper), or `MAWindow(q)`, the last q
innovations of each shock plus, for a target with a permanent response, one accumulator (ns·(q+1) states).  Either
way the agent's expectations are built the same way from the solution: its estimate of every past
aggregate innovation.  `idio`: optional `Idiosyncratic` processes in its target
(part of its RI problem, not of the DAG).  The model's blocks apply the agent's expectations
`expectations[name]` to its target (e.g. `apply(expectations[:firms], v.pstar)`).
"""
struct Agent
    name::Symbol
    info::Information
    target::Function
    Θ::Union{Float64,Vector{Float64},Matrix{Float64}}
    β::Float64
    law::LawOfMotion
    idio::Union{Nothing,Idiosyncratic}
end
Agent(name::Symbol, info::Information; target, Θ = -2.0, β = 0.99, law = FittedVARMA(), idio = nothing) =
    Agent(name, info, target, Θ isa Real ? Float64(Θ) : Θ isa AbstractVector ? Float64.(Θ) : Matrix{Float64}(Θ), β, law, idio)

AgentState(a::Agent, ns, T) = a.law isa StateBasis ? AgentState(a.law, ns, T; idio = state_idio(a)) : nothing
"The idiosyncratic processes in the agent's aggregate state: none when they have a problem of their own (`:idio`)."
state_idio(a) = a.info isa RationalInattention && :idio in a.info.separate ? nothing : a.idio

"The agent's targets at the solved paths `v`, as a NamedTuple (one entry per action)."
function targets(a::Agent, v)
    t = a.target(v)
    t isa NamedTuple ? t : (action = t,)
end

signal_paths(P::AbstractMatrix) = reshape(P, 1, size(P)...)
signal_paths(P::AbstractArray{<:Real,3}) = P
signal_loading(st::AgentState, about) = (S = signal_paths(about); vcat((loading(st, S[j, :, :])' for j in axes(S, 1))...))

"""
    agent_expectations(agent, st, v; warm) -> (f, bits, sol)

The agent's expectations given the current solved paths `v` (`sol`: warm start for the next round).
"""
agent_expectations(a::Agent, st, v; warm = nothing) = agent_expectations(a.info, a, st, v; warm = warm)
agent_expectations(::PerfectInfo, a, st, v; warm) = (f = PerfectExpectations(), bits = NaN, sol = nothing)
agent_expectations(i::StickyInfo, a, st, v; warm) = (f = StickyExpectations(i.θ), bits = NaN, sol = nothing)
function agent_expectations(i::NoisySignal, a, st, v; warm)
    about = i.about isa Function ? i.about(v) : i.about
    a.law isa FittedVARMA && return fitted_signal_expectations(a.law, signal_paths(about), i.Σν; warm = warm)
    f, Σ₋ = signal_expectations(st, signal_loading(st, about), i.Σν; Σ₋init = warm)
    (f = f, bits = NaN, sol = Σ₋)
end

"""
Given signals on a fitted state (`FittedVARMA`): fit a small state to each signal's impulse
responses (S: r × ns × T; one fit per signal, stacked — a joint fit of more signals than shocks is
not identified), Kalman-filter the stacked state with the noise covariance Σν, and return the agents'
estimate of every past aggregate shock (the fixed-lag smoother, `smoother_matrix`) as its expectations —
it applies to any target path, so only the signals are fitted.  Each signal's order is kept from
one round to the next while its fit is within `tol_fit`.
"""
function fitted_signal_expectations(law::FittedVARMA, S, Σν; warm)
    r, ns, T = size(S)
    fitspec(P, spec) = fit_irf(P; real_poles = law.real_poles, difference = law.difference, tol = law.tol_fit, law.fit_options...,
                               orders = spec === nothing ? law.orders : [spec])
    fits = map(1:r) do j
        P = S[j:j, :, :]
        prev = warm === nothing ? nothing : warm.spec[j]
        e0 = warm === nothing ? law.tol_fit : max(law.switch_gain * warm.err[j], law.tol_fit)
        kept = prev === nothing ? nothing : (try fitspec(P, prev) catch; nothing end)
        kept !== nothing && kept[2] ≤ e0 ? (kept[1], warm.err[j], kept[3]) : fitspec(P, nothing)
    end
    ss = foldl(stack, first.(fits)); spec = Tuple(f[3] for f in fits); err = [f[2] for f in fits]
    Σ₋init = warm !== nothing && size(warm.Σ₋, 1) == nstates(ss) ? warm.Σ₋ : nothing
    K, Σ₋, _, _ = kalman_riccati(ss.A, ss.B, ss.H, Σν; Σ₋init = Σ₋init)
    (f = ExpectationMatrix(smoother_matrix(ss.A, ss.B, ss.H, K, Σ₋, Σν, T), ns), bits = NaN, sol = (Σ₋ = Σ₋, spec = spec, err = err))
end
function agent_expectations(i::RationalInattention, a, st, v; warm)
    tgts = targets(a, v); Θ = loss_matrix(a.Θ, length(tgts))
    if i.options.method === :frequency
        a.β == 1 || throw(ArgumentError("method = :frequency: agents with β = 1 only (agent $(a.name) has β = $(a.β))"))
        a.idio === nothing || throw(ArgumentError("method = :frequency: agents without idiosyncratic processes only (agent $(a.name))"))
    end
    (:idio in i.separate && a.idio !== nothing) || return aggregate_expectations(i, a, st, tgts, Θ, a.idio; warm = warm)
    o = aggregate_expectations(i, a, st, tgts, Θ, nothing; warm = warm === nothing ? nothing : warm.agg)
    Ψ = permutedims(idio_loadings(a.idio, length(tgts)))
    si = solve_ri_floor(RIProblem(λ = i.λ, β = a.β, A = a.idio.A, B = a.idio.B, Ψ = Ψ, Θ = Θ,
                                  warm = warm === nothing ? nothing : warm.idio); i.options...)
    (f = o.f, bits = o.bits + si.bits, sol = (agg = o.sol, idio = si))
end
"The agent's expectations of the aggregates: one problem, or one per action (`:actions`), each one per shock or not (`:shocks`)."
function aggregate_expectations(i, a, st, tgts, Θ, idio; warm)
    :actions in i.separate || return ri_shocks_expectations(i, a, st, tgts, Θ, idio; warm = warm)
    names = keys(tgts)
    os = [ri_shocks_expectations(i, a, nothing, NamedTuple{(k,)}((tgts[k],)), Θ[j:j, j:j], idio_for_action(idio, j, length(tgts));
                           warm = warm === nothing ? nothing : warm[k]) for (j, k) in enumerate(names)]
    (f = ExpectationsByAction(NamedTuple{names}(Tuple(o.f for o in os))), bits = sum(o.bits for o in os),
     sol = NamedTuple{names}(Tuple(o.sol for o in os)))
end

"The idiosyncratic processes of an agent as they enter the RI problem of its action j alone."
idio_for_action(::Nothing, j, nact) = nothing
idio_for_action(id::Idiosyncratic, j, nact) = Idiosyncratic(id.A, id.B, idio_loadings(id, nact)[:, j])

"Expectations under rational inattention for the targets `tgts` and the loss matrix Θ: one problem, or one per shock if `:shocks in i.separate`."
function ri_shocks_expectations(i, a, st, tgts, Θ, idio; warm)
    ns, T = size(first(tgts))
    stfor(nshock) = st !== nothing && st.ns == nshock && st.idio === idio ? st :
                    a.law isa StateBasis ? AgentState(a.law, nshock, T; idio = idio) : nothing
    problem(nshock, tg, wm) = i.options.method === :frequency ? frequency_expectations(i, tg, Θ; warm = wm) :
                              ri_law_expectations(a.law, i, a, stfor(nshock), tg, Θ, idio; warm = wm)
    :shocks in i.separate || return problem(ns, tgts, warm)
    os = [problem(1, map(P -> P[k:k, :], tgts), warm === nothing ? nothing : warm[k]) for k in 1:ns]
    (f = ExpectationsByShock([o.f for o in os]), bits = sum(o.bits for o in os), sol = [o.sol for o in os])
end

"RI in the frequency domain, for the targets `tgts` of one shock: the expectation matrix is the one of `Attention.solve_frequency`."
function frequency_expectations(i, tgts, Θ; warm)
    ns, T = size(first(tgts))
    ns == 1 || throw(ArgumentError("method = :frequency solves one shock at a time: use separate = :shocks in a model with several shocks"))
    sol = solve_frequency(reduce(vcat, (tgts[k] for k in keys(tgts))), Θ, i.λ; grid = i.grid, tol = i.options.tol, maxit = i.options.maxit, warm = warm)
    (f = ExpectationMatrix(sol.ℰ, 1), bits = sol.bits, sol = sol)
end

"RI on the MA window: the state is fixed, nothing is fitted; the expectations are the smoother on it."
function ri_law_expectations(b::MAWindow, i, a, st, tgts, Θ, idio; warm)
    if st === nothing || st.basis != b                                        # a state built for another basis, or none
        ns, T = size(first(tgts)); st = AgentState(b, ns, T; idio = idio)
    end
    o = ri_expectations(st, tgts, Θ, i.λ, a.β; warm = warm, i.options...)
    (f = o.f, bits = o.bits, sol = o.sol)
end

"""
RI on a state fitted to the targets (`FittedVARMA`): fit each target's impulse responses separately
(keeping each target's order while its fit is good enough) and stack the fitted states; solve the RI
problem on [stacked state; idiosyncratic processes] with Ψ picking each target out of the state;
return the expectation matrix: the agents' estimate of every past aggregate innovation given their
signal (`smoother_matrix`), which applies to any target path.
"""
function ri_law_expectations(law::FittedVARMA, i, a, st, tgts::NamedTuple, Θ, idio; warm)
    ns, T = size(first(tgts))
    invertible(ss) = minimum(eigvals(Symmetric(ss.A * ss.A' + ss.B * ss.B'))) > 1e-8
    # search: the lowest order within tol_fit; refit: the same order as last round, coefficients re-estimated
    # a target no order fits acceptably (stable, invertible prior) in the observer form is fitted in the
    # innovations form, which handles any (p, q); if that fails too, the invertibility requirement is dropped
    fopts = law.fit_options
    function fitspec(P, spec)
        irs = reshape(P, 1, ns, T); orders = spec === nothing ? law.orders : [spec]
        try
            return fit_irf(irs; real_poles = law.real_poles, difference = law.difference, accept = invertible, tol = law.tol_fit,
                           fopts..., orders = orders)
        catch e
            e isa ErrorException || rethrow()
        end
        opts = merge(fopts, (form = :innovations,))
        try
            return fit_irf(irs; real_poles = law.real_poles, difference = law.difference, accept = invertible, tol = law.tol_fit,
                           opts..., orders = orders)
        catch e
            e isa ErrorException || rethrow()
        end
        @warn "FittedVARMA: no stable VARMA with an invertible prior fits a target; using the best fit without the invertibility requirement"
        try
            return fit_irf(irs; real_poles = law.real_poles, difference = law.difference, tol = law.tol_fit, opts..., orders = orders)
        catch e
            e isa ErrorException || rethrow()
        end
        nothing                                                                  # no stable fit at all (the caller then uses the exact state)
    end
    # a target that does not move gets no attention: no state is fitted for it (action 0).  If no
    # target moves (e.g. the first round, from perfect information), the agent is taken to track them:
    # the same (zero) action, but a zero expectation matrix would freeze the action in the next round's equilibrium
    moving = [maximum(abs, P) > 1e-8 for P in tgts]            # numerical noise counts as flat
    any(moving) || return (f = ExpectationMatrix(Matrix(1.0I, ns * T, ns * T), ns), bits = 0.0, sol = warm)
    prev = warm === nothing ? nothing : warm.order
    preverr = warm === nothing || !haskey(warm, :fiterr) ? nothing : warm.fiterr
    fits = Any[nothing for _ in tgts]; errs = fill(NaN, length(tgts))
    if law.fixed !== nothing                                     # the published parameterisation: exactly these orders, no search
        length(law.fixed) == length(tgts) || error("FittedVARMA: `fixed` has $(length(law.fixed)) orders for $(length(tgts)) targets $(keys(tgts))")
        # the fit at the fixed order: the time-domain least squares, then the frequency-domain fit at real nodes, then the fit
        # of the previous round; the prior is not required to be invertible
        prevfits = warm === nothing || !haskey(warm, :fits) ? nothing : warm.fits
        for (j, P) in enumerate(tgts)
            moving[j] || continue
            o = law.fixed[j]; form = o[2] ≥ o[1] ? :innovations : get(fopts, :form, :observer); fit = nothing
            for kw in ((), (method = :freq, nodes = real_nodes(199), rtol = 0.0, atol = 1e-6))
                fit = try fit_irf(reshape(P, 1, ns, T); real_poles = law.real_poles, difference = law.difference, tol = Inf,
                                  merge(fopts, (form = form,))..., kw..., orders = [o])
                      catch e; e isa ErrorException || rethrow(); nothing end
                fit === nothing || break
            end
            if fit === nothing
                prevfits !== nothing && prevfits[j] !== nothing || error("FittedVARMA: the fixed order $o gives no stable fit for the target $(keys(tgts)[j]) (time- and frequency-domain), and there is no earlier round's fit to keep")
                @warn "FittedVARMA: no stable fit of the fixed order $o for the target $(keys(tgts)[j]) this round; the previous round's fit is kept" maxlog = 5
                fit = prevfits[j]
            end
            fits[j] = fit; errs[j] = fit[2]
        end
        @goto stacked
    end
    for (j, P) in enumerate(tgts)
        moving[j] || continue
        kept = prev === nothing || prev[j] === nothing ? nothing : (try fitspec(P, prev[j]) catch; nothing end)
        # keep the specification chosen earlier (the state's coordinates stay the same, the warm start
        # applies) unless its fit has degraded by `switch_gain` relative to when it was chosen
        e0 = preverr === nothing ? law.tol_fit : max(law.switch_gain * preverr[j], law.tol_fit)
        if kept !== nothing && kept[2] ≤ e0
            fits[j] = kept; errs[j] = preverr === nothing ? kept[2] : preverr[j]
        else                                            # search again; switch only if clearly better (hysteresis)
            best = fitspec(P, nothing)
            # a target that moves and that no VARMA fits: the solve stops and says why
            best === nothing && error("FittedVARMA: no stable VARMA of orders $(law.orders) fits the target $(keys(tgts)[j]) " *
                "(peak $(round(maximum(abs, P), sigdigits = 3))).  Either the orders are too low for this target (allow higher ones, " *
                "e.g. orders = [(q, q - 1) for q in 2:8]), or no VARMA will do: use the MA window state, MAWindow(T).")
            fits[j] = kept !== nothing && best[2] > kept[2] / law.switch_gain ? kept : best; errs[j] = fits[j][2]
            # a stable fit that misses the target (relative error above 0.1% of the target's sum of squares) is not accepted either
            rel = fits[j][2] / max(sum(abs2, P), 1e-300)
            rel > 1e-3 && error("FittedVARMA: the best stable fit of orders $(law.orders) to the target $(keys(tgts)[j]) misses it by " *
                "$(round(100rel, sigdigits = 2))% of its sum of squares (error $(round(errs[j], sigdigits = 2))).  Either the orders are too low for " *
                "this target (allow higher ones, e.g. orders = [(q, q - 1) for q in 2:8]), or no VARMA will do: use MAWindow(T).")
        end
    end
    @label stacked
    ss = foldl(stack, [f[1] for f in fits if f !== nothing])                   # one fitted state per moving target, stacked
    order = Tuple(f === nothing ? nothing : f[3] for f in fits)
    nf = nstates(ss)
    Ψf = zeros(length(tgts), nf); r = 0                                         # Ψ: picks each moving target out of the state
    for (j, f) in enumerate(fits)
        f === nothing && continue
        Ψf[j, :] = ss.H[r+1, :]; r += 1
    end
    A, B, Ψ = append_idio(ss.A, ss.B, Ψf, idio)
    sol = solve_ri_floor(RIProblem(λ = i.λ, β = a.β, A = A, B = B, Ψ = Ψ, Θ = Θ,
                             warm = warm === nothing ? nothing : warm.ri); i.options...)
    (f = ExpectationMatrix(smoother_matrix(sol, ns, T), ns), bits = sol.bits, sol = (ri = sol, order = order, fiterr = errs, fits = fits))
end

"""
    smoother_matrix(sol, ns, T) -> ℰ (ns·T × ns·T)

The expectation matrix: the agents' average estimate of every past aggregate innovation, from their
state `ζ_t = A ζ_{t−1} + B ε_t` (plus their own shocks) and their signals `S_t = Γ ζ_t + ν_t`.  With the
surprise in the signals `ς_t = S_t − Γ A ζ̂_{t−1}` (variance Σς = ΓΣ₋Γ′ + Σν), the estimate of `ε_τ` is
revised at each t ≥ τ by `P_{t−τ} ς_t`, `P_ℓ = B′([A(I−KΓ)]′)^ℓ Γ′Σς⁻¹`.  After a unit innovation k at
date 1, ℰ[(k,t), (k′,s)] is the estimate at date t of innovation k′ dated t − s + 1, so that a target
path P (ns × T, the target's response to each innovation) gives the action ℰ·vec(P).  The agents
also attribute part of what they observe to innovations dated before the shock (τ ≤ 0), which the
action weights by the target at horizons t − τ + 1 > T: the path is held at its value at T beyond
the horizon (the convention of the accumulator of `MAWindow`), so those estimates go into column T.
"""
function smoother_matrix(sol::RISolution, ns::Int, T::Int)
    p, s = sol.problem, sol.signal
    size(s) == 0 && return zeros(ns * T, ns * T)
    # the variance of the surprise from the gain itself, Σς = (I − ΓK)⁻¹Σν (K = Σ₋Γ′Σς⁻¹ ⇒ ΓK = I − ΣνΣς⁻¹)
    Σς = (I - s.Γ * s.K) \ s.Σν
    smoother_matrix(p.A, p.B[:, 1:ns], s.Γ, s.K, (Σς + Σς') / 2, T)
end
"The same from the state (A, B: aggregate innovations), the signals (Γ, Σν), the gain K and the prior covariance Σ₋ (Σς = ΓΣ₋Γ′ + Σν)."
smoother_matrix(A, B, Γ, K, Σ₋, Σν, T::Int) = smoother_matrix(A, B, Γ, K, Γ * Σ₋ * Γ' + Σν, T)
"The same from the variance Σς of the surprise in the signals."
function smoother_matrix(A, B, Γ, K, Σς::AbstractMatrix, T::Int)
    ns = size(B, 2)
    M = A * (I - K * Γ)
    P = Vector{Matrix{Float64}}(undef, 2T)                                     # P_ℓ, ℓ = 0 … 2T−1 (ns × r): lags up to (T − 1) − (2 − T)
    MB = B                                                                       # [A(I−KΓ)]^ℓ B
    for ℓ in 1:2T; P[ℓ] = (Γ * MB)' / Σς; MB = M * MB; end
    ζ, ζ̂ = filtered_irf(A, B, Γ, K, T)                                          # the state and its estimate, unit innovations
    ℰ = zeros(ns * T, ns * T)
    for k in 1:ns
        ς = [Γ * (ζ[:, k, t] - A * (t > 1 ? ζ̂[:, k, t-1] : zeros(size(A, 1)))) for t in 1:T]   # surprises in the signals
        for τ in 2-T:T                                                           # date of the innovation (≤ 0: before the shock)
            est = zeros(ns)
            for t in max(τ, 1):T                                                 # revised at each date t by P_{t−τ} ς_t
                est += P[t-τ+1] * ς[t]
                sh = min(t - τ + 1, T)                                           # horizons beyond T: the path held at its value at T
                for kp in 1:ns; ℰ[k+(t-1)*ns, kp+(sh-1)*ns] += est[kp]; end
            end
        end
    end
    ℰ
end
