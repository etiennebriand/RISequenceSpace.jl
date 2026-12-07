#==============================================================================
  The equilibrium as a linear system in the unknown paths, and the attention fixed point.
==============================================================================#

"""
    SequenceModel(; shocks, T, unknowns, blocks, targets)

A linear model in the sequence space.

* `shocks`: names of the aggregate shocks (the rows of every path); `T`: horizon.
* `unknowns`: names of the unknown paths.
* `blocks(U, expectations)`: all paths (a NamedTuple) from the unknowns `U` (a NamedTuple of ns × T
  matrices) given the agents' expectations (a Dict name => Expectations; use `apply(expectations[name], target)`).
* `targets(v, expectations)`: the equilibrium conditions, one ns × T residual matrix per unknown.

Both must be affine in the unknowns.
"""
Base.@kwdef struct SequenceModel
    shocks::Vector{Symbol}
    T::Int
    unknowns::Vector{Symbol}
    blocks::Function
    targets::Function
end
nshocks(m::SequenceModel) = length(m.shocks)

function unknowns_tuple(m::SequenceModel, u::AbstractVector)
    ns, T = nshocks(m), m.T; n = ns * T
    NamedTuple{Tuple(m.unknowns)}(Tuple(reshape(u[(i-1)*n+1:i*n], ns, T) for i in eachindex(m.unknowns)))
end
target_vector(m::SequenceModel, u, expectations) = (v = m.blocks(unknowns_tuple(m, u), expectations); vcat((vec(r) for r in m.targets(v, expectations))...))

"""
    pinned_solve(m, J, b, names) -> −J⁻¹b

The linear solve of the equilibrium system, guarded: if the system is singular (or so close that
the solution is meaningless), the error names the paths that no equation pins down — the columns
of J are blocks of ns·T, one per name in `names` (the unknowns, then any action paths) — and the
horizons concerned.  The usual cause: a variable that enters the model only through what agents
perceive, with expectations that do not respond to it at those horizons.
"""
function pinned_solve(m::SequenceModel, J::AbstractMatrix, b::AbstractVector, names)
    F = lu(J; check = false)
    if issuccess(F)
        rc = LinearAlgebra.LAPACK.gecon!('1', copy(F.factors), opnorm(J, 1))
        if rc > 1e-13
            u = F \ b
            all(isfinite, u) && return -u
        end
    end
    ns, T = nshocks(m), m.T; n = ns * T
    S = svd(J); nullity = max(count(<(1e-10 * S.S[1]), S.S), 1)
    v = sqrt.(vec(sum(abs2, S.V[:, end-nullity+1:end]; dims = 2)))               # weight of each unknown in the free directions
    w = [maximum(abs, v[(i-1)*n+1:i*n]) for i in eachindex(names)]
    parts = String[]
    for i in sortperm(w; rev = true)
        w[i] > 0.1 * maximum(w) || continue
        blk = reshape(abs.(v[(i-1)*n+1:i*n]), ns, T)
        ks = [k for k in 1:ns if maximum(blk[k, :]) > 0.1 * maximum(blk)]
        ts = [t for t in 1:T if maximum(blk[:, t]) > 0.1 * maximum(blk)]
        push!(parts, "`$(names[i])` (shock$(length(ks) > 1 ? "s" : "") $(join(m.shocks[ks], ", ")), horizons $(minimum(ts))–$(maximum(ts)))")
    end
    error("the equilibrium system is not pinned down ($nullity free direction$(nullity > 1 ? "s" : "")): no equation determines " *
          join(parts, "; ") * ".  A variable that enters the model only through what the agents perceive needs expectations that " *
          "responds to it at every horizon: check the agents' laws of motion and that each unknown appears in a target condition.")
end

"""
    solve_ge(m, expectations) -> paths (NamedTuple, with `resid` the largest equilibrium residual)

One linear solve for the unknown paths given the agents' expectations: the equilibrium conditions are
`Φ_x·x + Φ_ε·ε = 0`, with `Φ_x` built column by column (a unit impulse in each unknown, innovation and
date) and `Φ_ε·ε` the conditions at x = 0, so that `x = −Φ_x⁻¹Φ_ε·ε`.
"""
function solve_ge(m::SequenceModel, expectations::AbstractDict)
    nu = length(m.unknowns) * nshocks(m) * m.T
    b = target_vector(m, zeros(nu), expectations)
    length(b) == nu || throw(DimensionMismatch("$(length(b)) target equations for $nu unknowns"))
    J = zeros(nu, nu); e = zeros(nu)
    for j in 1:nu
        e[j] = 1.0; J[:, j] = target_vector(m, e, expectations) - b; e[j] = 0.0
    end
    u = pinned_solve(m, J, b, m.unknowns)
    merge(m.blocks(unknowns_tuple(m, u), expectations), (resid = maximum(abs, target_vector(m, u, expectations)),))
end

"""
The part of `Φ_x` that does not change across rounds, built once.  Each action of each looping agent
is an extra unknown path (the agent's block is `GivenPath(actions)`): the model rows `Jm·u + bm`
and each action's target `Ta·u + ta`, u = [unknowns; actions].  Each round only adds the rows
action − ℰ·target = 0, with ℰ the agent's current expectation matrix (the same for all its actions).
"""
function fixed_system(m::SequenceModel, base::AbstractDict, looping, v0)
    ns, T = nshocks(m), m.T; n = ns * T; nu = length(m.unknowns) * n
    acts = [(a, keys(targets(a, v0))) for a in looping]                 # (agent, action names)
    slots = [(a, name) for (a, names) in acts for name in names]        # one unknown path per action
    function F(u, base = base)
        expectations = copy(base); j = 0
        for (a, names) in acts
            paths = NamedTuple{names}(Tuple(reshape(u[nu+(j+i-1)*n+1:nu+(j+i)*n], ns, T) for i in eachindex(names)))
            expectations[a.name] = GivenPath(paths); j += length(names)
        end
        v = m.blocks(unknowns_tuple(m, u[1:nu]), expectations)
        vcat((vec(r) for r in m.targets(v, expectations))..., (vec(targets(a, v)[name]) for (a, name) in slots)...)
    end
    N = nu + length(slots) * n
    b = F(zeros(N)); J = zeros(length(b), N); e = zeros(N)
    for j in 1:N; e[j] = 1.0; J[:, j] = F(e) - b; e[j] = 0.0; end
    (nu = nu, n = n, slots = slots, Jm = J[1:nu, :], bm = b[1:nu], Ta = [J[nu+(j-1)*n+1:nu+j*n, :] for j in eachindex(slots)],
     ta = [b[nu+(j-1)*n+1:nu+j*n] for j in eachindex(slots)], F = F, N = N)
end

"""
    solve_staged(m, agents; stages = [[first inattentive agent], [all of them]], step = 0.5, kw...) -> result

The stages a cold solve goes through: in each stage the agents named are inattentive (their own `info`), the others are
at perfect information, and the stage starts from the previous stage's solution.  `step` is one step for every stage, or
a vector with one entry per stage (each entry a number or a Dict by agent, as in `solve`); the other keywords go to
`solve`.  Returns the last stage's result with the stage results in `stages`.
"""
function solve_staged(m::SequenceModel, agents::AbstractVector{Agent}; stages = nothing, step = 0.5, kw...)
    inatt = [a.name for a in agents if endogenous(a.info)]
    stages === nothing && (stages = length(inatt) ≤ 1 ? [inatt] : [inatt[1:1], inatt])
    stepv = step isa AbstractVector ? step : fill(step, length(stages))
    length(stepv) == length(stages) || throw(ArgumentError("step: one step per stage ($(length(stages)) stages)"))
    results = Any[]; start = nothing
    for (k, names) in enumerate(stages)
        ag = [a.name in names ? a : Agent(a.name, PerfectInfo(); target = a.target, Θ = a.Θ, β = a.β, law = a.law, idio = a.idio) for a in agents]
        r = solve(m, ag; step = stepv[k], start = start, sequential = k > 1, kw...)          # a `sequential` in kw overrides
        push!(results, r); start = (expectations = r.expectations, solutions = r.solutions, bits = r.bits, last = r.last)
    end
    merge(results[end], (stages = results,))
end

"""
    solve_pe(m, agents, paths = nothing; only = nothing, warm = nothing) -> (expectations, bits, solutions, targets, actions, paths)

Partial equilibrium: every agent's problem, exactly as the model defines it (targets, loss, cost of attention, state), solved
once with the aggregate paths taken as given; nothing is fed back into the paths.  `paths`: a NamedTuple of ns × T paths, or
a result of `solve` (its `paths` are used); by default the perfect-information equilibrium.  Returns, per agent (Dicts keyed
by name): the expectation matrix, the bits, the attention solution, the targets at the given paths, and the
actions those targets imply.  Given the paths of a fixed point of `solve`, it reproduces that fixed point (same expectations, bits
and actions, to the tolerance of the solve).  `only`: the agents to solve, by name (e.g. `:firms`, `[:firms, :households]`;
default all); the others are left out of the result.  `warm`: a Dict of earlier attention solutions by agent, to start each
problem from.
"""
function solve_pe(m::SequenceModel, agents::AbstractVector{Agent}, paths = nothing; only = nothing, warm = nothing)
    pick = only === nothing ? nothing : only isa Symbol ? (only,) : Tuple(only)
    pick === nothing || all(n -> any(a -> a.name === n, agents), pick) || throw(ArgumentError("only: no agent named $(setdiff(pick, [a.name for a in agents]))"))
    isresult = paths isa NamedTuple && haskey(paths, :paths) && haskey(paths, :expectations)
    v = paths === nothing ? solve_ge(m, Dict{Symbol,Expectations}(a.name => PerfectExpectations() for a in agents)) : isresult ? paths.paths : paths
    ns, T = nshocks(m), m.T
    F = Dict{Symbol,Expectations}(); B = Dict{Symbol,Float64}(); S = Dict{Symbol,Any}(); TG = Dict{Symbol,Any}(); A = Dict{Symbol,Any}()
    for a in agents
        pick === nothing || a.name in pick || continue
        o = agent_expectations(a, AgentState(a, ns, T), v; warm = warm === nothing ? nothing : get(warm, a.name, nothing))
        tg = targets(a, v)
        F[a.name] = o.f; B[a.name] = o.bits; S[a.name] = o.sol; TG[a.name] = tg; A[a.name] = actions(o.f, tg)
    end
    (expectations = F, bits = B, solutions = S, targets = TG, actions = A, paths = v)
end

"The actions implied by an expectation matrix at the targets (a NamedTuple keyed by action)."
actions(f::Expectations, tgts::NamedTuple) = NamedTuple{keys(tgts)}(Tuple(apply(f, k, tgts[k]) for k in keys(tgts)))

"One equilibrium solve given the agents' expectations, using the fixed part of `Φ_x`."
function solve_fixed(m::SequenceModel, sys, expectations, looping)
    J = copy(sys.Jm); n = sys.n; ℰs = Dict{Tuple{Symbol,Symbol},Any}()
    b = haskey(expectations, :guess) ? sys.F(zeros(sys.N), expectations)[1:sys.nu] : copy(sys.bm)   # a guess-dependent equation: constant rebuilt
    for (j, (a, name)) in enumerate(sys.slots)
        cols = sys.nu+(j-1)*n+1:sys.nu+j*n
        f = expectations[a.name]
        Ja = zeros(n, size(J, 2)); Ja[:, cols] = I(n)
        if f isa GivenPath
            ba = -vec(f.paths[name])
        else
            ℰ = get!(() -> expectation_matrix(f, name), ℰs, (a.name, name))
            Ja -= ℰ * sys.Ta[j]; ba = -ℰ * sys.ta[j]
        end
        J = [J; Ja]; b = [b; ba]
    end
    u = pinned_solve(m, J, b, vcat(m.unknowns, [Symbol(a.name, :_, name) for (a, name) in sys.slots]))[1:sys.nu]
    merge(m.blocks(unknowns_tuple(m, u), expectations), (resid = maximum(abs, target_vector(m, u, expectations)),))
end

"""
    solve(m, agents; step = 0.5, tol = 1e-4, maxit = 200, test = :paths, metric = :max, accelerate = :none,
          sequential = false, shrink = 0.5, stall = 12, exogenous = Symbol[], damp_on = :actions, start = nothing,
          certify = 20, memory = 5, trust = 3.0, blowup = Inf, maxtime = Inf, verbose = 0)

Equilibrium with the agents' information frictions.  Starting from perfect information (or `start`), each round:
current paths → each inattentive agent's targets → its attention problem → its expectation matrix → one
general-equilibrium solve given the expectations.  The fixed point is on the expectation matrices, damped with the step ω = `step`:
`ℰ ← (1 − ω)ℰ + ω·ℰ_new`.  Agents whose expectations do not depend on the paths need no rounds.  The part of the
equilibrium system that does not involve the inattentive agents is built once (`fixed_system`).

Convergence.  `test`: what the distance between rounds is measured on — `:paths` (default), the aggregate variables
that enter the agents' problems (their targets), at the start of the round against the equilibrium with the agents'
new (undamped) expectations; a vector of variable names, e.g. `[:p, :c, :w]`, those paths instead (the price level is
usually the slowest to converge); or `:actions`, the agents' actions under the new expectations against the current ones.
`metric`: `:max` (default), the largest absolute change, or `:sse`, the sum of squared changes over horizons and
shocks (the criterion of the Maćkowiak–Wiederholt codes; an error concentrated in one entry then passes at √tol).
The loop stops when the distance is below `tol`; the attention problems are then re-solved at the final targets with
`certify` times their iteration cap, and the fixed point is accepted (`certified`) only if the distance with those
expectations is also below `tol` (`certify = 0` skips the check).  The attention problems of a round are solved to the
agent's tolerance or, closer to the fixed point, to a hundredth of the previous round's distance if that is tighter.

Steps.  `step`: one number, or a Dict by agent name, e.g. `Dict(:firms => 0.5, :households => 0.05)` (agents not
listed take 0.5); the paths, Anderson's step and the step guide use the largest step of the inattentive agents.
`sequential = true`: the agents are updated one at a time, the equilibrium re-solved after each (needs
`accelerate = :none`).  `shrink` (default 0.5): when the distance has not improved on its best for `stall` rounds,
or exceeds 50 times it, the loop returns to its best iterate and multiplies the step by `shrink`; `shrink = 1`
disables it.  `accelerate = :anderson`: Anderson acceleration on the expectations with the last `memory` rounds,
safeguarded (a round whose distance has grown drops the history; the accelerated step is capped at `trust` times the
damped step, so that it cannot jump across an attention threshold); `:auto`: Anderson, falling back to damped steps at
half the step when it stalls.  `solve_staged` runs the stages a cold solve usually goes through.

The published tâtonnement.  Agents listed in `exogenous` enter through their action paths computed at the current
paths (expectations and actions fixed at the guess), and the rest of the equilibrium is solved with those paths given.
`damp_on = :actions` damps those action paths; `damp_on = :aggregates` (with `sequential = true`) damps the new
equilibrium paths instead, as Afrouzi–Yang and Maćkowiak–Wiederholt do.  A model whose equations need the current
guess (e.g. a wage set as guess + excess demand) reads it from `expectations[:guess]`.  Without exogenous agents,
`damp_on = :aggregates` damps the paths of our iteration instead of the expectations.

Other options.  `start`: a previous result whose expectations and attention solutions start the loop (continuation).
`blowup`: stop when the distance exceeds `blowup` times the first round's (a probe of the step).  `maxtime`: a time
limit in seconds.  `verbose = n > 0` prints every n rounds the distance, the bits, the attention solver's iterations
(`!` when it hit its cap) and the time.

Returns a NamedTuple: `paths` (with `resid`, the largest equilibrium residual), `expectations` (used in the last solve),
`last` (the agents' last undamped expectations), `bits`, `solutions` (the attention solutions), `residual`, `rounds`,
`converged`, `certified`, `history` (the distance of every ordinary round), `step` (the final step ω), `shrinks` (the
rounds at which the step shrank) and `guide`, a guide to the outer step (`step_guide`): the contraction over the last
rounds and the steps it implies — indicative only, and blind to the attention threshold a large step can jump across;
take it at a small step.
"""
function solve(m::SequenceModel, agents::AbstractVector{Agent}; exogenous = Symbol[], step = 0.5, tol = 1e-4,
               maxit = 200, accelerate = :none, memory = 5, certify = 20, stall = 12, trust = 3.0,
               sequential = false, verbose::Int = 0, start = nothing, blowup = Inf, damp_on = :actions, maxtime = Inf, test = :paths,
               shrink = 0.5, metric = :max)
    metric in (:sse, :max) || throw(ArgumentError("metric must be :sse (sum of squared changes) or :max (largest absolute change)"))
    0 < shrink ≤ 1 || throw(ArgumentError("shrink must be in (0, 1]: the factor applied to the step when the loop stalls (1 disables it)"))
    steps = step isa AbstractDict ? Dict{Symbol,Float64}(a.name => Float64(get(step, a.name, 0.5)) for a in agents) : Dict{Symbol,Float64}(a.name => Float64(step) for a in agents)
    inatt = [a.name for a in agents if endogenous(a.info)]
    step = isempty(inatt) ? 0.5 : maximum(steps[n] for n in inatt)                  # the scalar step (inattentive agents): paths, Anderson, the guide
    stepof(name) = steps[name]
    test === :paths || test === :actions || test isa AbstractVector{Symbol} || throw(ArgumentError("test must be :paths, :actions, or a vector of variable names"))
    damp_on in (:actions, :aggregates) || throw(ArgumentError("damp_on must be :actions or :aggregates"))
    accelerate in (:auto, :anderson, :none) || throw(ArgumentError("accelerate must be :auto, :anderson or :none"))
    sequential && accelerate !== :none && throw(ArgumentError("sequential = true needs accelerate = :none"))
    damp_on === :aggregates && !isempty(exogenous) && !sequential &&
        throw(ArgumentError("the tâtonnement (damp_on = :aggregates with exogenous agents) needs sequential = true: the guess is updated agent by agent"))
    t0 = time(); ns, T = nshocks(m), m.T
    states = Dict(a.name => AgentState(a, ns, T) for a in agents)
    expectations = Dict{Symbol,Expectations}(a.name => PerfectExpectations() for a in agents)
    bits = Dict{Symbol,Float64}(); sols = Dict{Symbol,Any}(); last = Dict{Symbol,Expectations}()
    # `start`: a previous solution (e.g. of a nearby problem: continuation) whose expectations and RI
    # solutions start the loop instead of perfect information
    started = Symbol[]
    if start !== nothing
        for a in agents
            endogenous(a.info) && haskey(start.expectations, a.name) && !(start.expectations[a.name] isa PerfectExpectations) || continue
            f0 = start.expectations[a.name]
            f0 isa GivenPath && !(a.name in exogenous) && (f0 = start.last[a.name])          # from a path-mode result: its last expectations
            a.name in exogenous && !(f0 isa GivenPath) && continue                            # an expectation matrix cannot start a path: that agent starts cold
            expectations[a.name] = f0; sols[a.name] = get(start.solutions, a.name, nothing)
            bits[a.name] = get(start.bits, a.name, NaN); last[a.name] = get(start.last, a.name, expectations[a.name]); push!(started, a.name)
        end
    end
    v = solve_ge(m, expectations)                                                     # perfect information (or the start)
    for a in agents
        a.name in started && continue
        o = agent_expectations(a, states[a.name], v)
        bits[a.name] = o.bits; sols[a.name] = o.sol; last[a.name] = o.f
        # the first step is damped like every other: from perfect information towards the first expectations under attention
        # (taken in full it can switch attention off at once and start the loop far from the fixed point)
        f1 = endogenous(a.info) ? damp(perfect_like(o.f), o.f, stepof(a.name)) : o.f
        expectations[a.name] = a.name in exogenous && endogenous(a.info) ? GivenPath(actions(f1, targets(a, v))) : f1
    end
    looping = [a for a in agents if endogenous(a.info)]
    if isempty(looping)
        v = solve_ge(m, expectations)
        return (paths = v, expectations = expectations, last = last, bits = bits, solutions = sols, residual = 0.0, rounds = 0,
                converged = true, certified = true, guide = step_guide(Float64[], step), history = Float64[], step = step, shrinks = Int[])
    end
    # the published tâtonnement: the model may use the current paths (expectations[:guess]) in an equation; the Jacobian is built
    # with that equation active (the guess present) and its constant is rebuilt every round in `solve_fixed`
    damp_on === :aggregates && !isempty(exogenous) && (expectations[:guess] = GivenPath(NamedTuple{Tuple(k for k in keys(v) if v[k] isa AbstractMatrix)}(Tuple(v[k] for k in keys(v) if v[k] isa AbstractMatrix))))
    sys = fixed_system(m, expectations, looping, v)
    v = solve_fixed(m, sys, expectations, looping)
    verbose > 0 && @printf("fixed part of Φ_x built, first solve done | %.1fs\n", time() - t0)
    auto = accelerate === :auto
    auto && (accelerate = :anderson)
    # the looping agents' expectations as one vector, and back
    pack() = vcat((expectation_vector(expectations[a.name]) for a in looping)...)
    stepvec() = vcat((fill(stepof(a.name), length(expectation_vector(expectations[a.name]))) for a in looping)...)   # the per-agent steps on x
    function unpack!(x)
        i = 0
        for a in looping
            n = length(expectation_vector(expectations[a.name])); expectations[a.name] = with_vector(expectations[a.name], x[i+1:i+n]); i += n
        end
    end
    x = pack()
    Xh = zeros(length(x), 0); Rh = zeros(length(x), 0)                          # Anderson history: iterates and residuals
    res, rounds, mode, certified = Inf, 0, "damped", false
    best = (Inf, copy(x), copy(x))                                               # (residual, iterate, its image)
    certifying = false
    bestit = 0                                                                   # round of the best residual (stall detection)
    res_prev = Inf; history = Float64[]                                         # the distance of every ordinary round (for `step_guide`)
    sbest = (Inf, copy(x), v); sbestit = 0; shrinks = Int[]                     # the step-shrinking guard: best iterate so far
    function stalled!(it, res)
        res < sbest[1] && (sbest = (res, pack(), v); sbestit = it)
        shrink < 1 && it ≥ 6 && (it - sbestit ≥ stall || res > 50 * sbest[1]) || return false
        verbose > 0 && @printf("round %4d | no improvement on the best distance (%.2e at round %d) for %d rounds: back to it, step %.3g → %.3g\n", it, sbest[1], sbestit, it - sbestit, step, step * shrink)
        unpack!(sbest[2]); v = sbest[3]; step *= shrink; for k in keys(steps); steps[k] *= shrink; end; sbestit = it; push!(shrinks, it)
        true
    end
    # distance on the aggregates that enter the agents' problems: the sum of squared changes (over horizons and shocks)
    # of every agent's targets at the paths va against vb, or of the variables named in `test`
    dist2(A, B) = metric === :sse ? sum(abs2, A .- B) : maximum(abs, A .- B)
    dist = Dict{Symbol,Float64}()
    # the verbose line: distance, and per agent its distance, bits, fitted orders and attention-solver iterations
    leaves(x) = x isa RISolution || (x isa NamedTuple && haskey(x, :ri)) ? [x] :
                x isa Union{AbstractVector,NamedTuple} ? reduce(vcat, (leaves(y) for y in x); init = Any[]) : Any[]
    function detail(a)
        ls = leaves(sols[a.name]); isempty(ls) && return ""
        ri(l) = l isa RISolution ? l : l.ri
        join([(l isa NamedTuple && haskey(l, :order) ? " order $(l.order)" : "") *
              (ri(l).converged ? @sprintf(" RI %d it", ri(l).iter) : @sprintf(" RI %d it! (err %.0e)", ri(l).iter, ri(l).err)) for l in ls], ";")
    end
    say(it) = (@printf("round %4d | distance to fixed point %.2e (tol %.0e) | %s | %s | %.1fs\n", it, res, tol,
                       join([@sprintf("%s: dist %.2e bits %.3f%s", a.name, get(dist, a.name, NaN), bits[a.name], detail(a)) for a in looping], " ; "),
                       mode, time() - t0); flush(stdout))
    agg(xs) = metric === :sse ? sum(xs) : maximum(xs)
    pathdist(va, vb) = test isa AbstractVector ? agg(dist2(va[k], vb[k]) for k in test) :
        agg(agg(dist2(ta[k], tb[k]) for k in keys(ta)) for (ta, tb) in ((targets(a, va), targets(a, vb)) for a in looping))
    for it in 1:maxit
        time() - t0 > maxtime && (verbose > 0 && @printf("round %4d | time cap (%.0f s) reached; stopping\n", it, maxtime); break)
        rounds = it; res_prev = res; res = 0.0; empty!(dist)
        newf = Dict{Symbol,Expectations}()
        if damp_on === :aggregates && isempty(exogenous) && accelerate === :none && !certifying
            # our method with the damping on the paths instead of the expectations: every agent's problem is solved at the targets
            # of the current (damped) paths, the equilibrium with those EXPECTATIONS (actions responding inside the solve) gives the
            # new paths, and the paths are damped
            for a in looping
                info = tight(a.info, 1; tol = clamp(res_prev / 100, 1e-9, 1.0))
                o = agent_expectations(info, a, states[a.name], v; warm = sols[a.name])
                bits[a.name] = o.bits; sols[a.name] = o.sol; last[a.name] = o.f; expectations[a.name] = o.f
            end
            vnew = solve_fixed(m, sys, expectations, looping)
            res = pathdist(vnew, v)
            for a in looping; dist[a.name] = res; end
            v = map((p, q) -> p isa AbstractMatrix ? (1 - step) .* p .+ step .* q : q, v, vnew)
            x = pack(); mode = "paths"; push!(history, res)
            stalled!(it, res) && continue
            if isfinite(blowup) && length(history) > 1 && (!isfinite(res) || res > blowup * history[1])
                verbose > 0 && @printf("round %4d | distance %.2e, above %g × the first (%.2e): the loop is diverging; stopping\n", it, res, blowup, history[1])
                res = Inf; break
            end
            isfinite(res) || (res = Inf; break)
            verbose > 0 && (it % verbose == 0 || res < tol || it == maxit) && say(it)
            res < tol || continue
            certifying = true                                                    # certify as in the simultaneous loop
            continue
        end
        if sequential && accelerate === :none && !certifying
            # Gauss–Seidel: each agent's expectations are updated (damped) and the equilibrium re-solved before the next agent
            for a in looping
                info = a.name in exogenous ? a.info : tight(a.info, 1; tol = clamp(res_prev / 100, 1e-9, 1.0))   # a path taken literally needs the full inner tolerance from round 1
                o = agent_expectations(info, a, states[a.name], v; warm = sols[a.name])
                bits[a.name] = o.bits; sols[a.name] = o.sol; last[a.name] = o.f
                tgts = targets(a, v)
                new, old = actions(o.f, tgts), actions(expectations[a.name], tgts)
                if test !== :actions && !(a.name in exogenous)
                    ftry = copy(expectations); ftry[a.name] = o.f
                    dist[a.name] = pathdist(solve_fixed(m, sys, ftry, looping), v)
                else
                    dist[a.name] = agg(dist2(new[k], old[k]) for k in keys(tgts))
                end
                res = max(res, dist[a.name])
                # an agent listed in `exogenous` enters through its action path computed at the current paths (expectations and
                # actions fixed at the guess: the tâtonnement of Afrouzi–Yang / Maćkowiak–Wiederholt); the equilibrium is
                # solved with that path given, and either the path (damp_on = :actions) or the new equilibrium paths
                # (damp_on = :aggregates) are damped
                if a.name in exogenous && damp_on === :aggregates
                    expectations[a.name] = GivenPath(new)
                    expectations[:guess] = GivenPath(NamedTuple{Tuple(k for k in keys(v) if v[k] isa AbstractMatrix)}(Tuple(v[k] for k in keys(v) if v[k] isa AbstractMatrix)))
                    vnew = solve_fixed(m, sys, expectations, looping)
                    # the distance to the fixed point is the UNDAMPED change of the paths (the per-round change of the actions
                    # is that times the step, and would declare convergence early at a small step)
                    dist[a.name] = pathdist(vnew, v); res = max(res, dist[a.name])
                    v = map((p, q) -> p isa AbstractMatrix ? (1 - step) .* p .+ step .* q : q, v, vnew)
                else
                    expectations[a.name] = damp(expectations[a.name], a.name in exogenous ? GivenPath(new) : o.f, stepof(a.name))
                    v = solve_fixed(m, sys, expectations, looping)
                end
            end
            x = pack(); mode = "seidel"; certifying || push!(history, res)
            !certifying && stalled!(it, res) && continue
            if !certifying && isfinite(blowup) && length(history) > 1 && (!isfinite(res) || res > blowup * history[1])
                verbose > 0 && @printf("round %4d | distance %.2e, above %g × the first (%.2e): the loop is diverging; stopping\n", it, res, blowup, history[1])
                res = Inf; break                                                   # `blowup`: a probe of the step, not a solve
            end
            verbose > 0 && (it % verbose == 0 || res < tol || it == maxit) && say(it)
            res < tol || continue
            certifying = true                                                    # certify as in the simultaneous loop
            continue
        end
        for a in looping
            # the RI step is loose while the loop is far from the fixed point and tightens with it (a
            # loose step's noise sets a floor on the residual); the certification step is converged
            info = certifying ? tight(a.info, certify) : tight(a.info, 1; tol = clamp(res_prev / 100, 1e-9, 1.0))
            o = agent_expectations(info, a, states[a.name], v; warm = sols[a.name])
            bits[a.name] = o.bits; sols[a.name] = o.sol; last[a.name] = o.f
            tgts = targets(a, v)                                       # distance on the actions (what enters the DAG)
            newf[a.name] = a.name in exogenous ? GivenPath(actions(o.f, tgts)) : o.f
            new, old = actions(newf[a.name], tgts), actions(expectations[a.name], tgts)
            dist[a.name] = agg(dist2(new[k], old[k]) for k in keys(tgts))
            res = max(res, dist[a.name])
        end
        if test !== :actions                                                         # the distance on the aggregate paths: the
            ftry = copy(expectations); for a in looping; ftry[a.name] = newf[a.name]; end     # equilibrium with every agent's new expectations
            res = pathdist(solve_fixed(m, sys, ftry, looping), v); for a in looping; dist[a.name] = res; end
        end
        certifying ? (mode = "certify") : push!(history, res)
        !certifying && accelerate === :none && stalled!(it, res) && continue
        if !certifying && isfinite(blowup) && length(history) > 1 && isfinite(res) && res > blowup * history[1]
            verbose > 0 && @printf("round %4d | distance %.2e, above %g × the first (%.2e): the loop is diverging; stopping\n", it, res, blowup, history[1])
            res = Inf; break
        end
        if !isfinite(res)
            @warn "attention loop: the distance is not finite at round $it (an agent's expectations or the equilibrium solve blew up); stopping"
            res = Inf; break
        end
        verbose > 0 && (it % verbose == 0 || res < tol || it == maxit || certifying) && say(it)
        # :auto — Anderson has stalled (no new best for `stall` rounds, or the residual blew up): back to the best
        # iterate, plain damped steps with half the step from there (Anderson restarts from that history)
        res < best[1] && (bestit = it)
        if auto && !certifying && it ≥ 6 && (it - bestit ≥ stall || res > 50 * best[1])
            f = 0.5
            verbose > 0 && @printf("round %4d | Anderson stalled (best %.2e at round %d): damped steps of %.3g from the best iterate\n", it, best[1], bestit, step * f)
            unpack!(best[2]); v = solve_fixed(m, sys, expectations, looping); x = best[2]
            Xh = zeros(length(x), 0); Rh = zeros(length(x), 0); step *= f; for k in keys(steps); steps[k] *= f; end; bestit = it; best = (best[1], best[2], best[3]); push!(shrinks, it)
            continue
        end
        if res < tol
            # loose steps got us here: certify with converged RI solutions at this target
            (certify == 0 || certifying || !any(a.info isa RationalInattention for a in looping)) && (certified = true)
            certified && break
            certifying = true
        else
            certifying = false
        end
        g = vcat((expectation_vector(newf[a.name]) for a in looping)...)             # the map's value at x
        r = g - x
        if certifying                                                            # move to the certified expectations, no damping
            x = g; Xh = zeros(length(x), 0); Rh = zeros(length(x), 0); mode = "certify"
        elseif accelerate === :anderson
            if res > 2 * best[1] && size(Xh, 2) > 0                              # safeguard: drop the history, plain step from here
                Xh = zeros(length(x), 0); Rh = zeros(length(x), 0); mode = "restart"
            else
                mode = size(Xh, 2) > 0 ? "anderson" : "damped"
            end
            res ≤ best[1] && (best = (res, copy(x), copy(g)))
            Xh = hcat(Xh, x); Rh = hcat(Rh, r)
            size(Xh, 2) > memory + 1 && (Xh = Xh[:, 2:end]; Rh = Rh[:, 2:end])
            if size(Xh, 2) ≥ 2
                dX = diff(Xh; dims = 2); dR = diff(Rh; dims = 2)
                nr = sum(abs2, dR; dims = 1)
                γ = (dR' * dR + 1e-10 * maximum(nr) * I) \ (dR' * r)
                Δ = step * r - (dX + step * dR) * γ
                # the accelerated step is kept within `trust` times the damped step: the loop may speed up
                # along a branch of the fixed point but not leap across one (attention is a threshold
                # decision: a large step can switch an agent's attention on or off and land the loop on
                # another equilibrium; branch selection is for continuation, not for step size)
                ratio = norm(Δ) / max(norm(step * r), 1e-300)
                ratio > trust && (Δ .*= trust / ratio; mode *= " (capped)")
                x = x + Δ
            else
                x = x + step * r
            end
        else
            mode = "damped"
            x = x + stepvec() .* r
        end
        unpack!(x)
        v = solve_fixed(m, sys, expectations, looping)
    end
    converged = res < tol
    converged || @warn "attention fixed point not converged (distance $res after $rounds rounds)"
    converged && !certified && @warn "attention fixed point reached but not certified: a converged RI solution at the final target moves the actions by more than tol"
    (paths = v, expectations = expectations, last = last, bits = bits, solutions = sols, residual = res, rounds = rounds,
     converged = converged, certified = certified, guide = step_guide(metric === :sse ? sqrt.(history) : history, step), history = history, step = step, shrinks = shrinks)
end

"""
    step_guide(history, step; last = 10) -> (contraction, feedback, fastest, limit)

From the distances (norms, not squared) of the last `last` ordinary rounds of a damped loop run at step `step`: the average
contraction per round ρ (geometric mean of successive ratios), the model's feedback μ = 1 − (1 − ρ)/step
implied by a monotone contraction |1 − step(1 − μ)| = ρ, the step that would contract fastest, step/(1 − ρ),
and the largest step that still converges, 2step/(1 − ρ).  A guide only (see `solve`).  `NaN`s when
fewer than three rounds are available or the distances did not shrink.
"""
function step_guide(history::Vector{Float64}, step; last = 10)
    h = filter(x -> isfinite(x) && x > 0, history); n = length(h)
    n ≥ 3 || return (contraction = NaN, feedback = NaN, fastest = NaN, limit = NaN)
    h = h[max(1, n - last):n]
    ρ = (h[end] / h[1])^(1 / (length(h) - 1))
    ρ < 1 || return (contraction = ρ, feedback = NaN, fastest = NaN, limit = NaN)
    (contraction = ρ, feedback = 1 - (1 - ρ) / step, fastest = step / (1 - ρ), limit = 2step / (1 - ρ))
end

"The same information specification with `k` times the RI iteration cap (the certification step) and, if given, a tighter tolerance."
tight(i::RationalInattention, k; tol = nothing) =
    RationalInattention(i.λ, i.separate, merge(i.options, (maxit = k * i.options.maxit, tol = tol === nothing ? i.options.tol : min(i.options.tol, tol))))
tight(i::Information, k; tol = nothing) = i
