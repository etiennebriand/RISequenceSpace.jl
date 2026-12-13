using Test, LinearAlgebra
using RISequenceSpace
using RISequenceSpace.Attention
using RISequenceSpace.VARMA
using RISequenceSpace.VARMA: has_unit_root

@testset "RISequenceSpace" begin

@testset "attention problem" begin
    # static tracking of an AR(1) (β = 0): the posterior variance is λ/(2Ω0) when attention is positive
    ρ, λ, Ω0 = 0.9, 0.1, 1.0
    prob = RIProblem(λ = λ, β = 0.0, A = [ρ;;], B = [1.0;;], Ψ = [1.0;;], Θ = -2 * Ω0)
    sol = solve_ri(prob; tol = 1e-12, maxit = 100_000)
    @test sol.converged
    @test sol.Σ[1, 1] ≈ λ / (2 * Ω0) rtol = 1e-8
    @test sol.bits ≈ 0.5 * log2(sol.Σ₋[1, 1] / sol.Σ[1, 1]) rtol = 1e-8
    # the optimal signal's Kalman filter delivers that posterior
    s = sol.signal
    _, Σ₋, Σ, _ = kalman_riccati(prob.A, prob.B, s.Γ, s.Σν)
    @test Σ ≈ sol.Σ rtol = 1e-6
    @test Σ₋ ≈ sol.Σ₋ rtol = 1e-6
    # information too expensive: no signal, no bits
    sol0 = solve_ri(RIProblem(λ = 1e6, β = 0.0, A = [ρ;;], B = [1.0;;], Ψ = [1.0;;], Θ = -2 * Ω0))
    @test size(sol0.signal) == 0 && sol0.bits == 0
    # a (nearly) noiseless signal on the whole state: estimates = truth
    A = [0.5 0.1; 0.0 0.8]; B = [1.0 0.0; 0.3 1.0]; Γ = Matrix(1.0I, 2, 2)
    K, _, _, _ = kalman_riccati(A, B, Γ, 1e-12I(2))
    ζ, ζ̂ = filtered_irf(A, B, Γ, K, 10)
    @test maximum(abs, ζ - ζ̂) < 1e-8
    # warm start reproduces the solution
    solw = solve_ri(RIProblem(λ = λ, β = 0.0, A = [ρ;;], B = [1.0;;], Ψ = [1.0;;], Θ = -2 * Ω0, warm = sol); tol = 1e-12)
    @test solw.Σ ≈ sol.Σ rtol = 1e-8
    # Afrouzi–Yang (DRIPs.jl) algorithm: same solution; fixed capacity
    A3 = [0.9 0.1 0.0; 0.0 0.6 0.0; 0.0 0.0 0.3]; B3 = [1.0 0.0; 0.5 1.0; 0.0 0.8]; Ψ3 = [1.0 0.5 0.0; 0.0 0.0 1.0]
    prob3 = RIProblem(λ = 0.4, β = 0.9, A = A3, B = B3, Ψ = Ψ3, Θ = -2.0)
    ay = solve_ri(prob3; method = :afrouzi_yang, tol = 1e-10, maxit = 100_000)
    dm = solve_ri(prob3; tol = 1e-12, maxit = 1_000_000)
    @test ay.Σ ≈ dm.Σ rtol = 1e-7
    @test ay.bits ≈ dm.bits rtol = 1e-8
    # the Miao–Wu–Young iteration (their order of updates): same fixed point
    mw = solve_ri(prob3; method = :mwy, tol = 1e-12)
    @test mw.converged
    @test mw.bits ≈ dm.bits rtol = 1e-8
    ac = solve_ri(prob3; method = :afrouzi_yang, capacity = 1.0, tol = 1e-10, maxit = 100_000)
    @test ac.bits ≈ 1.0 atol = 1e-8
end

@testset "attention problem in the frequency domain" begin
    # the transform against its definition, and its inverse
    g = Attention.Grid(64); x = ComplexF64.(sin.(1:64) .+ im .* cos.(2 .* (1:64)))
    y = Attention.transform!(copy(x), g)
    @test y ≈ [sum(x[n+1] * cis(-2π * k * n / 64) for n in 0:63) for k in 0:63]
    @test Attention.transform!(copy(y), g; inverse = true) ≈ x
    @test_throws ArgumentError Attention.Grid(60)
    # against the time-domain solver on the history of innovations, β = 1: actions, bits and the expectation matrix
    T = 60; A = [i == j + 1 ? 1.0 : 0.0 for i in 1:T, j in 1:T]; B = zeros(T, 1); B[1] = 1
    hump = [(0.8^(k + 1) - 0.7^(k + 1)) / 0.1 for k in 0:T-1]
    for (P, Θ, λ) in ((reshape(hump, 1, :), -2.0, 2.0), (reshape(hump, 1, :), -2.0, 60.0),
                      (vcat((0.9 .^ (0:T-1))', hump'), -[2.0 0.4; 0.4 0.5], 1.0))
        sol = solve_ri(RIProblem(λ = λ, β = 1.0, A = A, B = B, Ψ = P, Θ = Θ); method = :fast, tol = 1e-10)
        f = solve_frequency(P, Θ, λ; tol = 1e-10)
        @test f.converged
        @test f.x ≈ ri_irf(sol; T = T, noise = false)[3][:, 1, :] atol = 1e-8
        @test f.bits ≈ sol.bits atol = 1e-8
        @test P * f.ℰ' ≈ f.x atol = 1e-8
    end
    # a warm start from the solution stops at once; a vector is one target
    f = solve_frequency(hump, -2.0, 2.0; tol = 1e-10)
    fw = solve_frequency(hump, -2.0, 2.0; tol = 1e-10, warm = f)
    @test fw.iter ≤ 2 && fw.x ≈ f.x
    # information too expensive: no attention, a zero expectation matrix
    f0 = solve_frequency(hump, -2.0, 1e6)
    @test f0.converged && f0.bits == 0 && all(iszero, f0.ℰ) && all(iszero, f0.x)
    @test_throws ArgumentError solve_frequency(hump, -2.0, 2.0; grid = 64)
    @test_throws ArgumentError solve_frequency(hump, -2.0, 0.0)
    @test_throws ArgumentError RationalInattention(1.0; method = :frequency, floor = 0.01)
end

@testset "varma" begin
    # ARMA(1,1): exact recovery in the time domain and from nodes on a circle
    v = Varma([[0.8;;]], [[1.0;;], [0.4;;]])
    irs = irf(v, 60)
    w = fit_varma(irs, (1, 1))
    @test w.AR[1][1] ≈ 0.8 && w.MA[2][1] ≈ 0.4
    z = circle_nodes(64)
    wn = fit_varma_nodes(transfer(v, z), z, 1, 1)
    @test wn.AR[1][1] ≈ 0.8 atol = 1e-8
    # the companion realization reproduces the VARMA's impulse responses
    @test irf(realization(v), 60) ≈ irs
    # unit roots: detected, fitted in first differences, levels reproduced
    lvl = reshape(cumsum([0.6^t for t in 0:79]), 1, 1, :)            # random walk + AR(1) in differences
    @test has_unit_root(lvl) && !has_unit_root(reshape([0.6^t for t in 0:79], 1, 1, :))
    ss, err, _ = fit_irf(lvl; orders = [(1, 0), (2, 1)])
    @test err < 1e-12
    @test irf(ss, 80) ≈ lvl atol = 1e-8
    # real poles: a complex-root process is rejected when real_poles = true
    osc = irf(Varma([[1.2;;], [-0.6;;]], [[1.0;;]]), 60)
    @test has_complex_poles(realization(fit_varma(osc, (2, 0))).A)
    @test_throws ErrorException fit_irf(osc; orders = [(2, 0)], real_poles = true)
end

include(joinpath(@__DIR__, "models", "small_scale_dsge.jl"))

@testset "sequence space (NK example)" begin
    p = NKParams()
    m = nk_model(p)
    # perfect information, flexible prices: marginal cost zero, output at its natural level
    r0 = solve(m, [firms(p), households(p)])
    @test r0.paths.resid < 1e-10
    @test maximum(abs, r0.paths.mc) < 1e-10
    @test r0.paths.y ≈ r0.paths.ynat atol = 1e-10
    # sticky information with θ = 1 is perfect information
    r1 = solve(m, [firms(p, StickyInfo(1.0)), households(p)])
    @test r1.paths.y ≈ r0.paths.y atol = 1e-10
    # a nearly noiseless signal on the current innovations is perfect information (MAWindow(T): no truncation)
    S = zeros(2, 2, p.T); S[1, 1, 1] = 1; S[2, 2, 1] = 1
    rs = solve(m, [firms(p, NoisySignal(S, 1e-12I(2)); law = MAWindow(p.T; level = true)), households(p)])
    @test rs.paths.y ≈ r0.paths.y atol = 1e-6
    # the expectations applied as a matrix are the expectations
    st = AgentState(MAWindow(20), 2, p.T)
    f, _ = RISequenceSpace.signal_expectations(st, [1.0 zeros(1, st.nx - 1)], [0.5;;])
    P = randn(2, p.T)
    @test vec(apply(f, P)) ≈ expectation_matrix(f) * vec(P)
    # The reference settings: monetary shock only, costs of attention 200 (firms) and 30 (households), plain damped loop.
    pm = NKParams(ϵp = 4/3, ηw = 4.0, ρr = 0.85, ρm = 0.2, ωW = 1.06, hwage = :original, T = 100, shocks = [:m])
    mm = nk_model(pm)
    ri(law = FittedVARMA(); λ = 200.0, kw...) = firms(pm, RationalInattention(λ; kw...); law = law)
    # RI firms: converges and is certified; the fitted VARMA (default) and the MA(40) window agree; the agent as
    # an exogenous path reaches the same fixed point
    rb = solve(mm, [ri(), households(pm)]; accelerate = :none)
    rv = solve(mm, [ri(MAWindow(40; level = true)), households(pm)]; accelerate = :none)
    re = solve(mm, [ri(MAWindow(40; level = true)), households(pm)]; exogenous = [:firms], accelerate = :none, maxit = 1000)
    @test rb.converged && rb.certified && rv.converged && rv.certified && re.converged
    @test rb.paths.resid < 1e-10 && re.paths.resid < 1e-10
    @test 0.2 < rb.bits[:firms] < 0.28
    @test maximum(abs, rb.paths.y - rv.paths.y) < 2e-3
    @test maximum(abs, rb.paths.y - re.paths.y) < 1e-3
    # partial equilibrium at the fixed point's paths reproduces the fixed point: same bits, same actions (prices)
    pe = solve_pe(mm, [ri(MAWindow(40; level = true)), households(pm)], rv)
    @test abs(pe.bits[:firms] - rv.bits[:firms]) < 1e-4 && maximum(abs, pe.actions[:firms].action - rv.paths.p) < 1e-3
    @test collect(keys(solve_pe(mm, [ri(MAWindow(40; level = true)), households(pm)], rv; only = :firms).bits)) == [:firms]
    # the Afrouzi–Yang step gives the same equilibrium as the (default) damped step
    rd = solve(mm, [ri(; method = :afrouzi_yang), households(pm)]; accelerate = :none)
    @test rd.converged && maximum(abs, rd.paths.y - rb.paths.y) < 1e-3
    # attention falls and the real effect grows with the cost of information; no attention at 600
    r6 = solve(mm, [ri(; λ = 60.0), households(pm)]; accelerate = :none)
    rz = solve(mm, [ri(; λ = 600.0), households(pm)]; accelerate = :none)
    @test r6.certified && rz.certified && r6.bits[:firms] > rb.bits[:firms] > 0.1 && abs(rz.bits[:firms]) < 1e-6
    @test abs(r6.paths.y[1, 1]) < abs(rb.paths.y[1, 1]) < abs(rz.paths.y[1, 1]) && maximum(abs, rz.paths.p) < 1e-8
    # RI firms (cost 20) and RI households (consumption and wage setting, cost 30): simultaneous and Gauss–Seidel damped
    # loops, from perfect information, reach the same certified fixed point; so does the MA(40) window
    both(law) = [ri(law; λ = 20.0), households(pm, RationalInattention(30.0); law = law)]
    rs = solve(mm, both(FittedVARMA()); accelerate = :none)
    rg = solve(mm, both(FittedVARMA()); accelerate = :none, sequential = true)
    rq = solve(mm, both(MAWindow(40; level = true)); accelerate = :none, sequential = true)
    @test rs.certified && rg.certified && rq.certified && rs.paths.resid < 1e-10
    @test maximum(abs, rs.paths.y - rg.paths.y) < 1e-3 && 0.15 < rg.bits[:firms] < 0.19 && 0.04 < rg.bits[:households] < 0.07
    @test maximum(maximum(abs, getproperty(rg.paths, v)[1, 1:40] - getproperty(rq.paths, v)[1, 1:40]) for v in (:y, :π, :c, :w)) < 1e-3
    # the MA window: a path is represented exactly over the window; with the level state a permanent response is held
    st2 = AgentState(MAWindow(10; level = true), 1, 60); Pr = randn(1, 60)
    @test represented(st2, Pr)[1, 1:10] ≈ Pr[1, 1:10] atol = 1e-12
    @test represented(st2, fill(-0.7, 1, 60)) ≈ fill(-0.7, 1, 60) atol = 1e-12
    @test represented(AgentState(MAWindow(60; level = false), 1, 60), Pr) ≈ Pr atol = 1e-12
    # the accumulator is loaded per target: a permanent response is held at its value past the window, a stationary one is zero
    # beyond it — decided from the response (:auto), or set per target with a tuple of Bools
    Pp = fill(-0.7, 1, 60); Ps = reshape(0.9 .^ (0:59), 1, 60); tg = (perm = Pp, stat = Ps)
    Ψ = target_loading(AgentState(MAWindow(10), 1, 60), tg)                 # level = :auto
    @test Ψ[1, 11] ≈ -0.7 && Ψ[2, 11] == 0.0 && Ψ[2, 1:10] ≈ Ps[1, 1:10]
    @test target_loading(AgentState(MAWindow(10; level = (true, false)), 1, 60), tg) == Ψ
    @test target_loading(AgentState(MAWindow(10; level = true), 1, 60), tg)[2, 11] ≈ Ps[1, 11]
    @test_throws ArgumentError target_loading(AgentState(MAWindow(10; level = (true,)), 1, 60), tg)
    @test size(target_loading(AgentState(MAWindow(10; level = false), 1, 60), tg), 2) == 10
end

include(joinpath(@__DIR__, "models", "rbc_common.jl"))
include(joinpath(@__DIR__, "models", "rbc_section5.jl"))
include(joinpath(@__DIR__, "models", "rbc_section6.jl"))

@testset "a price pinned down only by perceptions (Maćkowiak–Wiederholt, Section 6)" begin
    # The wage enters the model only through the firms' and households' perceived targets: the agents' expectations must
    # respond to a target at every horizon.  Firms inattentive, then households switched on (Gauss–Seidel), damped
    # loop; the fitted VARMA and the MA window agree and match MW's information flows (0.4019, 0.9963 bits).
    p = S6Params(); m = s6_model(p)
    function two_steps(law)
        rf = solve(m, [s6_firms(p; law = law), s6_households(p, PerfectInfo(); law = law)]; accelerate = :none, maxit = 300)
        rf, solve(m, [s6_firms(p; law = law), s6_households(p; law = law)]; accelerate = :none, sequential = true, maxit = 300, start = rf)
    end
    vf, vb = two_steps(FittedVARMA())
    qf, qb = two_steps(MAWindow(80))
    @test vf.certified && vb.certified && qf.certified && qb.certified
    @test vb.paths.resid < 1e-9 && qb.paths.resid < 1e-9
    @test abs(vb.bits[:firms] - 0.4019) < 5e-3 && abs(vb.bits[:households] - 0.9963) < 5e-3
    @test abs(qb.bits[:firms] - vb.bits[:firms]) < 2e-3 && abs(qb.bits[:households] - vb.bits[:households]) < 2e-3
    @test maximum(maximum(abs, getproperty(qb.paths, v)[1, 1:40] - getproperty(vb.paths, v)[1, 1:40]) for v in (:y, :c, :i, :k, :l, :w)) < 2e-2
    # the attention problems solved in the frequency domain: the same equilibrium
    freq(λ_MW) = RationalInattention(λ_ours(λ_MW); method = :frequency)
    ff = solve(m, [s6_firms(p, freq(p.λf_MW); law = MAWindow(80)), s6_households(p, PerfectInfo(); law = MAWindow(80))]; accelerate = :none, maxit = 300)
    fb = solve(m, [s6_firms(p, freq(p.λf_MW); law = MAWindow(80)), s6_households(p, freq(p.λh_MW); law = MAWindow(80))];
               accelerate = :none, sequential = true, maxit = 300, start = ff)
    @test fb.certified && fb.paths.resid < 1e-9
    @test abs(fb.bits[:firms] - vb.bits[:firms]) < 2e-3 && abs(fb.bits[:households] - vb.bits[:households]) < 2e-3
    @test maximum(maximum(abs, getproperty(fb.paths, v)[1, 1:40] - getproperty(vb.paths, v)[1, 1:40]) for v in (:y, :c, :i, :k, :l, :w)) < 2e-2
    # it solves one shock at a time, for agents with β = 1
    @test_throws ArgumentError RISequenceSpace.frequency_expectations(freq(p.λf_MW), (X = zeros(2, p.T),), -2.0; warm = nothing)
    @test_throws ArgumentError solve(m, [Agent(:firms, freq(p.λf_MW); target = v -> (X1 = v.X1star, X2 = v.X2star), Θ = -2 .* [H1(p), H2(p)], β = 0.99, law = MAWindow(80)),
                                         s6_households(p, PerfectInfo(); law = MAWindow(80))]; accelerate = :none, maxit = 5)
    # the guard: expectations that do not respond to the wage leaves it free, and the solve says so
    dead = Dict{Symbol,RISequenceSpace.Expectations}(:firms => ExpectationMatrix(zeros(p.T, p.T), 1), :households => ExpectationMatrix(zeros(p.T, p.T), 1))
    err = try solve_ge(m, dead); "" catch e; sprint(showerror, e) end
    @test occursin("not pinned down", err) && occursin("`w`", err)
end

end
