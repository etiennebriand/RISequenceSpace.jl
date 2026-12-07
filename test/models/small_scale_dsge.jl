#==============================================================================
  A small New Keynesian model (no capital) with information frictions on the firms' pricing and on
  the households' consumption and wage setting.  Include this file to get `NKParams`,
  `nk_model(p; calvo)` (a SequenceModel) and the agent constructors `firms(p, info; law)`,
  `households(p, info; law)`.

  Model (log-linear, percent deviations):
    production      y = a + α n
    marginal cost   mc = w + (1−α) n − a            (firm j: mc_j = mc − a_j, own TFP)
    Euler plan      cstar_t = cstar_{t+1} − (1/γ)(i_t − π_{t+1} − ξ_t)      (cstar → 0)
    wages           `wages = :households`: households set their wage — two actions: consumption
                    c = their expectation of cstar, and the wage w = their expectation of
                    wstar, the wage household j would set under perfect information
                    (differentiated labour, elasticity ηw):
                        wstar = (γ cstar + ψ n + ψ ηw w) / (1 + ηw ψ)
                    loss Hessian diag(γ, ηw ω_W (1 + ηw ψ)), ω_W = WL/C = α/ϵp
                    (perfect information: w = γ c + ψ n)
                    `wage_setting = :nominal`: households set their nominal wage instead — target
                    Wstar = wstar + p, action W = their expectation of Wstar, real wage w = W − p
                    `wages = :union`: households only choose consumption; a union sets the wage
                    à la Calvo on the MRS γ c + ψ n (wage Phillips curve, slope
                    κw = (1−βζw)(1−ζw)/(ζw(1+ψηw)), wage inflation πw = w − w₋₁ + π):
                        πw_t = β πw_{t+1} + κw (γ c_t + ψ n_t − w_t)
                    ζw = 0: flexible wage, w = γ c + ψ n
    Taylor          i_t = ρ_r i_{t−1} + (1−ρ_r)(φ_π π_t + φ_y (y_t − y*_t)) + ν_t
    price level     p_t = p_{t−1} + π_t
    firms' target   p*_t = p_t + mc_t/(1 + η(1−α)/α)  (profit-maximising price with decreasing returns;
                    `pricing = :crs`: p_t + mc_t)
    pricing         p = the firms' expectation of p* (flexible prices: the only nominal friction
                    is information; perfect information gives p = p*, i.e. mc = 0)
                    `calvo = true`: firms with perfect information set prices à la Calvo instead,
                    π_t = β π_{t+1} + κ mc_t
    goods market    y = c
  Unknowns y, π, w; targets goods market, pricing, wage.  Shocks: a (TFP), m (monetary ν), b (demand ξ), u (desired markup μ).
==============================================================================#
using RISequenceSpace

Base.@kwdef struct NKParams
    β::Float64  = 0.99        # discount factor
    γ::Float64  = 1.0         # inverse EIS
    ψ::Float64  = 1.0         # inverse Frisch
    α::Float64  = 2/3         # labour share
    ϵp::Float64 = 1.2         # gross price markup ⇒ demand elasticity η = ϵ/(ϵ−1)
    ζp::Float64 = 0.75        # Calvo probability (only with nk_model(p; calvo = true))
    ηw::Float64 = 6.0         # elasticity of substitution between labour types
    wages::Symbol = :households  # who sets the wage: :households (a second action) or :union
    ζw::Float64 = 0.0         # Calvo probability of the union's wage (wages = :union; 0 = flexible)
    φπ::Float64 = 1.5; φy::Float64 = 0.125; ρr::Float64 = 0.9
    ρa::Float64 = 0.9;  σa::Float64 = 0.85  # TFP (σ in percent)
    ρm::Float64 = 0.1;  σm::Float64 = 0.2   # monetary policy
    ρb::Float64 = 0.8;  σb::Float64 = 2.0   # demand / risk premium
    ρu::Float64 = 0.8;  σu::Float64 = 1.0   # desired markup (cost-push), as the λ shock of the Paciello–Wiederholt variant
    ρai::Float64 = 0.3; σai::Float64 = 0.0  # firm-specific TFP in the firms' RI problem (σai > 0 switches it on)
    shocks::Vector{Symbol} = [:a, :m]       # any subset of :a, :m, :b, :u
    T::Int = 80
    pricing::Symbol = :drs                  # firms' target: p + mc/(1 + η(1−α)/α) (:drs, the profit-maximising price
                                            # with decreasing returns — anchors the price in marginal cost) or p + mc (:crs,
                                            # constant returns: the price feeds back on itself at full strength through the
                                            # firms' expectations, a much stiffer attention fixed point)
    ωW::Union{Nothing,Float64} = nothing    # steady-state WL/C in the wage loss (default α/ϵp)
    hwage::Symbol = :curvature              # wage-loss weight: ηw ω_W (1 + ηw ψ) (:curvature) or ηw ω_W (:original)
    wage_setting::Symbol = :real            # households set their real wage (:real) or their nominal wage (:nominal:
                                            # target Wstar = wstar + p, action W, real wage w = W − p; same loss weight)
    hfirm::Union{Nothing,Float64} = nothing # loss curvatures given directly (nothing: Hfirm(p) for the firms, γ for consumption)
    hcons::Union{Nothing,Float64} = nothing
    πzero::Union{Nothing,Int} = nothing     # from period πzero + 1 on, inflation is set to zero (the price level has reached its
                                            # new level): that equation replaces the pricing equation there (nothing: off)
end
ηp(p) = p.ϵp / (p.ϵp - 1)
"NKPC slope, Calvo with decreasing returns."
κp(p) = (1 - p.β * p.ζp) * (1 - p.ζp) / p.ζp * p.α / (p.α + (1 - p.α) * ηp(p))
"Curvature of a firm's profit in its own (log) price (Maćkowiak–Wiederholt)."
Hfirm(p) = ηp(p) * (ηp(p) + p.α * (1 - ηp(p))) / p.α^2
"Steady-state labour income over consumption, W·L/C (C = Y, W·L/Y = α/ϵp)."
ω_W(p) = p.ωW === nothing ? p.α / p.ϵp : p.ωW
"Curvature of a household's utility in its (log) wage (the wage-setting loss)."
Hwage(p) = p.hwage === :original ? p.ηw * ω_W(p) : p.ηw * ω_W(p) * (1 + p.ηw * p.ψ)
"Weight of marginal cost in the firms' target: 1 (p* = p + mc) or 1/(1 + η(1−α)/α) (decreasing returns)."
mc_weight(p) = p.pricing === :drs ? 1 / (1 + ηp(p) * (1 - p.α) / p.α) : p.pricing === :crs ? 1.0 :
    throw(ArgumentError("pricing must be :drs or :crs"))
"Slope of the union's wage Phillips curve."
κw(p) = (1 - p.β * p.ζw) * (1 - p.ζw) / (p.ζw * (1 + p.ψ * p.ηw))
"Natural output per unit of TFP (mc = 0)."
ynat_coef(p) = (1 + p.ψ) / (p.α * p.γ + p.ψ + 1 - p.α)

function shock_paths(p::NKParams)
    ns, T = length(p.shocks), p.T
    path(s, ρ, σ) = (k = findfirst(==(s), p.shocks); k === nothing ? zeros(ns, T) : ar1_path(ρ, σ, k, ns, T))
    (a = path(:a, p.ρa, p.σa), ν = path(:m, p.ρm, p.σm), ξ = path(:b, p.ρb, p.σb), μ = path(:u, p.ρu, p.σu))
end

function nk_model(p::NKParams; calvo = false)
    sh = shock_paths(p)
    function blocks(U, expectations)
        y, π, w = U.y, U.π, U.w
        ynat = ynat_coef(p) .* sh.a
        P = cumsum_path(π)
        i = ar_filter(p.ρr, (1 - p.ρr) .* (p.φπ .* π .+ p.φy .* (y .- ynat)) .+ sh.ν)
        r = i .- lead(π)
        cstar = -(1 / p.γ) .* tailsum(r .+ sh.ξ)
        c = apply(expectations[:households], :c, cstar)
        n = (y .- sh.a) ./ p.α
        wstar = (p.γ .* cstar .+ p.ψ .* n .+ p.ψ * p.ηw .* w) ./ (1 + p.ηw * p.ψ)
        mc = w .+ (1 - p.α) .* n .- sh.a .+ sh.μ                                 # real marginal cost plus the desired-markup shock
        (a = sh.a, y = y, π = π, p = P, i = i, r = r, cstar = cstar, c = c, n = n, w = w, wstar = wstar, mc = mc,
         pstar = P .+ mc_weight(p) .* mc, ynat = ynat, W = w .+ P, Wstar = wstar .+ P)
    end
    function targets(v, expectations)
        f = expectations[:firms]
        pricing = calvo && f isa PerfectExpectations ? v.π .- p.β .* lead(v.π) .- κp(p) .* v.mc : v.p .- apply(f, v.pstar)
        p.πzero === nothing || (pricing = hcat(pricing[:, 1:p.πzero], v.π[:, p.πzero+1:end]))
        mrs = p.γ .* v.c .+ p.ψ .* v.n
        wage = if p.wages === :households
            p.wage_setting === :nominal ? v.W .- apply(expectations[:households], :w, v.Wstar) : v.w .- apply(expectations[:households], :w, v.wstar)
        elseif p.wages === :union
            if p.ζw == 0
                v.w .- mrs
            else
                πw = v.w .- lag(v.w) .+ v.π
                πw .- p.β .* lead(πw) .- κw(p) .* (mrs .- v.w)
            end
        else
            throw(ArgumentError("wages must be :households or :union"))
        end
        (v.y .- v.c, pricing, wage)
    end
    SequenceModel(shocks = p.shocks, T = p.T, unknowns = [:y, :π, :w], blocks = blocks, targets = targets)
end

"""
Default law of motion of the agents' RI state: a VARMA(p, p−1), p = 2…5, fitted to the targets, the
response from the fixed-lag smoother (the library default).  `ma_law()` is the MA(40)
window with the accumulator (82 states for two shocks; the price level loads it, stationary targets do not); `MAWindow(T)` is exact.
"""
default_law() = FittedVARMA()
ma_law() = MAWindow(40)

"Firms: track p*_j = p* − a_j (own TFP), loss curvature Hfirm."
firms(p::NKParams, info = PerfectInfo(); law = default_law()) =
    Agent(:firms, info; target = v -> v.pstar, Θ = -2 * something(p.hfirm, Hfirm(p)), β = p.β, law = law,
          idio = p.σai > 0 ? Idiosyncratic(p.ρai, p.σai, -1.0) : nothing)
"""
Households: track the consumption plan cstar and (with wage setting) the wage wstar; loss Hessian
diag(γ, Hwage) — as in the household problem with differentiated labour (optionally with
idiosyncratic processes).
"""
households(p::NKParams, info = PerfectInfo(); law = default_law(), idio = nothing) =
    p.wages === :households ?
        Agent(:households, info; target = p.wage_setting === :nominal ? (v -> (c = v.cstar, w = v.Wstar)) : (v -> (c = v.cstar, w = v.wstar)),
              Θ = -2 .* [something(p.hcons, p.γ), Hwage(p)], β = p.β, law = law, idio = idio) :
        Agent(:households, info; target = v -> (c = v.cstar,), Θ = -2 * something(p.hcons, p.γ), β = p.β, law = law, idio = idio)

"A signal path loading on the time-1 innovation of shock s (for NoisySignal)."
innovation_signal(p::NKParams, s::Symbol) = (P = zeros(length(p.shocks), p.T); P[findfirst(==(s), p.shocks), 1] = 1.0; P)
