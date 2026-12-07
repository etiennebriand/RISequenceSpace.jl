#==============================================================================
  Section 6 (MW section_6.m, section_6_ge.m): firms and households are rationally inattentive.
  Firms as in Section 5.  Households choose labour supply under RI:

    target   X_t = w_t − γ (ω_W w_t + ω_D d_t)          (MW eq. 23)
    action   Y_t = E_t[X_t],  labour supply l_t = Y_t/(γ ω_W + η),  loss H·(Y − X)², H = ½/(γ + η/ω_W)
    budget   c = ω_W (w + l) + ω_D d,   d = (y − WL_Y (w + l) − I_Y i)/D_Y
  With perfect information the supply condition is w = γ c + η l.

  Unknowns: k, l, w;  targets: capital and labour demand (firms), labour supply (households).
  The wage enters only through the agents' perceived targets (it cancels out of consumption), so
  it is pinned down by what they perceive: the agents' response must be defined for any target
  path — the smoother on a fitted VARMA state (their estimate of every past shock, the toolbox's expectations) or an MA window,
  not the least-squares map of a fitted VARMA, which responds only to the fitted state's few IRFs.
==============================================================================#

Base.@kwdef struct S6Params
    α::Float64 = 0.33
    φ::Float64 = 0.65
    γ::Float64 = 1.0
    η::Float64 = 1e-5
    β::Float64 = 0.99
    δ::Float64 = 0.025
    ρ::Float64 = 0.9
    σ::Float64 = 0.008
    h::Int = 0
    λf_MW::Float64 = h == 0 ? 6e-5 : 6.2e-5      # firms
    λh_MW::Float64 = h == 0 ? 1e-5 : 3e-5        # households
    T::Int = 400
end
function ratios(p::S6Params)
    I_Y = p.α * p.β * p.δ / (1 - p.β * (1 - p.δ)); WL_Y = p.φ; C_Y = 1 - I_Y; D_Y = 1 - WL_Y - I_Y
    (I_Y = I_Y, WL_Y = WL_Y, C_Y = C_Y, D_Y = D_Y, ω_W = WL_Y / C_Y, ω_D = D_Y / C_Y)
end
Hh(p::S6Params) = 0.5 / (p.γ + p.η / ratios(p).ω_W)

function s6_model(p::S6Params)
    a = productivity(p.ρ, p.σ, p.h, p.T); Ea = expected_lead(a, p.ρ)
    R = ratios(p)
    function blocks(U, expectations)
        k, l, w = U.k, U.l, U.w
        y = a .+ p.α .* lag(k) .+ p.φ .* l
        inv = (k .- (1 - p.δ) .* lag(k)) ./ p.δ
        d = (y .- R.WL_Y .* (w .+ l) .- R.I_Y .* inv) ./ R.D_Y
        c = R.ω_W .* (w .+ l) .+ R.ω_D .* d
        r = p.γ .* (lead(c) .- c)
        X1star = (Ea .- p.φ .* lead(w) .- (1 - p.φ) / (1 - p.β * (1 - p.δ)) .* r) ./ (1 - p.α - p.φ)
        X2star = (a .- w) ./ (1 - p.φ)
        Xh = w .- p.γ .* (R.ω_W .* w .+ R.ω_D .* d)
        (a = a, k = k, l = l, w = w, y = y, i = inv, d = d, c = c, r = r, X1star = X1star, X2star = X2star, Xh = Xh,
         X2 = l .- p.α / (1 - p.φ) .* lag(k))
    end
    function targets(v, expectations)
        hh = expectations[:households]
        labour = if hh isa GivenPath && haskey(expectations, :guess)
            # both agents' actions given (the published tâtonnement): nothing else determines the wage, which follows their
            # update w = w_guess + (labour demand − labour supply), section_6_ge.m line 250 with the budget identity
            v.w .- (apply(expectations[:guess], :w, v.w) .+ v.l .- apply(hh, v.Xh) ./ (p.γ * R.ω_W + p.η))
        else
            (p.γ * R.ω_W + p.η) .* v.l .- apply(hh, v.Xh)
        end
        (v.k .- apply(expectations[:firms], :X1, v.X1star), v.X2 .- apply(expectations[:firms], :X2, v.X2star), labour)
    end
    SequenceModel(shocks = [:a], T = p.T, unknowns = [:k, :l, :w], blocks = blocks, targets = targets)
end

s6_firms(p::S6Params, info = RationalInattention(λ_ours(p.λf_MW)); law) =
    Agent(:firms, info; target = v -> (X1 = v.X1star, X2 = v.X2star), Θ = -2 .* [H1(p), H2(p)], β = 1.0, law = law)
s6_households(p::S6Params, info = RationalInattention(λ_ours(p.λh_MW)); law) =
    Agent(:households, info; target = v -> v.Xh, Θ = -2 * Hh(p), β = 1.0, law = law)
