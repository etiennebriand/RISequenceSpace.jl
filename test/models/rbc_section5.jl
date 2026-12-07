#==============================================================================
  Section 5 (MW section_5.m, section_5_ge_1.m, section_5_ge_2.m): firms choose capital and labour
  under rational inattention; households have perfect information.  As in MW the labour action is
  transformed so that the Hessian is diagonal:  X1 = k,  X2 = l − α/(1−φ) k_{t−1}.

    X1*_t = 1/(1−α−φ) (E_t a_{t+1} − φ w_{t+1} − (1−φ)/(1 − β(1−δ)) r_t)
    X2*_t = 1/(1−φ) (a_t − w_t)
    Hessian diag(H1, H2),  H1 = ½ β α (1 − α − αφ/(1−φ)),  H2 = ½ φ(1−φ)
    w = γ c,  r = γ (c_{t+1} − c_t),  y = a + α k_{t−1} + φ l,  i = (k − (1−δ) k_{t−1})/δ,
    c = (y − I_Y i)/C_Y,  I_Y = αβδ/(1 − β(1−δ)),  C_Y = 1 − I_Y

  Unknowns: k, l;  targets: k = firms' expectation of X1*,  l − α/(1−φ) k_{t−1} = firms' expectation of X2*.
  MW's cost of information: 6e-5 (h = 0), 6.2e-5 (h = 2), 22e-5 (h = 4).
==============================================================================#

Base.@kwdef struct S5Params
    α::Float64 = 0.33
    φ::Float64 = 0.65
    γ::Float64 = 1.0
    β::Float64 = 0.99
    δ::Float64 = 0.025
    ρ::Float64 = 0.9
    σ::Float64 = 0.008
    h::Int = 0
    λ_MW::Float64 = h == 0 ? 6e-5 : h == 2 ? 6.2e-5 : 22e-5
    T::Int = 400
end
H1(p) = 0.5 * p.β * p.α * (1 - p.α - p.α * p.φ / (1 - p.φ))
H2(p) = 0.5 * p.φ * (1 - p.φ)

function s5_model(p::S5Params)
    a = productivity(p.ρ, p.σ, p.h, p.T); Ea = expected_lead(a, p.ρ)
    I_Y = p.α * p.β * p.δ / (1 - p.β * (1 - p.δ)); C_Y = 1 - I_Y
    function blocks(U, expectations)
        k, l = U.k, U.l
        y = a .+ p.α .* lag(k) .+ p.φ .* l
        inv = (k .- (1 - p.δ) .* lag(k)) ./ p.δ
        c = (y .- I_Y .* inv) ./ C_Y
        r = p.γ .* (lead(c) .- c); w = p.γ .* c
        X1star = (Ea .- p.φ .* lead(w) .- (1 - p.φ) / (1 - p.β * (1 - p.δ)) .* r) ./ (1 - p.α - p.φ)
        X2star = (a .- w) ./ (1 - p.φ)
        (a = a, k = k, l = l, y = y, i = inv, c = c, r = r, w = w, X1star = X1star, X2star = X2star,
         X2 = l .- p.α / (1 - p.φ) .* lag(k))
    end
    targets(v, expectations) = (v.k .- apply(expectations[:firms], :X1, v.X1star), v.X2 .- apply(expectations[:firms], :X2, v.X2star))
    SequenceModel(shocks = [:a], T = p.T, unknowns = [:k, :l], blocks = blocks, targets = targets)
end

s5_firms(p::S5Params, info = RationalInattention(λ_ours(p.λ_MW)); law) =
    Agent(:firms, info; target = v -> (X1 = v.X1star, X2 = v.X2star), Θ = -2 .* [H1(p), H2(p)], β = 1.0, law = law)
