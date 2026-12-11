"""
    filtered_irf(A, B, Γ, K, T; Σν = nothing) -> (ζ, ζ̂)

Impulse responses of the state `ζ` and of its steady-state Kalman estimate
(`ζ̂_t = A ζ̂_{t−1} + KΓ (ζ_t − A ζ̂_{t−1})`).  Columns 1:nε are the innovations (`ζ_1 = B ε`, one
unit innovation at a time); if the noise covariance `Σν` is given, columns nε+1:nε+r are the noise in
the signals (no movement in the state, an innovation `K·chol(Σν)` in the estimate at t = 1).  Arrays
are n × shocks × T.
"""
function filtered_irf(A, B, Γ, K, T::Int; Σν = nothing)
    n, nε = size(B)
    nν = Σν === nothing ? 0 : size(Σν, 1)
    KΓ = K * Γ
    ζ = zeros(n, nε + nν, T); ζ̂ = zeros(n, nε + nν, T)
    for k in 1:nε
        ζ[:, k, 1] = B[:, k]
        ζ̂[:, k, 1] = KΓ * ζ[:, k, 1]
    end
    if nν > 0
        Kν = K * cholesky(Symmetric(Σν)).L
        for k in 1:nν; ζ̂[:, nε + k, 1] = Kν[:, k]; end
    end
    for k in 1:nε + nν, t in 2:T
        ζ[:, k, t] = A * ζ[:, k, t-1]
        prior = A * ζ̂[:, k, t-1]
        ζ̂[:, k, t] = prior + KΓ * (ζ[:, k, t] - prior)
    end
    ζ, ζ̂
end

"""
    ri_irf(sol; T = 40, noise = true) -> (ζ, ζ̂, x)

Impulse responses of the state `ζ`, of the agent's estimate `ζ̂` and of its action `x = Ψ ζ̂`, to the
innovations and (if `noise`) to the noise in the signals.
"""
function ri_irf(sol::RISolution; T = 40, noise = true)
    p, s = sol.problem, sol.signal
    ζ, ζ̂ = filtered_irf(p.A, p.B, s.Γ, s.K, T; Σν = noise && size(s) > 0 ? s.Σν : nothing)
    x = zeros(size(p.Ψ, 1), size(ζ, 2), T)
    for k in axes(ζ, 2), t in 1:T; x[:, k, t] = p.Ψ * ζ̂[:, k, t]; end
    (ζ = ζ, ζ̂ = ζ̂, x = x)
end
