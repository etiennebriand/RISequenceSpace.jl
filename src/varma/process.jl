"""
    Varma(AR, MA)

    x_t = AR_1 x_{t−1} + … + AR_p x_{t−p} + MA_0 ε_t + … + MA_q ε_{t−q}

`AR` is a vector of p m×m matrices (possibly empty), `MA` a vector of q+1 m×n matrices.
Transfer function `Ψ(z) = (I − Σ AR_j z^j)⁻¹ Σ MA_j z^j`, with z the lag operator.
"""
struct Varma
    AR::Vector{Matrix{Float64}}
    MA::Vector{Matrix{Float64}}
end
Varma(AR::AbstractVector, MA::AbstractVector) = Varma(Matrix{Float64}[Matrix{Float64}(a) for a in AR], Matrix{Float64}[Matrix{Float64}(b) for b in MA])
Base.size(v::Varma) = size(v.MA[1])
Base.size(v::Varma, i::Integer) = size(v.MA[1], i)
orders(v::Varma) = (length(v.AR), length(v.MA) - 1)

"""
    transfer(v, z)

Ψ(z) at a point (m × n, complex if z is) or at a vector of points (m × n × nz).
"""
function transfer(v::Varma, z::Number)
    m, _ = size(v)
    a = Matrix{promote_type(Float64, typeof(z))}(I, m, m)
    for (j, AR) in enumerate(v.AR); a -= AR * z^j; end
    b = sum(MA * z^(j - 1) for (j, MA) in enumerate(v.MA))
    a \ b
end
transfer(v::Varma, z::AbstractVector) = cat((transfer(v, zk) for zk in z)...; dims = 3)

"""
    irf(v::Varma, T) -> m × n × T

Impulse responses `ψ_t` (t = 1 is impact): `ψ_t = Σ_j AR_j ψ_{t−j} + MA_{t−1}`.
"""
function irf(v::Varma, T::Int)
    m, n = size(v); p, q = orders(v)
    ψ = zeros(m, n, T)
    for t in 1:T
        acc = t ≤ q + 1 ? copy(v.MA[t]) : zeros(m, n)
        for j in 1:min(p, t - 1); acc += v.AR[j] * ψ[:, :, t-j]; end
        ψ[:, :, t] = acc
    end
    ψ
end

"""
    stack(v1, v2)

Joint VARMA of two processes driven by the same innovations (variables of v1 on top).
Either may be `nothing`.
"""
function stack(v1::Varma, v2::Varma)
    m1, n = size(v1); m2, n2 = size(v2)
    n == n2 || throw(DimensionMismatch("the two VARMAs have different innovations"))
    (p1, q1), (p2, q2) = orders(v1), orders(v2)
    AR = [[j ≤ p1 ? v1.AR[j] : zeros(m1, m1) zeros(m1, m2); zeros(m2, m1) j ≤ p2 ? v2.AR[j] : zeros(m2, m2)] for j in 1:max(p1, p2)]
    MA = [[j ≤ q1 + 1 ? v1.MA[j] : zeros(m1, n); j ≤ q2 + 1 ? v2.MA[j] : zeros(m2, n)] for j in 1:max(q1, q2)+1]
    Varma(AR, MA)
end
stack(v1::Varma, ::Nothing) = v1
stack(::Nothing, v2::Varma) = v2
