"""
    StateSpace(A, B, H)

    ζ_t = A ζ_{t−1} + B ε_t,      x_t = H ζ_t

`H` defaults to selecting the first rows (the convention of `realization`).
"""
struct StateSpace
    A::Matrix{Float64}
    B::Matrix{Float64}
    H::Matrix{Float64}
end
StateSpace(A, B) = StateSpace(A, B, Matrix{Float64}(I, size(A, 1), size(A, 1)))
nstates(ss::StateSpace) = size(ss.A, 1)

"""
    realization(v::Varma; form = :observer) -> StateSpace

State-space realization of a VARMA(p,q), the variables `x_t` read off the state by H.

* `:observer` — r = max(p, q+1) blocks of m, x in the first (H = [I 0]):
  `ζ1_t = AR_1 ζ1_{t−1} + ζ2_{t−1} + MA_0 ε_t, …, ζr_t = AR_r ζ1_{t−1} + MA_{r−1} ε_t`.
  For q ≥ p the last blocks have no autoregressive part: the transition is singular.
* `:innovations` — the state holds p lags of x and q lags of the innovations,
  `ζ_t = [x_t, …, x_{t−p+1}, ε_t, …, ε_{t−q+1}]`, as in the code of Maćkowiak and Wiederholt:
  `x_t = Σ AR_j x_{t−j} + MA_0 ε_t + Σ MA_j ε_{t−j}`.  Any (p, q), including pure delays (news).
"""
function realization(v::Varma; form = :observer)
    form === :innovations && return innovations_realization(v)
    form === :observer || throw(ArgumentError("form must be :observer or :innovations"))
    m, n = size(v); p, q = orders(v); r = max(p, q + 1)
    AR = vcat((j ≤ p ? v.AR[j] : zeros(m, m) for j in 1:r)...)
    MA = vcat((j ≤ q + 1 ? v.MA[j] : zeros(m, n) for j in 1:r)...)
    A = [AR [I(m * (r - 1)); zeros(m, m * (r - 1))]]
    StateSpace(A, MA, [I(m) zeros(m, m * (r - 1))])
end

function innovations_realization(v::Varma)
    m, n = size(v); p, q = orders(v); p = max(p, 1)
    AR = [j ≤ length(v.AR) ? v.AR[j] : zeros(m, m) for j in 1:p]
    nx, ne = p * m, q * n; ns = nx + ne
    A = zeros(ns, ns); B = zeros(ns, n)
    A[1:m, 1:nx] = hcat(AR...)
    for j in 1:q; A[1:m, nx+(j-1)*n+1:nx+j*n] = v.MA[j+1]; end
    for j in 2:p; A[(j-1)*m+1:j*m, (j-2)*m+1:(j-1)*m] = I(m); end            # x lags
    for j in 2:q; A[nx+(j-1)*n+1:nx+j*n, nx+(j-2)*n+1:nx+(j-1)*n] = I(n); end  # innovation lags
    B[1:m, :] = v.MA[1]
    q > 0 && (B[nx+1:nx+n, :] = I(n))
    StateSpace(A, B, [I(m) zeros(m, ns - m)])
end

"""
    irf(ss::StateSpace, T; states = false) -> (variables or states) × n × T

Impulse responses of the variables `x` (of the state `ζ` if `states`) to each innovation.
"""
function irf(ss::StateSpace, T::Int; states = false)
    n = size(ss.B, 2)
    Z = zeros(nstates(ss), n, T)
    Z[:, :, 1] = ss.B
    for t in 2:T; Z[:, :, t] = ss.A * Z[:, :, t-1]; end
    states && return Z
    X = zeros(size(ss.H, 1), n, T)
    for t in 1:T; X[:, :, t] = ss.H * Z[:, :, t]; end
    X
end

"""
    integrate(ss, idx = all variables) -> StateSpace

State space of the cumulated variables `c_t = c_{t−1} + (H ζ_t)[idx]`: state [c; ζ], variables c.
"""
function integrate(ss::StateSpace, idx = 1:size(ss.H, 1))
    Hi = ss.H[idx, :]; ni, ns = size(Hi, 1), nstates(ss)
    A = [I(ni) Hi*ss.A; zeros(ns, ni) ss.A]
    B = [Hi * ss.B; ss.B]
    StateSpace(A, B, [I(ni) zeros(ni, ns)])
end

"""
    stack(ss1, ss2) -> StateSpace

Two state spaces driven by the same innovations, side by side (variables of ss1 first).
"""
function stack(a::StateSpace, b::StateSpace)
    size(a.B, 2) == size(b.B, 2) || throw(DimensionMismatch("the state spaces have different innovations"))
    na, nb = nstates(a), nstates(b)
    StateSpace([a.A zeros(na, nb); zeros(nb, na) b.A], [a.B; b.B],
               [a.H zeros(size(a.H, 1), nb); zeros(size(b.H, 1), na) b.H])
end
