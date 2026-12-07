"""
    Signal(Γ, Σν, K)

Signals `S_t = Γ ζ_t + ν_t`, `ν_t ~ N(0, Σν)` (Γ is r × n), with steady-state Kalman gain `K` (n × r).
`r = 0` (empty Γ) means that the agent acquires no information.
"""
struct Signal
    Γ::Matrix{Float64}
    Σν::Matrix{Float64}
    K::Matrix{Float64}
end
Base.size(s::Signal) = size(s.Γ, 1)
no_signal(n) = Signal(zeros(0, n), zeros(0, 0), zeros(n, 0))

"""
    loss_matrix(Θ, na) -> Matrix

The matrix Θ of the loss `½ (x − x*)′ Θ (x − x*)` over `na` actions, from a number (Θ times the
identity), a vector (a diagonal Θ) or a matrix.  Θ must be negative definite.
"""
function loss_matrix(Θ::Real, na::Int)
    Θ < 0 || throw(ArgumentError("Θ must be negative: the loss is ½ (x − x*)′ Θ (x − x*) (got Θ = $Θ)"))
    Matrix(Float64(Θ) * I, na, na)
end
function loss_matrix(Θ::AbstractVector, na::Int)
    length(Θ) == na || throw(DimensionMismatch("Θ has $(length(Θ)) entries for $na actions"))
    all(<(0), Θ) || throw(ArgumentError("the entries of a diagonal Θ must be negative: the loss is ½ (x − x*)′ Θ (x − x*)"))
    Matrix(Diagonal(Float64.(Θ)))
end
function loss_matrix(Θ::AbstractMatrix, na::Int)
    size(Θ) == (na, na) || throw(DimensionMismatch("Θ is $(size(Θ)) for $na actions"))
    isposdef(Symmetric(-(Θ + Θ') / 2)) || throw(ArgumentError("Θ must be negative definite: the loss is ½ (x − x*)′ Θ (x − x*)"))
    Matrix{Float64}(Θ)
end

"""
    RIProblem(; λ, β, A, B, Ψ, Θ, warm = nothing)

Primitives of the steady-state LQG rational-inattention problem (see `RIToolbox`): the state
`ζ_t = A ζ_{t−1} + B ε_t`, the target `x*_t = Ψ ζ_t` (`Ψ` is na × n, the matrix `Ψ*` of the paper; a
vector for a single action), the matrix `Θ` of the loss `½ (x − x*)′ Θ (x − x*)` (negative definite: a
number, a vector for a diagonal matrix, or a matrix), the marginal cost of attention `λ` (per nat) and
the discount factor `β`.  The benefit of reducing today's losses, `Ω0 = −Ψ′ΘΨ/2`, and `BB = BB′` are
stored with them.  `warm` is a previous `RISolution` of a nearby problem of the same dimension, used
as the starting point of the iteration (and of the Riccati iteration for the gain, with
`gain = :riccati`).
"""
struct RIProblem
    λ::Float64
    β::Float64
    A::Matrix{Float64}
    B::Matrix{Float64}
    BB::Matrix{Float64}
    Ψ::Matrix{Float64}
    Θ::Matrix{Float64}
    Ω0::Matrix{Float64}
    Ωinit::Matrix{Float64}
    Σ₋init::Matrix{Float64}
    Kinit::Union{Nothing,Matrix{Float64}}
end

function RIProblem(; λ, β, A, B, Ψ, Θ, warm = nothing)
    A = Matrix{Float64}(A); B = Matrix{Float64}(B); BB = B * B'
    Ψ = Ψ isa AbstractVector ? reshape(Float64.(Ψ), 1, :) : Matrix{Float64}(Ψ)
    n = size(A, 1)
    size(Ψ, 2) == n || throw(DimensionMismatch("Ψ has $(size(Ψ, 2)) columns for a state of $n coordinates"))
    Θ = loss_matrix(Θ, size(Ψ, 1))
    Ψt = Matrix(Ψ')
    Ω0 = Ψt * (0.0 .- Θ ./ 2) * Ψt'                    # −Ψ′ΘΨ/2 (written so that the zeros of Θ stay +0.0)
    usable = warm !== nothing && size(warm.Ω, 1) == n
    Ωinit  = usable ? warm.Ω : Ω0
    Σ₋init = usable ? warm.Σ₋ : A * A' + BB
    Kinit  = usable && size(warm.signal) > 0 ? warm.signal.K : nothing
    RIProblem(λ, β, A, B, BB, Ψ, Θ, Ω0, Ωinit, Σ₋init, Kinit)
end

"The same problem at another marginal cost of attention."
with_cost(p::RIProblem, λ) = RIProblem(λ, p.β, p.A, p.B, p.BB, p.Ψ, p.Θ, p.Ω0, p.Ωinit, p.Σ₋init, p.Kinit)

"""
    RISolution

Steady state of an `RIProblem`: posterior covariance `Σ`, prior covariance `Σ₋ = AΣA′ + BB′`, benefit
of information `Ω`, multiplier `Λ` on the no-forgetting constraint, information flow `bits` (per
period), the optimal `signal`, and the diagnostics of the iteration, `err`, `iter` and `converged`.
"""
struct RISolution
    problem::RIProblem
    Σ::Matrix{Float64}
    Σ₋::Matrix{Float64}
    Ω::Matrix{Float64}
    Λ::Matrix{Float64}
    bits::Float64
    signal::Signal
    err::Float64
    iter::Int
    converged::Bool
end
