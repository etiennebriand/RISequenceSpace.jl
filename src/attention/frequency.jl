"""
    Grid(N)

Discrete Fourier transform on `N` frequencies, `N` a power of two: the order of the coefficients
after the bit reversal and the roots of unity `exp(−2πik/N)`, `k = 0, …, N/2 − 1`.
"""
struct Grid
    N::Int
    order::Vector{Int}
    roots::Vector{ComplexF64}
end
function Grid(N::Int)
    ispow2(N) || throw(ArgumentError("the number of frequencies must be a power of two (got $N)"))
    order = ones(Int, N); bit = N >> 1; step = 1
    while bit > 0                                                            # the bits of the index, in reverse order
        for i in 0:N-1; (i & step) != 0 && (order[i+1] += bit); end
        bit >>= 1; step <<= 1
    end
    Grid(N, order, [cis(-2π * k / N) for k in 0:N÷2-1])
end

"""
    transform!(x, g::Grid; inverse = false) -> x

Discrete Fourier transform of `x` in place: from the coefficients (lags 0, 1, …, N/2 − 1, then
−N/2, …, −1) to the frequencies `2πk/N`, or back with `inverse = true`.
"""
function transform!(x::Vector{ComplexF64}, g::Grid; inverse::Bool = false)
    N = g.N
    length(x) == N || throw(DimensionMismatch("$(length(x)) points for a grid of $N frequencies"))
    @inbounds for i in 1:N
        j = g.order[i]
        if i < j
            x[i], x[j] = x[j], x[i]
        end
    end
    len = 2
    @inbounds while len ≤ N
        half = len >> 1; stride = N ÷ len
        for k in 0:half-1
            ω = inverse ? conj(g.roots[k*stride+1]) : g.roots[k*stride+1]
            for j in k+1:len:N
                u = x[j]; t = ω * x[j+half]
                x[j] = u + t; x[j+half] = u - t
            end
        end
        len <<= 1
    end
    inverse && (x ./= N)
    x
end

"""
    FrequencySolution

Solution of an attention problem in the frequency domain (`solve_frequency`): the impulse responses
of the actions `x` (actions × T), the expectation matrix `ℰ` (T × T: the response of each action is
ℰ times the response of its target), the weight on each frequency of the grid `weights`, the
information flow `bits` (per period), the multiplier `ψ` on the constraint that the actions do not
respond to future innovations (the unknown of the iteration, on the grid, one column per action),
and the diagnostics of the iteration, `err`, `iter` and `converged`.
"""
struct FrequencySolution
    x::Matrix{Float64}
    ℰ::Matrix{Float64}
    weights::Vector{Float64}
    bits::Float64
    ψ::Matrix{ComplexF64}
    err::Float64
    iter::Int
    converged::Bool
end

"""
    solve_frequency(targets, Θ, λ; grid = 4096, tol = 1e-7, maxit = 200_000, warm = nothing) -> FrequencySolution

Solve the attention problem in the frequency domain (Jurado 2023), for one shock and without
discounting (β = 1).  `targets`: the impulse responses of the targets x* to the shock, actions × T
(a vector for a single action); `Θ`: the matrix of the loss `½ (x − x*)′ Θ (x − x*)` (a number, a
vector for a diagonal matrix, or a matrix); `λ`: the marginal cost of attention, per nat.

The actions cannot respond to future innovations; ψ is the multiplier on this constraint.  The agent
puts the weight `max(1 − λ/(2d), 0)` on each frequency, where `d` is the spectral density of the
targets net of ψ, in the units of the loss.  The iteration adds to ψ the response of the actions to
future innovations at these weights, until the largest update on the grid is below `tol`; `maxit`
caps the number of updates.
`grid`: the number of frequencies, a power of two, at least 2T.  `warm`: a previous
`FrequencySolution` of a nearby problem, used as the starting point.
"""
function solve_frequency(targets::AbstractMatrix, Θ, λ::Real; grid::Int = 4096, tol = 1e-7, maxit = 200_000, warm = nothing)
    na, T = size(targets); N = grid
    N ≥ 2T || throw(ArgumentError("the grid must have at least 2T = $(2T) frequencies (got $N)"))
    λ > 0 || throw(ArgumentError("the marginal cost of attention must be positive"))
    g = Grid(N); half = N ÷ 2; θ = λ / 2
    R = cholesky(Symmetric(-loss_matrix(Θ, na) ./ 2)).U                      # the loss is |R (x − x*)|²
    scaled = R * targets
    a = [transform!(vcat(complex.(scaled[j, :]), zeros(ComplexF64, N - T)), g) for j in 1:na]
    ψ = warm isa FrequencySolution && size(warm.ψ) == (N, na) ? copy(warm.ψ) : zeros(ComplexF64, N, na)
    d = zeros(N); w = zeros(N); c = zeros(ComplexF64, N); err = Inf; iter = 0
    weights!() = (fill!(d, 0.0); for j in 1:na, k in 1:N; d[k] += abs2(a[j][k] - ψ[k, j]); end;
                  for k in 1:N; w[k] = d[k] > θ ? 1 - θ / d[k] : 0.0; end)
    while iter < maxit
        iter += 1; weights!(); err = 0.0
        @inbounds for j in 1:na
            for k in 1:N; c[k] = w[k] * (a[j][k] - ψ[k, j]); end
            transform!(c, g; inverse = true)
            for k in 1:half; c[k] = 0; end                                   # keep the responses to future innovations
            transform!(c, g)
            for k in 1:N; ψ[k, j] += c[k]; err = max(err, abs(c[k])); end
        end
        err < tol && break
    end
    weights!()
    bits = sum(dk > θ ? log(dk / θ) : 0.0 for dk in d) / N / 2 / log(2)
    x = zeros(na, T)
    for j in 1:na
        for k in 1:N; c[k] = w[k] * (a[j][k] - ψ[k, j]); end
        transform!(c, g; inverse = true)
        for t in 1:T; x[j, t] = real(c[t]); end
    end
    FrequencySolution(R \ x, weights_expectation_matrix(w, g, T), copy(w), bits, ψ, err, iter, err < tol)
end
solve_frequency(targets::AbstractVector, Θ, λ::Real; kwargs...) = solve_frequency(reshape(targets, 1, :), Θ, λ; kwargs...)

"""
    weights_expectation_matrix(w, g::Grid, T) -> Matrix

The expectation matrix ℰ = L L′ (T × T) implied by the weights `w` on the frequencies of the grid:
L is the lower-triangular matrix of the coefficients of the causal and invertible factor of `w`.
"""
function weights_expectation_matrix(w::Vector{Float64}, g::Grid, T::Int)
    maximum(w) > 0 || return zeros(T, T)
    N = g.N
    c = transform!(complex.(log.(max.(w, 1e-14))), g; inverse = true)
    c[1] /= 2; c[N÷2+1:end] .= 0
    ℓ = real.(transform!(exp.(transform!(c, g)), g; inverse = true))[1:T]
    L = [t ≥ s ? ℓ[t-s+1] : 0.0 for t in 1:T, s in 1:T]
    L * L'
end
