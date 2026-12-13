"""
    Attention

Steady state of the dynamic linear-quadratic-Gaussian rational inattention problem (Maćkowiak,
Matějka and Wiederholt 2018; Afrouzi and Yang 2021), in the notation of the paper:

    state        ζ_t = A ζ_{t−1} + B ε_t,            ε_t ~ N(0, I)
    target       x*_t = Ψ ζ_t
    signals      S_t = Γ ζ_t + ν_t,                  ν_t ~ N(0, Σν)
    action       x_t = E[x*_t | S_t, S_{t−1}, …] = Ψ ζ̂_t
    objective    max  Σ_t β^t { E[½ (x_t − x*_t)′ Θ (x_t − x*_t)] − λ I(ζ_t; S_t | S_{t−1}, …) }

The agent chooses its signals (Γ, Σν); Θ is negative definite and λ is the marginal cost of
attention, per nat.  The history of innovations ξ_t is the state with A = F, the matrix that shifts
the history by one period, and B = (I, 0, …, 0)′.  The solution is characterized by the prior and
posterior covariances of the state, Σ₋ and Σ, and by the benefit of information Ω, with
Ω0 = −Ψ′ΘΨ/2 the benefit of reducing today's losses.

Algorithms (`solve_ri(prob; method)`), all on the same first-order conditions: the damped iteration
(`:damped`), the same with the Cholesky factor of the prior and the attended eigenpairs only
(`:fast`), the Afrouzi–Yang iteration of DRIPs.jl (`:afrouzi_yang`) and the
Miao–Wu–Young iteration as in their code (`:mwy`).
Pipeline: `RIProblem` → `solve_ri` (the steady state, then the optimal signals and their Kalman
gain) → `ri_irf` (the state and the agent's estimate of it after each shock).  The module also has
tools for forecast errors (`forecast_irf`, `forecast_mae`, `cg_beta`).

`solve_frequency` solves the problem in the frequency domain (Jurado 2023) from the impulse responses
of the targets, for one shock and β = 1.
"""
module Attention

using LinearAlgebra, Statistics
using SparseArrays: sparse

include("problem.jl")
include("riccati.jl")
include("foc.jl")
include("afrouzi_yang.jl")
include("fast_foc.jl")
include("mwy.jl")
include("signal.jl")
include("irf.jl")
include("beliefs.jl")
include("frequency.jl")

export RIProblem, RISolution, Signal
export solve_ri, solve_foc, solve_foc_afrouzi_yang, solve_foc_fast, solve_foc_mwy, optimal_signal
export kalman_riccati, lyapunov, filtered_irf, ri_irf
export augment_state_space, forecast_irf, cg_beta
export forecast_mae, forecast_mae_irf, forecast_mae_cumsum, cross_sectional_covariance
export FrequencySolution, solve_frequency

end
