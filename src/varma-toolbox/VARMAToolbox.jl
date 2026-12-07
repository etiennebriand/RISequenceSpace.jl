"""
    VARMAToolbox

Rational (VARMA / state-space) representations of impulse responses:

  * `Varma`, `StateSpace`: representations, z-transforms, impulse responses, realizations;
  * `fit_irf`: approximate a set of impulse responses by a finite state space — an unrestricted
    VARMA(P,Q) (time-domain fit, optionally restricted to real poles).
"""
module VARMAToolbox

using LinearAlgebra

include("varma.jl")
include("state_space.jl")
include("fit.jl")

export Varma, StateSpace, transfer, irf, realization, integrate, stack, nstates
export fit_varma, fit_varma_nodes, fit_irf, has_complex_poles, circle_nodes, real_nodes

end
