"""
    RISequenceSpace

Linear dynamic general equilibrium models with rationally inattentive agents (or given noisy
signals, or sticky information) solved in the sequence space.  Given the agents' signals, the
equilibrium is one linear solve for the unknown paths; the only remaining fixed point is on the
agents' signals.  Documentation: the `docs` folder of the package.

Submodules: `RIToolbox` (the linear-quadratic-Gaussian rational inattention problem) and
`VARMAToolbox` (VARMA representations and their state-space realizations).
"""
module RISequenceSpace

using LinearAlgebra, Printf

include("ri-toolbox/RIToolbox.jl")
include("varma-toolbox/VARMAToolbox.jl")
using .RIToolbox, .VARMAToolbox
import .RIToolbox: loss_matrix
import .VARMAToolbox: stack                      # explicit: Julia ≥ 1.9 has Base.stack, which makes the name ambiguous otherwise

include("sequence-space/paths.jl")
include("sequence-space/states.jl")
include("sequence-space/agents.jl")
include("sequence-space/equilibrium.jl")

export RIToolbox, VARMAToolbox
# paths
export lead, lag, cumsum_path, tailsum, ar_filter, ar1_path
# the agent's state and laws of motion
export LawOfMotion, StateBasis, MAWindow, FittedVARMA, Idiosyncratic, AgentState, loading, target_loading, represented
# expectation matrices (an agent's block in the DAG); the abstract type, the per-shock and per-action pieces built by
# `separate`, and the lower-level builders (agent_expectations, ri_expectations, signal_expectations) are internal
export ExpectationMatrix, PerfectExpectations, StickyExpectations, GivenPath, apply, expectation_matrix
# information and agents
export Information, PerfectInfo, RationalInattention, NoisySignal, StickyInfo, Agent
# equilibrium
export SequenceModel, solve_ge, solve, solve_staged, solve_pe, step_guide, smoother_matrix

end
