```@meta
CurrentModule = RISequenceSpace
```

# [Reference](@id reference)

## [Models](@id ref_models)

```@docs
SequenceModel
```

### [Operations on Paths](@id ref_paths)

```@docs
lead
lag
cumsum_path
tailsum
ar_filter
ar1_path
```

## [Agents and Information](@id ref_agents)

```@docs
Agent
RationalInattention
PerfectInfo
NoisySignal
StickyInfo
```

## [State of the Attention Problem](@id ref_states)

```@docs
FittedVARMA
MAWindow
Idiosyncratic
```

## [Equilibrium](@id ref_equilibrium)

```@docs
solve
solve_staged
solve_pe
solve_ge
step_guide
```

## [Expectation Matrices](@id ref_expectations)

```@docs
apply
ExpectationMatrix
PerfectExpectations
StickyExpectations
GivenPath
smoother_matrix
```

## [The Attention Problem: RIToolbox](@id ref_ritoolbox)

```@autodocs
Modules = [RISequenceSpace.RIToolbox]
Private = false
```

## [VARMA Representations: VARMAToolbox](@id ref_varmatoolbox)

```@autodocs
Modules = [RISequenceSpace.VARMAToolbox]
Private = false
```
