# RISequenceSpace.jl

**This is a beta version.** The package is still under development, and its functions may change.

A Julia package for solving linear dynamic general equilibrium models in which agents are rationally inattentive, using the method developed in [*Solving Dynamic Models with Rational Inattention*](https://etiennebriand.github.io/solving-ri-dsge.pdf).

The model is written in the sequence space. Given what agents pay attention to, the equilibrium is the solution of one linear system; the package iterates on the agents' attention. The same model can be solved under perfect information, exogenous noisy signals or sticky information by changing one argument.

## Installation

The package is not registered yet. In the Julia REPL:

```julia
using Pkg; Pkg.add(url = "https://github.com/etiennebriand/RISequenceSpace.jl")
```

## A first example

Firms set prices and are rationally inattentive to nominal demand:

```julia
using RISequenceSpace

T = 100
q = cumsum_path(ar1_path(0.5, 1.0, 1, 1, T))      # nominal demand

blocks(U, expectations)  = (q = q, p = U.p, y = q .- U.p, pstar = 0.2 .* q .+ 0.8 .* U.p)
targets(v, expectations) = (v.p .- apply(expectations[:firms], v.pstar),)

model = SequenceModel(shocks = [:q], T = T, unknowns = [:p], blocks = blocks, targets = targets)
firms = Agent(:firms, RationalInattention(8.0); target = v -> v.pstar)

ge = solve(model, [firms])
ge.paths.y            # response of output
ge.bits[:firms]       # information processed by firms, bits per period
```

## Examples

Each example is a folder of `examples` with a script and a Jupyter notebook.

| Example | Folder |
|:--|:--|
| Afrouzi and Yang (2021) | `examples/afrouzi_yang_2021` |
| Maćkowiak and Wiederholt (2015), step by step | `examples/mackowiak_wiederholt_2015` |
| Maćkowiak and Wiederholt (2025), with a news shock | `examples/mackowiak_wiederholt_2025` |

## Documentation

The documentation is at <https://etiennebriand.github.io/RISequenceSpace.jl>: the method, the examples and the reference of every function. Its sources are in `docs`. To build it on your machine, from the root of the package:

```
julia --project=docs docs/literate.jl       # runs the examples and writes their pages
julia --project=docs docs/make.jl --local   # builds the site in docs/build
```

## Tests

```
julia --project=. -e 'using Pkg; Pkg.test()'
```
