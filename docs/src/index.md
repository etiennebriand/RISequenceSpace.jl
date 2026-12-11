# RISequenceSpace.jl

!!! warning "Beta version"
    The package is still under development, and its functions may change.

RISequenceSpace.jl is a Julia package for solving linear dynamic general equilibrium models in which agents are rationally inattentive, using the method developed in [*Solving Dynamic Models with Rational Inattention*](https://etiennebriand.github.io/solving-ri-dsge.pdf).

The model is written in the sequence space. Given what agents pay attention to, the equilibrium is the solution of a single linear system; the package iterates on the agents' attention and solves the equilibrium exactly in between. The same model can be solved under perfect information, exogenous noisy signals or sticky information by changing one argument.

The package also contains a solver for the linear-quadratic-Gaussian rational inattention problem of a single agent, which can be used on its own.

## Installation

The package is not registered yet. To add it, execute the following in the Julia REPL:
```julia
using Pkg; Pkg.add(url = "https://github.com/etiennebriand/RISequenceSpace.jl")
```

## A First Example

Firms set prices and are rationally inattentive. Under perfect information, a firm would set its price to $p_t^* = (1-\alpha)\,q_t + \alpha\,p_t$, where $q_t$ is nominal aggregate demand, $p_t$ is the price level and $\alpha = 0.8$ is the degree of strategic complementarity. The growth rate of nominal demand follows an AR(1) process with persistence $0.5$, and output is $y_t = q_t - p_t$.

The only unknown is the path of the price level, and the only equilibrium condition is that the price level equals the average of the firms' estimates of their target:

```@example first
using RISequenceSpace

T = 100
q = cumsum_path(ar1_path(0.5, 1.0, 1, 1, T))      # nominal demand

blocks(U, expectations)  = (q = q, p = U.p, y = q .- U.p, pstar = 0.2 .* q .+ 0.8 .* U.p)
targets(v, expectations) = (v.p .- apply(expectations[:firms], v.pstar),)

model = SequenceModel(shocks = [:q], T = T, unknowns = [:p], blocks = blocks, targets = targets)
firms = Agent(:firms, RationalInattention(8.0); target = v -> v.pstar)

ge = solve(model, [firms])
ge.converged
```

The amount of information that firms process per period, in bits:

```@example first
ge.bits[:firms]
```

Replacing `RationalInattention(8.0)` by [`PerfectInfo`](@ref)`()` solves the same model under perfect information, in which the price level follows nominal demand one for one:

```@example first
ge_pi = solve(model, [Agent(:firms, PerfectInfo(); target = v -> v.pstar)])
nothing # hide
```

The responses to an innovation in nominal demand are in the `paths` of each solution:

```@example first
using Plots
h = 0:20
lines = (color = [:gray :black], linestyle = [:dash :solid], linewidth = 2)
panels = [plot(h, [getproperty(ge_pi.paths, v)[1, h .+ 1] getproperty(ge.paths, v)[1, h .+ 1]]; lines..., title = name,
               xlabel = "Time", legend = false, framestyle = :box, titlefont = font(10), guidefont = font(9), tickfont = font(8))
          for (v, name) in (:p => "Price Level", :y => "Output")]
key = plot([NaN NaN]; lines..., label = ["Perfect information" "Rational inattention"], framestyle = :none,
           legend = :top, legend_column = -1, legendfont = font(9))                       # legend, below the panels
plot(panels..., key, layout = @layout([grid(1, 2); k{0.1h}]), size = (720, 330), left_margin = 3Plots.mm, bottom_margin = 4Plots.mm)
```

## Contents

```@contents
Pages = ["method.md", "examples/afrouzi_yang_2021.md", "examples/mackowiak_wiederholt_2015.md", "examples/mackowiak_wiederholt_2025.md", "reference.md"]
Depth = 2
```
