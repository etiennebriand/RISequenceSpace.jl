# # Afrouzi and Yang (2021)

# This example solves the general equilibrium model of [Afrouzi and Yang (2021)](http://www.afrouzi.com/dynamic_inattention.pdf), in which price setters are rationally inattentive.

# ## [The Model](@id ay_model)

# All variables are in log-deviations from the non-stochastic steady state. Households have perfect information; firms set prices under rational inattention.
#
# ### Firms
# There is a continuum of firms $\iota \in [0,1]$. Under perfect information, every firm would set the same price, the *target* of firms:
# ```math
# \begin{aligned}
#     p^*_t = p_t + \tfrac{\gamma + \psi}{1 + \psi\theta}\, \tilde{y}_t,
# \end{aligned}
# ```
# where $p_t$ is the price level and $\tilde{y}_t$ is the output gap. Firm $\iota$ sets its price to its best estimate of the target given its information set, $p_{\iota t} = E\left[p^*_t \mid \mathcal{I}_{\iota t}\right]$, which consists of the signals that it has chosen to observe. It chooses these signals by solving the attention problem described in [Method](@ref method), with one action, a loss of $\left(p_{\iota t} - p^*_t\right)^2$ per period, that is, $\Theta = -2$, and a marginal cost of attention $\lambda$ per nat.
#
# The price level is the average price, $p_t = \int_0^1 p_{\iota t}\, d\iota$, and inflation is $\pi_t = p_t - p_{t-1}$.
#
# ### Households
# Households' Euler equation, written in terms of the output gap, is
# ```math
# \begin{aligned}
#     \tilde{y}_t = E_t \tilde{y}_{t+1} - \gamma^{-1}\left(i_t - E_t \pi_{t+1}\right) + E_t y^n_{t+1} - y^n_t,
#     \qquad y^n_t = \tfrac{1+\psi}{\gamma+\psi}\, a_t,
# \end{aligned}
# ```
# where $i_t$ is the nominal interest rate, $y^n_t$ is natural output and output is $y_t = \tilde{y}_t + y^n_t$.
#
# ### Monetary Policy
# The nominal interest rate follows a Taylor rule:
# ```math
# \begin{aligned}
#     i_t = \rho_r\, i_{t-1} + (1-\rho_r)\left(\phi_\pi \pi_t + \phi_{\tilde y}\, \tilde{y}_t + \phi_{\Delta y} \Delta y_t\right) + u_t.
# \end{aligned}
# ```
#
# ### Shocks
# Technology and monetary policy shocks follow
# ```math
# \begin{aligned}
#     a_t = \rho_a a_{t-1} + \sigma_a \varepsilon^a_t, \qquad u_t = \sigma_m \varepsilon^m_t,
# \end{aligned}
# ```
# where the innovations $\varepsilon^a_t$ and $\varepsilon^m_t$ are i.i.d. standard normal.

# ## [The Model in the Sequence Space](@id ay_sequence_space)

# The model is solved for the *sequences* of its variables: their impulse responses to each innovation over $T$ periods. In the package, a sequence is stored as a *path*: a matrix with one row per innovation and one column per horizon.
#
# Two paths are unknown, those of inflation, $\pi$, and of the output gap, $\tilde{y}$. Given these two, every other path follows from the equations above: the price level cumulates inflation, output adds natural output to the output gap, and the interest rate follows from the Taylor rule. Two equilibrium conditions then pin down the unknowns:
#
# 1. the price level equals the average of the firms' estimates of their target, $\boldsymbol{p} = \boldsymbol{\mathcal{E}}\,\boldsymbol{p}^{*}$, where $\boldsymbol{\mathcal{E}}$ is the firms' *expectation matrix*;
# 2. the Euler equation holds at every horizon.
#
# Given the expectation matrix, these conditions are linear in the unknown paths and are solved at once. The expectation matrix itself depends on the equilibrium, since firms choose what to pay attention to given the dynamics of their target. The package iterates on it: solve the equilibrium given the expectation matrix, solve the firms' attention problem given the equilibrium paths, update the expectation matrix, and repeat until the paths stop changing. See [Method](@ref method) for details.

# ## [Parameters](@id ay_parameters)
# Include the package and the ones used for the figures:
using RISequenceSpace
using Printf
using Plots

# The parameters are those of the post-Volcker calibration of Afrouzi and Yang. The standard deviations of the shocks are in percent, so that all responses are in percent.
Base.@kwdef struct param
    β    = 0.99       # time discount
    γ    = 2.5        # inverse of the IES
    ψ    = 2.5        # inverse of Frisch elasticity
    θ    = 10.0       # elasticity of substitution across firms
    ϕ_π  = 2.028      # Taylor rule response to inflation
    ϕ_ỹ  = 0.673 / 4  # Taylor rule response to output gap
    ϕ_dy = 3.122      # Taylor rule response to growth
    ρr   = 0.9457     # interest rate smoothing
    ρa   = 0.85       # persistence of technology shock
    σa   = 1.56       # S.D. of technology shock
    σm   = 0.279      # S.D. of monetary policy shock
    λ    = 1.546      # marginal cost of attention, per nat
    T    = 200        # horizon of the impulse responses
end
nothing #hide

# ## [Writing the Model](@id ay_writing)

# A model is a [`SequenceModel`](@ref). It takes the names of the shocks, the horizon, the names of the unknown paths, and two functions:
# * `blocks(U, expectations)` returns all the paths of the model given the unknown ones, `U`;
# * `targets(v, expectations)` returns the equilibrium conditions, one per unknown path, given all the paths `v`. The conditions hold when they are zero.
#
# The package provides the operations on paths that the equations require: [`lag`](@ref) and [`lead`](@ref) shift a path by one period, [`cumsum_path`](@ref) cumulates it, [`ar_filter`](@ref) applies $x_t = \rho x_{t-1} + u_t$, and [`ar1_path`](@ref) is the response of an AR(1) shock. The firms' expectation matrix is applied to their target with [`apply`](@ref).
function ay_model(p)
    a  = ar1_path(p.ρa, p.σa, 1, 2, p.T)          # technology: shock 1 of 2
    u  = ar1_path(0.0, p.σm, 2, 2, p.T)           # monetary policy: shock 2 of 2
    yn = (1 + p.ψ) / (p.γ + p.ψ) .* a             # natural output

    function blocks(U, expectations)
        π, ỹ  = U.π, U.ỹ
        price = cumsum_path(π)                    # price level
        y     = ỹ .+ yn                           # output
        i     = ar_filter(p.ρr, (1 - p.ρr) .* (p.ϕ_π .* π .+ p.ϕ_ỹ .* ỹ .+ p.ϕ_dy .* (y .- lag(y))) .+ u)   # Taylor rule
        pstar = price .+ (p.γ + p.ψ) / (1 + p.ψ * p.θ) .* ỹ          # target of firms
        (a = a, u = u, π = π, ỹ = ỹ, p = price, y = y, i = i, r = i .- lead(π), pstar = pstar)
    end

    targets(v, expectations) =
        (v.p .- apply(expectations[:firms], v.pstar),                          # pricing
         v.ỹ .- lead(v.ỹ) .+ (1 / p.γ) .* v.r .- lead(yn) .+ yn)              # Euler equation

    SequenceModel(shocks = [:a, :m], T = p.T, unknowns = [:π, :ỹ], blocks = blocks, targets = targets)
end
nothing #hide

# Firms are an [`Agent`](@ref): a name, an information structure, their target, the matrix of their loss and their discount factor. The loss is given by the argument `Θ`, here the number $-2$ since firms have one action and their loss is $(p_{\iota t} - p^*_t)^2$. Under [`RationalInattention`](@ref), the agents choose their signals given the marginal cost of attention, $\lambda$.
firms(p, info = RationalInattention(p.λ)) =
    Agent(:firms, info; target = v -> v.pstar, Θ = -2.0, β = p.β)
nothing #hide

# ## [Solving for the Equilibrium](@id ay_solving)
# [`solve`](@ref) finds the equilibrium. `step` is the weight on the new expectation matrix in each update.
p = param()
m = ay_model(p)
@time ge = solve(m, [firms(p)]; step = 0.5, maxit = 1000);
@printf("rounds: %d, converged: %s, largest equilibrium residual: %.1e", ge.rounds, ge.converged, ge.paths.resid)

# The amount of information that firms process per period, in bits:
ge.bits[:firms]

# ## [Impulse Responses](@id ay_irfs)
# The solution contains the paths of all variables in `ge.paths`. Row 1 of a path is the response to a technology shock and row 2 the response to a monetary policy shock, both of one standard deviation.
H = 20
vars   = [:π => "Inflation", :y => "Output", :ỹ => "Output Gap", :i => "Nominal Rate"]
shocks = ["Technology Shock", "Monetary Policy Shock"]

function plot_irfs(results; colors, styles)
    panels = []
    for (k, shock) in enumerate(shocks), (n, (v, name)) in enumerate(vars)
        pl = plot(title = name, titlefont = font(10), xlabel = "Time", ylabel = n == 1 ? shock : "",
                  guidefont = font(9), tickfont = font(8), xlim = (0, H), framestyle = :box, legend = false)
        for (j, (label, paths)) in enumerate(results)
            plot!(pl, 0:H, getproperty(paths, v)[k, 1:H+1], color = colors[j], linestyle = styles[j], linewidth = 2)
        end
        push!(panels, pl)
    end
    length(results) == 1 &&
        return plot(panels..., layout = (2, 4), size = (1100, 500), left_margin = 4Plots.mm, bottom_margin = 4Plots.mm)
    key = plot(framestyle = :none, legend = :top, legend_column = -1, legendfont = font(9))      # legend, below the panels
    for (j, (label, paths)) in enumerate(results)
        plot!(key, [NaN], label = label, color = colors[j], linestyle = styles[j], linewidth = 2)
    end
    plot(panels..., key, layout = @layout([grid(2, 4); k{0.06h}]), size = (1100, 540),
         left_margin = 4Plots.mm, bottom_margin = 4Plots.mm)
end

plot_irfs(["Rational inattention" => ge.paths]; colors = [:black], styles = [:solid])

# ## [The Role of Inattention](@id ay_attention)
# The information structure of an agent is an argument of the model, so that the same model can be solved under perfect information with [`PerfectInfo`](@ref):
ge_pi = solve(m, [firms(p, PerfectInfo())]);

plot_irfs(["Perfect information" => ge_pi.paths, "Rational inattention" => ge.paths]; colors = [:gray, :black], styles = [:dash, :solid])
