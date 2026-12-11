# # Maćkowiak and Wiederholt (2015)

# This example builds the model of [Maćkowiak and Wiederholt (2015)](https://econpapers.repec.org/RePEc:oup:restud:v:82:y:2015:i:4:p:1502-1532) step by step, from its equations to its impulse responses. Firms set prices, and households choose consumption and set their wage, all under rational inattention; prices and wages are otherwise flexible. The example shows how to write a model with several groups of inattentive agents, a group with several actions, and agents who attend to each shock separately.

# ## [The Model](@id mw_model)

# All variables are in log-deviations from the non-stochastic steady state.
#
# ### Firms
# There is a continuum of firms. Under perfect information, every firm would set the same price, the *target* of firms:
# ```math
# \begin{aligned}
#     p^*_t = p_t + \tfrac{mc_t}{1 + \theta(1-\varphi)/\varphi},
# \end{aligned}
# ```
# where $p_t$ is the price level and $mc_t$ is the real marginal cost. Each firm sets its price to its best estimate of the target given its information, and the price level is the average price.
#
# ### Households
# There is a continuum of households. Each household chooses its consumption and sets the wage of its type of labor. The targets of households, for consumption and for the real wage, are:
# ```math
# \begin{aligned}
#     c^*_t &= E_t c^*_{t+1} - \gamma^{-1}\left(i_t - E_t \pi_{t+1}\right),\\
#     w^*_t &= \tfrac{\gamma c^*_t + \psi n_t + \psi \theta_w w_t}{1 + \theta_w \psi},
# \end{aligned}
# ```
# where $i_t$ is the nominal interest rate, $\pi_t$ is inflation, $n_t$ is hours worked and $w_t$ is the real wage. Each household sets its two actions to its best estimates of the targets given its information; consumption $c_t$ and the real wage $w_t$ are the averages of these actions.
#
# ### Technology, Marginal Cost and Market Clearing
# ```math
# \begin{aligned}
#     y_t &= a_t + \varphi n_t,\\
#     mc_t &= w_t + (1-\varphi) n_t - a_t,\\
#     y_t &= c_t,\\
#     \pi_t &= p_t - p_{t-1}.
# \end{aligned}
# ```
#
# ### Monetary Policy
# The nominal interest rate follows a Taylor rule:
# ```math
# \begin{aligned}
#     i_t = \rho_r\, i_{t-1} + (1-\rho_r)\left(\phi_\pi \pi_t + \phi_{\tilde y} \left(y_t - y^n_t\right)\right) + u_t,
#     \qquad y^n_t = \tfrac{1+\psi}{\varphi\gamma + \psi + 1 - \varphi}\, a_t,
# \end{aligned}
# ```
# where $y^n_t$ is natural output.
#
# ### Shocks
# Technology and monetary policy shocks follow
# ```math
# \begin{aligned}
#     a_t = \rho_a a_{t-1} + \sigma_a \varepsilon^a_t, \qquad u_t = \rho_m u_{t-1} + \sigma_m \varepsilon^m_t,
# \end{aligned}
# ```
# where the innovations $\varepsilon^a_t$ and $\varepsilon^m_t$ are i.i.d. standard normal.

# ## [Step 1: Unknowns and Equilibrium Conditions](@id mw_unknowns)

# The model is solved for the *sequences* of its variables: their impulse responses to each innovation over $T$ periods. In the package, a sequence is stored as a *path*: a matrix with one row per innovation and one column per horizon.
#
# The first step is to choose the *unknown* paths: a set of paths such that, once they are given, every other path follows from the equations of the model, one equation at a time. Here, four paths are unknown, those of output, $y$, inflation, $\pi$, the real wage, $w$, and the households' target for consumption, $c^*$. Given these four:
#
# 1. the price level cumulates inflation;
# 2. hours follow from the production function, and the real marginal cost from hours, the real wage and technology;
# 3. the interest rate follows from the Taylor rule;
# 4. consumption is the average of the households' estimates of their target, $\boldsymbol{c} = \boldsymbol{\mathcal{E}}_h\,\boldsymbol{c}^{*}$, where $\boldsymbol{\mathcal{E}}_h$ is the households' *expectation matrix*;
# 5. the targets for prices and for the real wage follow from their definitions.
#
# The second step is to state one *equilibrium condition* per unknown path, using the equations that have not been used yet:
#
# 1. the price level equals the average of the firms' estimates of their target, $\boldsymbol{p} = \boldsymbol{\mathcal{E}}_f\,\boldsymbol{p}^{*}$;
# 2. the real wage equals the average of the households' estimates of their target, $\boldsymbol{w} = \boldsymbol{\mathcal{E}}_h\,\boldsymbol{w}^{*}$;
# 3. the goods market clears, $\boldsymbol{y} = \boldsymbol{c}$;
# 4. the households' target for consumption satisfies the Euler equation, $c^*_t = c^*_{t+1} - \gamma^{-1}\left(i_t - \pi_{t+1}\right)$.
#
# Given the expectation matrices, these conditions are linear in the unknown paths and are solved at once. See [Method](@ref method) for details.

# ## [Step 2: Parameters](@id mw_parameters)
# Include the package and the ones used for the figures:
using RISequenceSpace
using Printf
using Plots

# The parameters are those of Maćkowiak and Wiederholt, except for the costs of attention, which are half the published values, as in [*Solving Dynamic Models with Rational Inattention*](https://etiennebriand.github.io/solving-ri-dsge.pdf). The standard deviations of the shocks are in percent, so that all responses are in percent.
Base.@kwdef struct param
    β    = 0.99       # time discount
    γ    = 1.0        # inverse of the IES
    ψ    = 0.0        # inverse of Frisch elasticity
    θ    = 4.0        # elasticity of demand
    θw   = 4.0        # elasticity of substitution between labor types
    φ    = 2 / 3      # labor elasticity of output
    ωW   = 1.06       # labor income over consumption, steady state
    ϕ_π  = 1.5        # Taylor rule response to inflation
    ϕ_ỹ  = 0.125      # Taylor rule response to output gap
    ρr   = 0.85       # interest rate smoothing
    ρa   = 0.93       # persistence of technology shock
    σa   = 0.64       # S.D. of technology shock
    ρm   = 0.0        # persistence of monetary policy shock
    σm   = 0.119      # S.D. of monetary policy shock
    λf   = 2.89e-4    # firms' marginal cost of attention, per bit
    λh   = 2.89e-4    # households' marginal cost of attention, per bit
    T    = 250        # horizon of the impulse responses
end
nothing #hide

# ## [Step 3: Writing the Model](@id mw_writing)

# A model is a [`SequenceModel`](@ref). It takes the names of the shocks, the horizon, the names of the unknown paths, and two functions:
# * `blocks(U, expectations)` returns all the paths of the model given the unknown ones, `U`. It follows the five points of Step 1, in the same order;
# * `targets(v, expectations)` returns the equilibrium conditions, one per unknown path, given all the paths `v`. The conditions hold when they are zero.
#
# The package provides the operations on paths that the equations require: [`lead`](@ref) shifts a path by one period, [`cumsum_path`](@ref) cumulates it, [`ar_filter`](@ref) applies $x_t = \rho x_{t-1} + u_t$, and [`ar1_path`](@ref) is the response of an AR(1) shock.
#
# The expectation matrix of a group is applied to a target with [`apply`](@ref). Households have two actions, so the action is named: `apply(expectations[:households], :c, cstar)` is the average estimate of the consumption target.
function mw_model(p)
    a  = ar1_path(p.ρa, p.σa, 1, 2, p.T)                   # technology: shock 1 of 2
    u  = ar1_path(p.ρm, p.σm, 2, 2, p.T)                   # monetary policy: shock 2 of 2
    yn = (1 + p.ψ) / (p.φ * p.γ + p.ψ + 1 - p.φ) .* a      # natural output

    function blocks(U, expectations)
        y, π, w, cstar = U.y, U.π, U.w, U.cstar
        price = cumsum_path(π)                             # 1. price level
        n     = (y .- a) ./ p.φ                            # 2. hours, from the production function
        mc    = w .+ (1 - p.φ) .* n .- a                   #    real marginal cost
        i     = ar_filter(p.ρr, (1 - p.ρr) .* (p.ϕ_π .* π .+ p.ϕ_ỹ .* (y .- yn)) .+ u)   # 3. Taylor rule
        c     = apply(expectations[:households], :c, cstar)                              # 4. consumption
        pstar = price .+ mc ./ (1 + p.θ * (1 - p.φ) / p.φ)                               # 5. target of firms
        wstar = (p.γ .* cstar .+ p.ψ .* n .+ p.ψ * p.θw .* w) ./ (1 + p.θw * p.ψ)        #    target of households, wage
        (a = a, u = u, y = y, π = π, w = w, p = price, n = n, mc = mc, i = i, c = c,
         cstar = cstar, pstar = pstar, wstar = wstar)
    end

    targets(v, expectations) =
        (v.p .- apply(expectations[:firms], v.pstar),                 # pricing
         v.w .- apply(expectations[:households], :w, v.wstar),        # wage setting
         v.y .- v.c,                                                  # goods market
         v.cstar .- lead(v.cstar) .+ (1 / p.γ) .* (v.i .- lead(v.π)))  # Euler equation

    SequenceModel(shocks = [:a, :m], T = p.T, unknowns = [:y, :π, :w, :cstar], blocks = blocks, targets = targets)
end
nothing #hide

# ## [Step 4: Agents](@id mw_agents)

# Each group of inattentive agents is an [`Agent`](@ref): a name, an information structure, a target, the matrix of its loss and a discount factor. The name is the one used in the model, `expectations[:firms]` and `expectations[:households]`.
#
# The loss of a group is given by the argument `Θ`, the matrix that weighs the deviations of the actions from their targets in the attention problem described in [Method](@ref method):
# * firms have one action, their price, and $\Theta = -\theta\left(1 + \theta(1-\varphi)/\varphi\right)$, so that `Θ` is a number;
# * households have two actions, consumption and the wage. Their target is a `NamedTuple` with one path per action, with the names used in `apply`. Their loss has no interaction between the two, $\Theta = -\operatorname{diag}\left(\gamma,\ \theta_w \omega_W\right)$, where $\omega_W$ is the steady-state ratio of labor income to consumption, so that `Θ` is given as the vector of its diagonal. With interactions, `Θ` would be the full matrix.
firms(p, info) =
    Agent(:firms, info; target = v -> v.pstar, Θ = -p.θ * (1 + p.θ * (1 - p.φ) / p.φ), β = p.β)

households(p, info) =
    Agent(:households, info; target = v -> (c = v.cstar, w = v.wstar), Θ = -[p.γ, p.θw * p.ωW], β = p.β)
nothing #hide

# Under [`RationalInattention`](@ref), the agents choose their signals given the marginal cost of attention, $\lambda$, per nat of information. The costs of Maćkowiak and Wiederholt are per bit, for losses measured with responses in logs. Since responses are in percent here, the costs are multiplied by $100^2$, and divided by $\ln 2$ to express them per nat. With `separate = :shocks`, the agents attend to each shock separately, as in Maćkowiak and Wiederholt: their signals about technology are independent of their signals about monetary policy. `method = :fast` selects the fastest of the attention solvers of the package; the solution does not depend on the solver.
attention(λ) = RationalInattention(λ * 100^2 / log(2); separate = :shocks, method = :fast)
nothing #hide

# ## [Step 5: Solving for the Equilibrium](@id mw_solving)
# With several groups of inattentive agents, [`solve_staged`](@ref) solves the model in stages: first with inattentive firms and households with perfect information, then with both groups inattentive, starting from the solution of the first stage. `step` is the weight on the new expectation matrices in each update.
p = param()
m = mw_model(p)
agents = [firms(p, attention(p.λf)), households(p, attention(p.λh))]
@time ge = solve_staged(m, agents; step = 0.5);
@printf("rounds: %s, converged: %s", [s.rounds for s in ge.stages], ge.converged)

# Each equilibrium condition holds at every period. The largest absolute value of each condition, over all periods and both shocks:
conditions = ["pricing", "wage setting", "goods market", "Euler equation"]
[c => maximum(abs, r) for (c, r) in zip(conditions, m.targets(ge.paths, ge.expectations))]

# The amount of information that each group processes per period, in bits:
ge.bits

# ## [Step 6: Impulse Responses](@id mw_irfs)
# The solution contains the paths of all variables in `ge.paths`. Row 1 of a path is the response to a technology shock and row 2 the response to a monetary policy shock, both of one standard deviation. For comparison, the same model is solved under perfect information with [`PerfectInfo`](@ref).
ge_pi = solve(m, [firms(p, PerfectInfo()), households(p, PerfectInfo())])
H = 20
vars   = [:y => "Output", :π => "Inflation", :n => "Hours", :i => "Nominal Rate"]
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
    key = plot(framestyle = :none, xlim = (0, 1), ylim = (0, 1), legend = false)                 # legend, below the panels
    line, gap = 0.035, 0.045                                                                    # length of a line, space between entries
    widths = [line + 0.01 + 0.0068 * length(label) for (label, _) in results]
    x = (1 - sum(widths) - gap * (length(results) - 1)) / 2
    plot!(key, Shape([x - 0.015, 1 - x + 0.015, 1 - x + 0.015, x - 0.015], [0.2, 0.2, 0.8, 0.8]), fillalpha = 0, linecolor = :black, linewidth = 0.5)
    for (j, (label, paths)) in enumerate(results)
        plot!(key, [x, x + line], [0.5, 0.5], color = colors[j], linestyle = styles[j], linewidth = 2)
        annotate!(key, x + line + 0.01, 0.5, text(label, 9, :left, :vcenter))
        x += widths[j] + gap
    end
    plot(panels..., key, layout = @layout([grid(2, 4); k{0.06h}]), size = (1100, 540),
         left_margin = 4Plots.mm, bottom_margin = 4Plots.mm)
end

plot_irfs(["Perfect information" => ge_pi.paths, "Rational inattention" => ge.paths]; colors = [:gray, :black], styles = [:dash, :solid])

# ## [Step 7: A Change in Monetary Policy](@id mw_policy)
# Maćkowiak and Wiederholt study a change in monetary policy: the response of the nominal rate to inflation rises from $\phi_\pi = 1.01$ (the old policy) to $\phi_\pi = 1.5$ (the new policy, the value used above). They find that output growth becomes less volatile, whereas in a New Keynesian model it becomes more volatile, and that the difference comes from the attention of firms. This step reproduces the result and separates the two effects. The model is first solved under the old policy:
p_old = param(ϕ_π = 1.01)
m_old = mw_model(p_old)
@time ge_old = solve_staged(m_old, [firms(p_old, attention(p_old.λf)), households(p_old, attention(p_old.λh))]; step = 0.5);
@printf("rounds: %s, converged: %s", [s.rounds for s in ge_old.stages], ge_old.converged)

# The amount of information that each group processes under this policy, to compare with `ge.bits` in Step 5:
ge_old.bits

# Firms pay about twice as much attention under the old policy as under the new one. When the nominal rate responds little to inflation, the price level moves a lot after a shock, a firm that does not follow it sets a price far from its profit-maximizing price, and information about aggregate conditions is valuable. When the nominal rate responds more to inflation, the price level is more stable and the same information is worth less.
#
# The change in policy therefore has two effects: the effect of the new rule given what agents know, and the effect of the change in what they attend to. The expectation matrices of each group are in `ge_old.expectations`, and [`solve_ge`](@ref) solves a model given expectation matrices. The model under the new policy with the expectations of the old one, a single linear solve, gives the first effect alone:
ge_fixed = solve_ge(m, ge_old.expectations);

# The standard deviations of output growth, inflation and the output gap, conditional on technology shocks, are the following.
sd(x) = sqrt(sum(abs2, x))
gap(v, p) = v.y[1, :] .- (1 + p.ψ) / (p.φ * p.γ + p.ψ + 1 - p.φ) .* v.a[1, :]      # output minus natural output
@printf("%-30s %14s %10s %11s\n", "", "Output growth", "Inflation", "Output gap")
for (name, v, q) in [("Old policy", ge_old.paths, p_old), ("New policy, old expectations", ge_fixed, p), ("New policy", ge.paths, p)]
    @printf("%-30s %14.3f %10.3f %11.3f\n", name, sd(diff([0; v.y[1, :]])), sd(v.π[1, :]), sd(gap(v, q)))
end

# The table shows their result, and that expectations are what delivers it: with the expectations of the old policy, output growth is more volatile under the new policy, as in a New Keynesian model, and it is less volatile only once agents adjust their attention.
#
# The two steps work as follows. After an increase in technology, natural output rises, and output rises by less because inattentive firms lower their prices slowly: the output gap is negative and inflation is negative.
#
# 1. **The new rule, expectations unchanged.** The nominal rate responds more to the fall in inflation, which brings output closer to natural output. The output gap is less volatile, and output, which follows natural output more closely, is more volatile. Inflation is less volatile. These are also the effects of the same change in a New Keynesian model.
# 2. **The change in attention.** With a more stable price level, firms pay less attention to aggregate conditions, and their prices respond less to the technology shock. Output then rises by less after the shock: the output gap is more volatile than under the old policy, and output growth less volatile. Inflation falls further.
#
# The second effect is the larger one for output, so that the change in policy lowers the volatility of both output growth and inflation, as in Maćkowiak and Wiederholt. The same holds after a monetary policy shock: with expectations unchanged, the new rule reduces the response of output to the shock, and the fall in attention makes it larger and more persistent than under the old policy.
#
# In the figure, the solid lines are the two equilibria, in gray under the old policy and in black under the new one, and the dashed line is the new policy with the expectations of the old one.
plot_irfs(["Old policy" => ge_old.paths, "New policy, old expectations" => ge_fixed, "New policy" => ge.paths];
          colors = [:gray, :black, :black], styles = [:solid, :dash, :solid])
