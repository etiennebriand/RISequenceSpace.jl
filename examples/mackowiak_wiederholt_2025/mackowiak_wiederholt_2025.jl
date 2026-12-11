# # Maćkowiak and Wiederholt (2025)

# This example solves the real business cycle model of [Maćkowiak and Wiederholt (2025)](https://doi.org/10.1257/mac.20220182), in which firms and households are rationally inattentive, for a technology shock and for a news shock about technology.

# ## [The Model](@id mw25_model)

# All variables are in log-deviations from the non-stochastic steady state.
#
# ### Firms
# There is a continuum of firms. Each firm chooses its capital and its labor. The *targets* of firms, for capital and for labor demand, are:
# ```math
# \begin{aligned}
#     k^*_t &= \tfrac{E_t a_{t+1} - \varphi E_t w_{t+1} - \frac{1-\varphi}{1-\beta(1-\delta)}\, r_t}{1 - \alpha - \varphi},\\
#     l^{d*}_t &= \tfrac{a_t - w_t}{1-\varphi},
# \end{aligned}
# ```
# where $a_t$ is technology, $w_t$ is the real wage and $r_t$ is the real interest rate. Each firm sets its two actions to its best estimates of the targets given its information. Capital, $k_t$, is the average of the first action, and $l_t - \frac{\alpha}{1-\varphi}k_{t-1}$ is the average of the second, where $l_t$ is labor.
#
# ### Households
# There is a continuum of households. Each household chooses its labor supply, and its consumption follows from its budget constraint. The target of households is:
# ```math
# \begin{aligned}
#     l^{s*}_t = w_t - \gamma\left(\omega_W w_t + \omega_D d_t\right),
# \end{aligned}
# ```
# where $d_t$ is dividends. Each household sets its action to its best estimate of the target given its information, and $(\gamma\omega_W + \psi)\, l_t$ is the average action.
#
# ### Technology, Budget Constraint and Interest Rate
# ```math
# \begin{aligned}
#     y_t &= a_t + \alpha k_{t-1} + \varphi l_t,\\
#     \mathit{inv}_t &= \tfrac{k_t - (1-\delta)k_{t-1}}{\delta},\\
#     d_t &= \tfrac{y_t - \varphi(w_t + l_t) - I_Y\, \mathit{inv}_t}{D_Y},\\
#     c_t &= \omega_W (w_t + l_t) + \omega_D d_t,\\
#     r_t &= \gamma\left(E_t c_{t+1} - c_t\right),
# \end{aligned}
# ```
# where $y_t$ is output, $\mathit{inv}_t$ is investment and $c_t$ is consumption. The steady-state ratios are $I_Y = \alpha\beta\delta/(1-\beta(1-\delta))$, $D_Y = 1 - \varphi - I_Y$, $\omega_W = \varphi/(1-I_Y)$ and $\omega_D = D_Y/(1-I_Y)$.
#
# ### Shock
# Technology follows
# ```math
# \begin{aligned}
#     a_t = \rho_a a_{t-1} + \sigma_a \varepsilon_{t-h},
# \end{aligned}
# ```
# where the innovation $\varepsilon_t$ is i.i.d. standard normal. The innovation is announced $h$ periods before it changes technology: $h = 0$ is a technology shock and $h > 0$ is a news shock.

# ## [Unknowns and Equilibrium Conditions](@id mw25_unknowns)

# Three paths are unknown, those of capital, $k$, labor, $l$, and the real wage, $w$. Given these three, every other path follows from the equations above, one equation at a time:
#
# 1. output follows from the production function, and investment from the accumulation of capital;
# 2. dividends and consumption follow from their definitions;
# 3. the real interest rate follows from consumption;
# 4. the three targets follow from their definitions.
#
# There is one equilibrium condition per unknown path:
#
# 1. capital equals the average of the firms' estimates of their target, $\boldsymbol{k} = \boldsymbol{\mathcal{E}}_f\,\boldsymbol{k}^{*}$, where $\boldsymbol{\mathcal{E}}_f$ is the firms' *expectation matrix*;
# 2. labor demand: $l_t - \frac{\alpha}{1-\varphi}k_{t-1}$ equals the average of the firms' estimates of $l^{d*}_t$;
# 3. labor supply: $(\gamma\omega_W + \psi)\, l_t$ equals the average of the households' estimates of $l^{s*}_t$.
#
# Given the expectation matrices, these conditions are linear in the unknown paths and are solved at once. See [Method](@ref method) for details.

# ## [Parameters](@id mw25_parameters)
# Include the package and the ones used for the figures:
using RISequenceSpace
using Printf
using Plots

# The parameters are those of Maćkowiak and Wiederholt. The standard deviation of the shock is in percent, so that all responses are in percent.
Base.@kwdef struct param
    β    = 0.99       # time discount
    γ    = 1.0        # inverse of the IES
    ψ    = 1e-5       # inverse of Frisch elasticity
    φ    = 0.65       # labor elasticity of output
    α    = 0.33       # capital elasticity of output
    δ    = 0.025      # depreciation rate
    ρa   = 0.9        # persistence of technology shock
    σa   = 0.8        # S.D. of technology shock
    h    = 0          # periods between the announcement of an innovation and its effect on technology
    λf   = 6e-5       # firms' marginal cost of attention, per bit
    λh   = 1e-5       # households' marginal cost of attention, per bit
    T    = 200        # horizon of the impulse responses
end

function ratios(p)                                 # steady-state ratios
    I_Y = p.α * p.β * p.δ / (1 - p.β * (1 - p.δ))  # investment over output
    D_Y = 1 - p.φ - I_Y                            # dividends over output
    (I_Y = I_Y, D_Y = D_Y, ωW = p.φ / (1 - I_Y), ωD = D_Y / (1 - I_Y))
end
nothing #hide

# ## [Writing the Model](@id mw25_writing)

# A model is a [`SequenceModel`](@ref). It takes the names of the shocks, the horizon, the names of the unknown paths, and two functions:
# * `blocks(U, expectations)` returns all the paths of the model given the unknown ones, `U`. It follows the four points above, in the same order;
# * `targets(v, expectations)` returns the equilibrium conditions, one per unknown path, given all the paths `v`. The conditions hold when they are zero.
#
# In the sequence space, the expectation of a variable one period ahead is its path shifted by one period, [`lead`](@ref), and its value one period before is [`lag`](@ref). The path of technology is that of an AR(1) shock, [`ar1_path`](@ref), which starts $h$ periods after the announcement.
#
# The expectation matrix of a group is applied to a target with [`apply`](@ref). Firms have two actions, so the action is named: `apply(expectations[:firms], :k, kstar)` is the average estimate of the capital target.
function mw_model(p)
    a = hcat(zeros(1, p.h), ar1_path(p.ρa, p.σa, 1, 1, p.T - p.h))     # technology, announced h periods ahead
    R = ratios(p)

    function blocks(U, expectations)
        k, l, w = U.k, U.l, U.w
        y      = a .+ p.α .* lag(k) .+ p.φ .* l                        # 1. output
        inv    = (k .- (1 - p.δ) .* lag(k)) ./ p.δ                     #    investment
        d      = (y .- p.φ .* (w .+ l) .- R.I_Y .* inv) ./ R.D_Y       # 2. dividends
        c      = R.ωW .* (w .+ l) .+ R.ωD .* d                         #    consumption
        r      = p.γ .* (lead(c) .- c)                                 # 3. real interest rate
        kstar  = (lead(a) .- p.φ .* lead(w) .- (1 - p.φ) / (1 - p.β * (1 - p.δ)) .* r) ./ (1 - p.α - p.φ)   # 4. target of firms, capital
        ldstar = (a .- w) ./ (1 - p.φ)                                 #    target of firms, labor demand
        lsstar = w .- p.γ .* (R.ωW .* w .+ R.ωD .* d)                  #    target of households, labor supply
        (a = a, k = k, l = l, w = w, y = y, inv = inv, d = d, c = c, r = r,
         kstar = kstar, ldstar = ldstar, lsstar = lsstar)
    end

    targets(v, expectations) =
        (v.k .- apply(expectations[:firms], :k, v.kstar),                                    # capital
         v.l .- p.α / (1 - p.φ) .* lag(v.k) .- apply(expectations[:firms], :l, v.ldstar),    # labor demand
         (p.γ * R.ωW + p.ψ) .* v.l .- apply(expectations[:households], v.lsstar))            # labor supply

    SequenceModel(shocks = [:a], T = p.T, unknowns = [:k, :l, :w], blocks = blocks, targets = targets)
end
nothing #hide

# ## [Agents](@id mw25_agents)

# Each group of inattentive agents is an [`Agent`](@ref): a name, an information structure, a target, the matrix of its loss and a discount factor. The loss of a group is given by the argument `Θ`, the matrix that weighs the deviations of the actions from their targets in the attention problem described in [Method](@ref method):
# * firms have two actions and no interaction between them, $\Theta = -\operatorname{diag}\left(\beta\alpha\left(1 - \alpha - \tfrac{\alpha\varphi}{1-\varphi}\right),\ \varphi(1-\varphi)\right)$, so that `Θ` is given as the vector of its diagonal;
# * households have one action and $\Theta = -\left(\gamma + \psi/\omega_W\right)^{-1}$, so that `Θ` is a number.
#
# As in Maćkowiak and Wiederholt, the benefit of information is not discounted in the attention problems: `β = 1`.
firms(p, info) =
    Agent(:firms, info; target = v -> (k = v.kstar, l = v.ldstar),
          Θ = -[p.β * p.α * (1 - p.α - p.α * p.φ / (1 - p.φ)), p.φ * (1 - p.φ)], β = 1.0)

households(p, info) =
    Agent(:households, info; target = v -> v.lsstar, Θ = -1 / (p.γ + p.ψ / ratios(p).ωW), β = 1.0)
nothing #hide

# Under [`RationalInattention`](@ref), the agents choose their signals given the marginal cost of attention, $\lambda$, per nat of information. The costs of Maćkowiak and Wiederholt are per bit, for losses measured with responses in logs. Since responses are in percent here, the costs are multiplied by $100^2$, and divided by $\ln 2$ to express them per nat. `method = :fast` selects the fastest of the attention solvers of the package; the solution does not depend on the solver.
attention(λ) = RationalInattention(λ * 100^2 / log(2); method = :fast)
nothing #hide

# ## [Technology Shock](@id mw25_solving)
# With several groups of inattentive agents, [`solve_staged`](@ref) solves the model in stages: first with inattentive firms and households with perfect information, then with both groups inattentive, starting from the solution of the first stage. `step` is the weight on the new expectation matrices in each update.
p = param()
m = mw_model(p)
@time ge = solve_staged(m, [firms(p, attention(p.λf)), households(p, attention(p.λh))]; step = 0.5);
@printf("rounds: %s, converged: %s", [s.rounds for s in ge.stages], ge.converged)

# Each equilibrium condition holds at every period. The largest absolute value of each condition, over all periods:
conditions = ["capital", "labor demand", "labor supply"]
[c => maximum(abs, r) for (c, r) in zip(conditions, m.targets(ge.paths, ge.expectations))]

# The amount of information that each group processes per period, in bits:
ge.bits

# ## [News Shock](@id mw25_news)
# The innovation is now announced two periods before it changes technology, at the costs of attention that Maćkowiak and Wiederholt use in this case. The model is solved in the same way, with a smaller step.
p_news = param(h = 2, λf = 6.2e-5, λh = 3e-5)
m_news = mw_model(p_news)
@time ge_news = solve_staged(m_news, [firms(p_news, attention(p_news.λf)), households(p_news, attention(p_news.λh))]; step = 0.2);
@printf("rounds: %s, converged: %s", [s.rounds for s in ge_news.stages], ge_news.converged)
#-
[c => maximum(abs, r) for (c, r) in zip(conditions, m_news.targets(ge_news.paths, ge_news.expectations))]
#-
ge_news.bits

# ## [Impulse Responses](@id mw25_irfs)
# The solution contains the paths of all variables in `ge.paths`, the responses to an innovation of one standard deviation. For comparison, the same models are solved under perfect information with [`PerfectInfo`](@ref).
ge_pi      = solve(m, [firms(p, PerfectInfo()), households(p, PerfectInfo())])
ge_news_pi = solve(m_news, [firms(p_news, PerfectInfo()), households(p_news, PerfectInfo())])
H = 20
vars = [:y => "Output", :c => "Consumption", :inv => "Investment", :l => "Labor"]
rows = ["Technology Shock" => ["Perfect information" => ge_pi.paths, "Rational inattention" => ge.paths],
        "News Shock"       => ["Perfect information" => ge_news_pi.paths, "Rational inattention" => ge_news.paths]]

function plot_irfs(rows; colors, styles)
    panels = []
    for (shock, results) in rows, (n, (v, name)) in enumerate(vars)
        pl = plot(title = name, titlefont = font(10), xlabel = "Time", ylabel = n == 1 ? shock : "",
                  guidefont = font(9), tickfont = font(8), xlim = (0, H), framestyle = :box, legend = false)
        for (j, (label, paths)) in enumerate(results)
            plot!(pl, 0:H, getproperty(paths, v)[1, 1:H+1], color = colors[j], linestyle = styles[j], linewidth = 2)
        end
        push!(panels, pl)
    end
    key = plot(framestyle = :none, legend = :top, legend_column = -1, legendfont = font(9))      # legend, below the panels
    for (j, (label, paths)) in enumerate(rows[1][2])
        plot!(key, [NaN], label = label, color = colors[j], linestyle = styles[j], linewidth = 2)
    end
    plot(panels..., key, layout = @layout([grid(2, 4); k{0.06h}]), size = (1100, 540),
         left_margin = 4Plots.mm, bottom_margin = 4Plots.mm)
end

plot_irfs(rows; colors = [:gray, :black], styles = [:dash, :solid])
