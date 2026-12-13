# [Method](@id method)

The package implements the method of [*Solving Dynamic Models with Rational Inattention*](https://etiennebriand.github.io/solving-ri-dsge.pdf). This page summarizes it in the notation of the paper and states, for each object, how it appears in the package.

The models are linear dynamic general equilibrium models in which some agents face information frictions. Under rational inattention, what agents pay attention to depends on the equilibrium dynamics of the variables that matter for their decisions, and the equilibrium dynamics depend on what agents pay attention to. The equilibrium is a fixed point of the two.

## Sequence Space

Fluctuations arise from a vector of $n_\varepsilon$ structural innovations $\varepsilon_t$, Gaussian, i.i.d. over time and normalized to unit variance. The equilibrium expresses each endogenous variable as a linear function of current and past innovations:
```math
\begin{aligned}
    x_t = \sum_{\tau=0}^{T-1} \psi^{x}_{\tau}\, \varepsilon_{t-\tau},
\end{aligned}
```
where $\psi^{x}_\tau$ is the response of $x_t$ to the innovations that occurred $\tau$ periods earlier and $T$ is the truncation horizon. Stacking the entries of $\psi^{x}_0, \dots, \psi^{x}_{T-1}$ into one vector gives the *sequence* of $x$, denoted $\boldsymbol{x}$: the impulse responses of $x$ to every innovation at every horizon. Bold symbols denote sequences and the matrices that act on them.

Since each equilibrium condition is linear, the equilibrium is a linear relation between the sequences:
```math
\begin{aligned}
    \mathbf{\Phi}_x\,\boldsymbol{x} + \mathbf{\Phi}_{\varepsilon}\,\boldsymbol{\varepsilon} = \boldsymbol{0},
\end{aligned}
```
where the sequence of innovations $\boldsymbol{\varepsilon}$ sets every innovation to one standard deviation at date $0$ and to zero thereafter.

!!! note "In the package"
    A sequence is stored as a *path*: an $n_\varepsilon \times T$ matrix whose row $k$ is the response to innovation $k$ at horizons $0, \dots, T-1$. The model is not entered as the matrices $\mathbf{\Phi}_x$ and $\mathbf{\Phi}_\varepsilon$: a few paths are declared unknown, a function returns all the other paths given these, and a second function returns the equilibrium conditions that remain. The package builds the linear system from the two functions.

## Expectations

Some of the variables are chosen by inattentive agents. These agents belong to groups indexed by $g$, such as firms or households, and each group is populated by a continuum of agents $\iota \in [0,1]$. Agents in group $g$ share the same optimality conditions, which define the group's *target* $x^*_{gt}$: the action they would take under perfect information, given the aggregate paths. The target is a vector when the group chooses several actions. Each agent sets its action to its best estimate of the target given its information set $\mathcal{I}_{\iota g t}$:
```math
\begin{aligned}
    x_{\iota g t} = E\left[x^*_{gt} \mid \mathcal{I}_{\iota g t}\right].
\end{aligned}
```
Only the average of the actions within each group, $\bar{x}_{gt} := \int_0^1 x_{\iota g t}\, d\iota$, enters the equilibrium conditions.

The information sets consist of Gaussian signals about the current and past state of the economy, with noise that is idiosyncratic across agents. Each agent's estimate of the target is then linear in the innovations and in its signal noise, and the noise integrates to zero over the continuum, so that the sequence of the average action is a linear function of the sequence of the target:
```math
\begin{aligned}
    \bar{\boldsymbol{x}}_g = \boldsymbol{\mathcal{E}}_g\, \boldsymbol{x}^*_g.
\end{aligned}
```
The matrix $\boldsymbol{\mathcal{E}}_g$ is the *expectation matrix* of group $g$. With a single innovation, its row $h$ collects the average estimates held at date $h$: the entry in column $s$ is the average estimate, at date $h$, of an innovation at date $h-s$. With $n_\varepsilon > 1$, the expectation matrix is made of $n_\varepsilon \times n_\varepsilon$ blocks of size $T \times T$, and its off-diagonal blocks measure how much of each innovation agents attribute to the others. Under perfect information, the expectation matrix is the identity. When the group chooses several actions, all of them are based on the same estimates, so the same matrix applies to each component of the target.

Given the expectation matrices, the equilibrium is a single linear system in the sequences, solved at once for the paths of all endogenous variables.

## Attention

The attention problem has the same form for every group, and the group index $g$ is dropped in this section.

### Signals

The state of the economy is the history of innovations, $\xi_t := \left(\varepsilon_t', \dots, \varepsilon_{t-T+1}'\right)'$, and every variable is a linear function of it, with its impulse responses as loadings. For the target:
```math
\begin{aligned}
    x^*_t = \Psi^*\xi_t,
    \qquad
    \Psi^* := \begin{bmatrix} \psi^{x^*}_0 & \cdots & \psi^{x^*}_{T-1} \end{bmatrix}.
\end{aligned}
```
Agents receive noisy signals about the state:
```math
\begin{aligned}
    S_{\iota t} = \Gamma\,\xi_t + \nu_{\iota t},
    \qquad
    \nu_{\iota t} \sim \mathcal{N}(0, \Sigma_{\nu}),
\end{aligned}
```
where the noise is i.i.d., independent of the innovations and idiosyncratic. The signals are either given, in which case $\Gamma$ and $\Sigma_\nu$ are specified, or chosen by the agents, as under rational inattention.

### Dynamic LQG-RI Problem

Under rational inattention, each agent chooses its attention strategy $\{\Gamma, \Sigma_{\nu}\}$ to solve:
```math
\begin{aligned}
    \max_{\{\Gamma,\Sigma_{\nu}\}} \left\{ \sum_{t=0}^\infty \beta^t
    E_{\iota,-1}\left[\frac{1}{2}\left( x_{\iota t} - x^*_{t} \right)' \Theta
    \left(x_{\iota t} - x^*_{t}\right) \right] - \lambda \sum_{t=0}^\infty \beta^t\, I\!\left(\xi_{t} ; S_{\iota t} \mid \mathcal{I}_{\iota, t-1}\right) \right\},
\end{aligned}
```
subject to the law of motion of the state, the signals, the mapping from the state to the target and $x_{\iota t} = E[x^*_{t} \mid \mathcal{I}_{\iota t}]$.

The matrix $\Theta$, negative definite, weighs the losses incurred from the deviations of the actions from their targets. When the problem is microfounded, $\Theta$ is the Hessian of the agent's objective with respect to its actions, evaluated at the non-stochastic steady state. It need not be diagonal: with several actions, its off-diagonal entries are the interactions between the deviations of different actions. The scalar $\lambda > 0$ is the marginal cost of attention, and $I(\xi_t ; S_{\iota t} \mid \mathcal{I}_{\iota, t-1})$ is the mutual information between the state and the signals given past information.

The package solves for the steady state of the problem, in which the attention strategy and the Kalman gain are time-invariant. The attention strategy depends on the equilibrium only through the mapping from the state to the target, $\Psi^*$.

!!! note "In the package"
    The matrix $\Theta$ is the argument `Θ` of [`Agent`](@ref). It is given as a number when the group has one action, as the vector of its diagonal when it is diagonal, and as a full matrix otherwise. The marginal cost of attention $\lambda$ is the argument of [`RationalInattention`](@ref), per nat of information.

### Mapping Signals to Expectation Matrices

Given the signals, the estimate $\hat{\xi}_{\iota t} := E[\xi_t \mid \mathcal{I}_{\iota t}]$ follows from the Kalman filter with steady-state gain $K$. Averaging across the group, the noise integrates to zero, and the average estimate follows:
```math
\begin{aligned}
    \bar{\xi}_t = (I - K\Gamma)F\,\bar{\xi}_{t-1} + K\Gamma\,\xi_t,
\end{aligned}
```
where $F$ shifts the history of innovations by one period. Since the state is the history of innovations, $\bar{\xi}_t$ contains the average estimate of every past innovation. The expectation matrix is obtained by feeding the impulse $\boldsymbol{\varepsilon}$ into this recursion and iterating it for $T$ periods from $\bar{\xi}_{-1} = 0$: the average estimate $\bar{\xi}_h$ gives row $h$ of the expectation matrix. Given the signals, the expectation matrix does not depend on the target.

### Compact States

The history of innovations has $n_\varepsilon T$ coordinates. When a low-order VARMA representation fits the targets closely, the attention problem can instead be solved on its state-space realization, $\zeta_{t+1} = A\zeta_t + B\varepsilon_{t+1}$, which has a handful of coordinates. The estimates of past innovations, and thus the expectation matrix, are then recovered from the projection of the innovations on the surprises in the signals.

!!! note "In the package"
    The state is the argument `law` of [`Agent`](@ref). [`MAWindow`](@ref)`(q)` is the history of the last $q$ innovations; with $q = T$ it is the state $\xi_t$. [`FittedVARMA`](@ref) is the compact state, and the default.

### Frequency Domain

With one shock and $\beta = 1$, the attention problem can also be solved in the frequency domain, as in Jurado (2023), from the impulse responses of the targets and without a state. The solution is the weight $w(\omega) \in [0, 1)$ that the average action puts on the target at each frequency, and the expectation matrix is $\mathcal{E} = LL'$, where $L$ is the lower-triangular matrix with entries $L_{ts} = \ell_{t-s}$ and $\ell$ is the causal and invertible factor of the weights, $|\ell(\omega)|^2 = w(\omega)$.

!!! note "In the package"
    [`RationalInattention`](@ref)`(λ; method = :frequency)` solves the attention problems of a group in the frequency domain; in a model with several shocks, `separate = :shocks` solves one problem per shock. The solver on its own is [`Attention.solve_frequency`](@ref).

## Algorithm

Let $\boldsymbol{\mathcal{E}} := (\boldsymbol{\mathcal{E}}_g)_g$. Given the expectation matrices, the equilibrium is the linear system $\mathbf{\Phi}_x(\boldsymbol{\mathcal{E}})\,\boldsymbol{x} + \mathbf{\Phi}_{\varepsilon}\boldsymbol{\varepsilon} = \boldsymbol{0}$, where $\mathbf{\Phi}_x(\boldsymbol{\mathcal{E}})$ is $\mathbf{\Phi}_x$ with each group's optimality conditions replaced by $\bar{\boldsymbol{x}}_g = \boldsymbol{\mathcal{E}}_g\, \boldsymbol{x}^*_g$. The expectation matrices depend on the equilibrium, $\boldsymbol{\mathcal{E}} = \boldsymbol{\mathcal{E}}(\boldsymbol{x})$, so that an equilibrium is a fixed point:
```math
\begin{aligned}
    \mathbf{\Phi}_x\big(\boldsymbol{\mathcal{E}}(\boldsymbol{x})\big)\,\boldsymbol{x} + \mathbf{\Phi}_{\varepsilon}\boldsymbol{\varepsilon} = \boldsymbol{0}.
\end{aligned}
```
The algorithm iterates on the expectation matrices and solves the equilibrium exactly in between:
1. Start from initial expectation matrices $\boldsymbol{\mathcal{E}}^{(0)}$, and solve $\mathbf{\Phi}_x(\boldsymbol{\mathcal{E}}^{(0)})\boldsymbol{x}^{(0)} + \mathbf{\Phi}_{\varepsilon}\boldsymbol{\varepsilon} = \boldsymbol{0}$.
2. Given $\boldsymbol{x}^{(n)}$, solve each group's attention problem and build its expectation matrix: $\tilde{\boldsymbol{\mathcal{E}}}^{(n+1)} = \boldsymbol{\mathcal{E}}(\boldsymbol{x}^{(n)})$.
3. Damp: $\boldsymbol{\mathcal{E}}^{(n+1)} = (1-\omega)\boldsymbol{\mathcal{E}}^{(n)} + \omega\tilde{\boldsymbol{\mathcal{E}}}^{(n+1)}$, with $\omega > 0$.
4. Solve $\mathbf{\Phi}_x(\boldsymbol{\mathcal{E}}^{(n+1)})\boldsymbol{x}^{(n+1)} + \mathbf{\Phi}_{\varepsilon}\boldsymbol{\varepsilon} = \boldsymbol{0}$, and return to step 2 until convergence.

Convergence is declared when the largest change in the aggregate variables that enter the agents' problems, between the current paths and those implied by the undamped update of the expectation matrices, falls below a tolerance.

!!! note "In the package"
    [`solve`](@ref) runs the algorithm. The step $\omega$ is its argument `step`, and the iteration starts from perfect information, $\boldsymbol{\mathcal{E}}^{(0)} = \boldsymbol{I}$, or from a previous solution given as `start`.

## The Method in the Package

### Models

A model is a [`SequenceModel`](@ref): the names of the innovations, the horizon, the names of the unknown paths, a function that returns all the paths given the unknown ones, and a function that returns the equilibrium conditions. The equations are written with the [operations on paths](@ref ref_paths), such as [`lag`](@ref), [`lead`](@ref) and [`ar_filter`](@ref).

### Agents

A group of agents is an [`Agent`](@ref): a name, an information structure, a target, the matrix of its loss, a discount factor and the state on which its attention problem is solved. In the equations of the model, the expectation matrix of a group is applied to its target with [`apply`](@ref).

### Information

The information structure is an argument of the group, so that the same model can be solved under different assumptions:
* [`RationalInattention`](@ref): the agents choose their signals, given the marginal cost of attention;
* [`NoisySignal`](@ref): the agents observe given signals, with noise of a given variance;
* [`StickyInfo`](@ref): the agents update their information with a given probability each period;
* [`PerfectInfo`](@ref): the agents observe the state.

### Equilibrium

[`solve`](@ref) takes a model and its groups of agents, and returns the equilibrium: the paths of all variables, the expectation matrices, the amount of information that the agents of each group process, and the solution of each attention problem. [`solve_staged`](@ref) solves a model with several inattentive groups in stages, first with a single inattentive group and then with all of them.

### The Attention Problem on Its Own

The solver of the attention problem is the module `Attention`. It takes a problem directly, as [`Attention.RIProblem`](@ref) with the arguments `A`, `B`, `Ψ`, `Θ`, `λ` and `β`, and solves it with [`Attention.solve_ri`](@ref). The solution carries the prior and posterior covariances `Σ₋` and `Σ`, the benefit of information `Ω`, and the signals `Γ`, `Σν` with their gain `K`. [`Attention.solve_frequency`](@ref) solves the problem in the frequency domain, from the impulse responses of the targets. The tools used to fit a VARMA process to a path are in the module `VARMA`, whose state-space realizations are written $\zeta_t = A\zeta_{t-1} + B\varepsilon_t$.

The names in the package are those of the paper throughout. Subscripts and accents are typed in Julia as `Σ\_-`, `Σ\nu`, `ζ\hat` and `\scrE`, each followed by the tab key.

The [Reference](@ref reference) lists every function with its arguments.
