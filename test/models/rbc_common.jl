#==============================================================================
  Maćkowiak and Wiederholt, "Rational Inattention and the Business Cycle Effects of Productivity
  and News Shocks" — shared pieces of the replication.

  Units.  Paths are in percent (MW's σ × 100), so the loss, and with it the cost of information,
  scales by 100²; MW's cost is per bit, ours per nat:  λ = λ_MW · 100² / ln 2.  MW solve the
  steady-state attention problem without discounting the benefit of information: β = 1 in every
  RI problem.  One shock: productivity, an AR(1) that hits h periods after the news (h = 0: no news).
==============================================================================#
using RISequenceSpace

"Our marginal cost of information (per nat, percent units) from MW's (per bit, MW units)."
λ_ours(λ_MW::Real) = λ_MW * 100^2 / log(2)

"Productivity path (1 × T, percent): zero for h periods, then 100σρ^(t−1−h)."
productivity(ρ, σ, h, T) = reshape([t ≤ h ? 0.0 : 100σ * ρ^(t - 1 - h) for t in 1:T], 1, :)

"E_t a_{t+1} along the path, without truncation at T."
expected_lead(a, ρ) = hcat(a[:, 2:end], ρ .* a[:, end:end])
