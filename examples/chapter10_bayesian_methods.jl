# =============================================================================
# Chapter 10: Bayesian Methods for Genomic Prediction
# =============================================================================
#
# This example demonstrates Bayesian alphabet methods (BayesA, BayesB, BayesC,
# BayesCπ, BayesR) for genomic prediction using MCMC.
#
# Reference: Mrode & Pocrnic (2024), Chapter 10
#            Meuwissen et al. (2001), Genetics
# =============================================================================

using GeneticMeritModels
using LinearAlgebra
using Printf
using Statistics
using Random

Random.seed!(12345)  # For reproducibility

println("=" ^ 70)
println("Chapter 10: Bayesian Methods for Genomic Prediction")
println("=" ^ 70)

# -----------------------------------------------------------------------------
# Simulated Data
# -----------------------------------------------------------------------------

println("\n--- Simulating Data ---\n")

# Simulate genotype data: 50 animals, 100 SNPs
n_animals = 50
n_snps = 100

# Generate genotypes (0, 1, 2)
M = zeros(n_animals, n_snps)
for j in 1:n_snps
    p = rand() * 0.4 + 0.1  # MAF between 0.1 and 0.5
    for i in 1:n_animals
        M[i, j] = sum(rand(2) .< p)
    end
end

# True SNP effects (most are zero, few are large)
true_g = zeros(n_snps)
causal_snps = [5, 23, 47, 68, 91]  # 5 causal SNPs
for j in causal_snps
    true_g[j] = randn() * 2.0
end

# Generate phenotypes
μ_true = 100.0
σ²_e_true = 20.0
true_breeding_values = M * true_g
y = μ_true .+ true_breeding_values .+ sqrt(σ²_e_true) .* randn(n_animals)

println("Simulation parameters:")
println("  Animals: $n_animals")
println("  SNPs: $n_snps")
println("  Causal SNPs: $causal_snps")
println("  True μ: $μ_true")
println("  True σ²_e: $σ²_e_true")
println("  True genetic variance: $(round(var(true_breeding_values), digits=2))")

# -----------------------------------------------------------------------------
# Example 10.1: BayesA
# -----------------------------------------------------------------------------

println("\n--- Example 10.1: BayesA ---\n")

println("BayesA: Each SNP has its own variance, σ²_gj ~ Inv-χ²(ν, S)")
println("This gives Student-t distributed effects (heavy tails).")

# BayesA model
bayes_a = BayesA(ν=4.0, prior_var=var(y)/n_snps)

# MCMC options (shorter chain for demo)
options = BayesMCMCOptions(
    n_iterations = 5000,
    burnin = 1000,
    thin = 5,
    verbose = false
)

println("\nRunning BayesA MCMC ($(options.n_iterations) iterations)...")
@time result_a = fit_bayes(bayes_a, y, M, options=options)

println("\nResults:")
@printf("  Posterior mean σ²_e: %.4f (true: %.4f)\n",
        result_a.residual_variance, σ²_e_true)
@printf("  Total genetic variance: %.4f (true: %.4f)\n",
        result_a.genetic_variance, var(true_breeding_values))

# Compare estimated vs true effects for causal SNPs
println("\nCausal SNP effects (true vs estimated):")
println("SNP │   True   │ Estimated │ Variance")
println("────┼──────────┼───────────┼─────────")
for j in causal_snps
    @printf(" %2d │ %8.4f │ %9.4f │ %.6f\n",
            j, true_g[j], result_a.snp_effects[j], result_a.snp_variances[j])
end

# Prediction accuracy
cor_a = cor(result_a.gebv, true_breeding_values)
@printf("\nPrediction accuracy (cor with true BV): %.4f\n", cor_a)

# -----------------------------------------------------------------------------
# Example 10.2: BayesB
# -----------------------------------------------------------------------------

println("\n--- Example 10.2: BayesB ---\n")

println("BayesB: Mixture model with probability π that SNP effect is zero.")
println("Allows for variable selection.")

bayes_b = BayesB(π=0.95, ν=4.0, prior_var=var(y)/n_snps)

println("\nRunning BayesB MCMC...")
@time result_b = fit_bayes(bayes_b, y, M, options=options)

println("\nResults:")
@printf("  Number of SNPs with PIP > 0.5: %d\n", sum(result_b.pip .> 0.5))
@printf("  Residual variance: %.4f\n", result_b.residual_variance)

# Top SNPs by PIP
top_by_pip = sortperm(result_b.pip, rev=true)[1:10]
println("\nTop 10 SNPs by posterior inclusion probability:")
println("SNP │   PIP   │  Effect  │ True Effect")
println("────┼─────────┼──────────┼────────────")
for j in top_by_pip
    true_eff = j in causal_snps ? true_g[j] : 0.0
    @printf(" %2d │  %.4f │ %8.4f │ %10.4f\n",
            j, result_b.pip[j], result_b.snp_effects[j], true_eff)
end

# Detection of causal SNPs
println("\nCausal SNP detection:")
for j in causal_snps
    detected = result_b.pip[j] > 0.5 ? "DETECTED" : "missed"
    @printf("  SNP %2d: PIP = %.4f (%s)\n", j, result_b.pip[j], detected)
end

cor_b = cor(result_b.gebv, true_breeding_values)
@printf("\nPrediction accuracy: %.4f\n", cor_b)

# -----------------------------------------------------------------------------
# Example 10.3: BayesC
# -----------------------------------------------------------------------------

println("\n--- Example 10.3: BayesC ---\n")

println("BayesC: Like BayesB but all non-zero SNPs share a common variance.")
println("Simpler than BayesB, often similar predictive accuracy.")

bayes_c = BayesC(0.95)

println("\nRunning BayesC MCMC...")
@time result_c = fit_bayes(bayes_c, y, M, options=options)

println("\nResults:")
@printf("  SNPs with PIP > 0.5: %d\n", sum(result_c.pip .> 0.5))
@printf("  Common SNP variance: %.6f\n", mean(result_c.snp_variances))
@printf("  Residual variance: %.4f\n", result_c.residual_variance)

cor_c = cor(result_c.gebv, true_breeding_values)
@printf("\nPrediction accuracy: %.4f\n", cor_c)

# -----------------------------------------------------------------------------
# Example 10.4: BayesCπ
# -----------------------------------------------------------------------------

println("\n--- Example 10.4: BayesCπ ---\n")

println("BayesCπ: Like BayesC but estimates π from the data.")

bayes_cpi = BayesCπ(1.0, 1.0)  # Uniform prior on π

println("\nRunning BayesCπ MCMC...")
@time result_cpi = fit_bayes(bayes_cpi, y, M, options=options)

# Posterior π
π_samples = result_cpi.samples[:π]
π_mean = mean(π_samples)
π_ci = quantile(π_samples, [0.025, 0.975])

println("\nResults:")
@printf("  Estimated π: %.4f (95%% CI: %.4f - %.4f)\n", π_mean, π_ci[1], π_ci[2])
@printf("  Expected non-zero SNPs: %.1f\n", n_snps * (1 - π_mean))
@printf("  SNPs with PIP > 0.5: %d\n", sum(result_cpi.pip .> 0.5))

cor_cpi = cor(result_cpi.gebv, true_breeding_values)
@printf("\nPrediction accuracy: %.4f\n", cor_cpi)

# -----------------------------------------------------------------------------
# Example 10.5: BayesR
# -----------------------------------------------------------------------------

println("\n--- Example 10.5: BayesR ---\n")

println("BayesR: SNP effects from mixture of K normal distributions.")
println("Components: null (0), small, medium, and large effect sizes.")

# Mixture components: null, small, medium, large
γ = [0.0, 0.0001, 0.001, 0.01]
bayes_r = BayesR(γ=γ)

println("\nRunning BayesR MCMC...")
@time result_r = fit_bayes(bayes_r, y, M, options=options)

# Mixture proportions
π_means = vec(mean(result_r.samples[:π], dims=1))

println("\nEstimated mixture proportions:")
component_names = ["Null", "Small", "Medium", "Large"]
for k in 1:4
    @printf("  %s (γ=%.4f): π = %.4f\n", component_names[k], γ[k], π_means[k])
end

@printf("\nSNPs with PIP > 0.5: %d\n", sum(result_r.pip .> 0.5))

cor_r = cor(result_r.gebv, true_breeding_values)
@printf("\nPrediction accuracy: %.4f\n", cor_r)

# -----------------------------------------------------------------------------
# Comparison of Methods
# -----------------------------------------------------------------------------

println("\n--- Method Comparison ---\n")

println("Method    │ Cor(GEBV, True BV) │ SNPs (PIP>0.5)")
println("──────────┼────────────────────┼───────────────")
@printf("BayesA    │       %.4f        │     N/A\n", cor_a)
@printf("BayesB    │       %.4f        │      %d\n", cor_b, sum(result_b.pip .> 0.5))
@printf("BayesC    │       %.4f        │      %d\n", cor_c, sum(result_c.pip .> 0.5))
@printf("BayesCπ   │       %.4f        │      %d\n", cor_cpi, sum(result_cpi.pip .> 0.5))
@printf("BayesR    │       %.4f        │      %d\n", cor_r, sum(result_r.pip .> 0.5))

# -----------------------------------------------------------------------------
# Example 10.6: MCMC Diagnostics
# -----------------------------------------------------------------------------

println("\n--- Example 10.6: MCMC Diagnostics ---\n")

# Use BayesC result for diagnostics
σ²_e_samples = result_c.samples[:σ²_e]

# Geweke diagnostic
z_geweke = geweke_diagnostic(σ²_e_samples)
println("Geweke convergence diagnostic for σ²_e:")
@printf("  z-score: %.4f\n", z_geweke)
println("  Interpretation: |z| < 2 suggests convergence")

# Effective sample size
ess = effective_sample_size(σ²_e_samples)
@printf("\nEffective sample size for σ²_e: %.1f\n", ess)
@printf("  (out of %d stored samples)\n", length(σ²_e_samples))

# Credible interval
ci = credible_interval(σ²_e_samples, α=0.05)
@printf("\n95%% credible interval for σ²_e: [%.4f, %.4f]\n", ci.lower, ci.upper)
@printf("  (true value: %.4f)\n", σ²_e_true)

# Summarize MCMC
println("\nFull MCMC Summary:")
summarize_mcmc(result_b)

println("\n" * "=" ^ 70)
println("End of Chapter 10 Examples")
println("=" ^ 70)
