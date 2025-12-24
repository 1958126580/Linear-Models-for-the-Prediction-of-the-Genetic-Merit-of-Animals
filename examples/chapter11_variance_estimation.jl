# =============================================================================
# Chapter 11: Variance Component Estimation
# =============================================================================
#
# This example demonstrates variance component estimation using:
# - Expectation-Maximization REML (EM-REML)
# - Average Information REML (AI-REML)
# - Gibbs Sampling (Bayesian)
#
# Reference: Mrode & Pocrnic (2024), Chapter 11
# =============================================================================

using GeneticMeritModels
using LinearAlgebra
using Printf
using Statistics
using Random

Random.seed!(42)

println("=" ^ 70)
println("Chapter 11: Variance Component Estimation")
println("=" ^ 70)

# -----------------------------------------------------------------------------
# Simulate Data with Known Variance Components
# -----------------------------------------------------------------------------

println("\n--- Simulating Data ---\n")

# True variance components
σ²_a_true = 20.0   # Additive genetic variance
σ²_e_true = 40.0   # Residual variance
h²_true = σ²_a_true / (σ²_a_true + σ²_e_true)

println("True variance components:")
@printf("  σ²_a = %.2f\n", σ²_a_true)
@printf("  σ²_e = %.2f\n", σ²_e_true)
@printf("  h² = %.4f\n", h²_true)

# Simulate pedigree
n_founders = 4
n_generations = 3
n_offspring = 10
ped = simulate_pedigree(n_founders, n_generations, n_offspring)
n_animals = length(ped)

println("\nPedigree:")
println("  Founders: $n_founders")
println("  Generations: $n_generations")
println("  Total animals: $n_animals")

# Compute A matrix
A = relationship_matrix(ped)

# Simulate phenotypes
# y = Xβ + Zu + e
μ_true = 100.0
n_records = n_animals - n_founders  # Assume founders have no records

println("\nSimulating phenotypes...")
sim_result = simulate_phenotypes(n_animals, μ_true, σ²_a_true, σ²_e_true, A)
y_all = sim_result.y
true_bv = sim_result.a

# Use only non-founder records
record_animals = (n_founders + 1):n_animals
y = y_all[record_animals]
n_records = length(y)

println("  Records: $n_records")
@printf("  Mean phenotype: %.2f\n", mean(y))
@printf("  Phenotypic variance: %.2f\n", var(y))

# Design matrices
X = ones(n_records, 1)  # Overall mean
Z = zeros(n_records, n_animals)
for (i, animal) in enumerate(record_animals)
    Z[i, animal] = 1.0
end

# -----------------------------------------------------------------------------
# Example 11.1: EM-REML
# -----------------------------------------------------------------------------

println("\n--- Example 11.1: EM-REML ---\n")

println("EM-REML uses Expectation-Maximization algorithm:")
println("  σ²_a^(t+1) = [û'A⁻¹û + tr(A⁻¹C_uu)σ²_e^(t)] / q")
println("  σ²_e^(t+1) = [ê'ê + tr(C)σ²_e^(t)] / n")
println()

# Starting values (deliberately off)
σ²_a_init = 10.0
σ²_e_init = 50.0

# Create model with initial variance components
model = AnimalModel(y, X, Z, ped, σ²_a=σ²_a_init, σ²_e=σ²_e_init)

# Run EM-REML
reml_em = REML(model, method=:em, max_iterations=50, tolerance=1e-6, verbose=false)
println("Running EM-REML (max 50 iterations)...")
@time vc_em, conv_em = estimate_variance_components(reml_em)

println("\nEM-REML Results:")
@printf("  Estimated σ²_a: %.4f (true: %.4f)\n", vc_em.σ²_a, σ²_a_true)
@printf("  Estimated σ²_e: %.4f (true: %.4f)\n", vc_em.σ²_e, σ²_e_true)
@printf("  Estimated h²: %.4f (true: %.4f)\n",
        vc_em.σ²_a / (vc_em.σ²_a + vc_em.σ²_e), h²_true)
@printf("  Converged: %s\n", conv_em.converged ? "Yes" : "No")
@printf("  Iterations: %d\n", conv_em.n_iterations)

# Show convergence history
if length(conv_em.history) > 0
    println("\nConvergence history (relative change):")
    for (i, change) in enumerate(conv_em.history[1:min(10, length(conv_em.history))])
        @printf("  Iter %2d: %.2e\n", i, change)
    end
    if length(conv_em.history) > 10
        println("  ...")
        @printf("  Iter %2d: %.2e\n", length(conv_em.history), conv_em.history[end])
    end
end

# -----------------------------------------------------------------------------
# Example 11.2: AI-REML
# -----------------------------------------------------------------------------

println("\n--- Example 11.2: AI-REML ---\n")

println("AI-REML uses Average Information matrix for faster convergence.")
println("Newton-Raphson update: θ^(t+1) = θ^(t) + AI⁻¹ × gradient")
println()

# Reset model with same initial values
model = AnimalModel(y, X, Z, ped, σ²_a=σ²_a_init, σ²_e=σ²_e_init)

# Run AI-REML
reml_ai = REML(model, method=:ai, max_iterations=30, tolerance=1e-6, verbose=false)
println("Running AI-REML (max 30 iterations)...")
@time vc_ai, conv_ai = estimate_variance_components(reml_ai)

println("\nAI-REML Results:")
@printf("  Estimated σ²_a: %.4f (true: %.4f)\n", vc_ai.σ²_a, σ²_a_true)
@printf("  Estimated σ²_e: %.4f (true: %.4f)\n", vc_ai.σ²_e, σ²_e_true)
@printf("  Estimated h²: %.4f (true: %.4f)\n",
        vc_ai.σ²_a / (vc_ai.σ²_a + vc_ai.σ²_e), h²_true)
@printf("  Converged: %s\n", conv_ai.converged ? "Yes" : "No")
@printf("  Iterations: %d\n", conv_ai.n_iterations)

println("\nComparison of EM vs AI:")
@printf("  EM iterations: %d, AI iterations: %d\n", conv_em.n_iterations, conv_ai.n_iterations)
println("  AI-REML typically converges faster (fewer iterations)")

# -----------------------------------------------------------------------------
# Example 11.3: Gibbs Sampling
# -----------------------------------------------------------------------------

println("\n--- Example 11.3: Gibbs Sampling (Bayesian) ---\n")

println("Gibbs sampling provides posterior distributions for variance components.")
println("Advantages: full uncertainty quantification, handles complex models.")
println()

# Reset model
model = AnimalModel(y, X, Z, ped, σ²_a=σ²_a_init, σ²_e=σ²_e_init)

# Gibbs sampling options
gibbs_opts = GibbsOptions(
    n_iterations = 10000,
    burnin = 2000,
    thin = 5,
    verbose = false
)

println("Running Gibbs sampler ($(gibbs_opts.n_iterations) iterations)...")
@time gibbs_result = gibbs_sampler(model, gibbs_opts)

# Posterior summaries
σ²_a_samples = gibbs_result.σ²_a_samples
σ²_e_samples = gibbs_result.σ²_e_samples
h²_samples = σ²_a_samples ./ (σ²_a_samples .+ σ²_e_samples)

println("\nPosterior Summaries:")

# σ²_a
σ²_a_mean = mean(σ²_a_samples)
σ²_a_sd = std(σ²_a_samples)
σ²_a_ci = quantile(σ²_a_samples, [0.025, 0.975])
@printf("  σ²_a: mean = %.4f, SD = %.4f, 95%% CI = [%.4f, %.4f]\n",
        σ²_a_mean, σ²_a_sd, σ²_a_ci[1], σ²_a_ci[2])
@printf("        (true value: %.4f)\n", σ²_a_true)

# σ²_e
σ²_e_mean = mean(σ²_e_samples)
σ²_e_sd = std(σ²_e_samples)
σ²_e_ci = quantile(σ²_e_samples, [0.025, 0.975])
@printf("  σ²_e: mean = %.4f, SD = %.4f, 95%% CI = [%.4f, %.4f]\n",
        σ²_e_mean, σ²_e_sd, σ²_e_ci[1], σ²_e_ci[2])
@printf("        (true value: %.4f)\n", σ²_e_true)

# h²
h²_mean = mean(h²_samples)
h²_sd = std(h²_samples)
h²_ci = quantile(h²_samples, [0.025, 0.975])
@printf("  h²: mean = %.4f, SD = %.4f, 95%% CI = [%.4f, %.4f]\n",
        h²_mean, h²_sd, h²_ci[1], h²_ci[2])
@printf("      (true value: %.4f)\n", h²_true)

# Coverage check
σ²_a_covered = σ²_a_ci[1] <= σ²_a_true <= σ²_a_ci[2]
σ²_e_covered = σ²_e_ci[1] <= σ²_e_true <= σ²_e_ci[2]
h²_covered = h²_ci[1] <= h²_true <= h²_ci[2]

println("\n95% CI Coverage of true values:")
@printf("  σ²_a: %s\n", σ²_a_covered ? "covered" : "NOT covered")
@printf("  σ²_e: %s\n", σ²_e_covered ? "covered" : "NOT covered")
@printf("  h²: %s\n", h²_covered ? "covered" : "NOT covered")

# -----------------------------------------------------------------------------
# Example 11.4: Comparison of Methods
# -----------------------------------------------------------------------------

println("\n--- Example 11.4: Method Comparison ---\n")

println("Parameter │   True   │ EM-REML  │ AI-REML  │  Gibbs  ")
println("──────────┼──────────┼──────────┼──────────┼─────────")

h²_em = vc_em.σ²_a / (vc_em.σ²_a + vc_em.σ²_e)
h²_ai = vc_ai.σ²_a / (vc_ai.σ²_a + vc_ai.σ²_e)

@printf("   σ²_a   │ %8.4f │ %8.4f │ %8.4f │ %8.4f\n",
        σ²_a_true, vc_em.σ²_a, vc_ai.σ²_a, σ²_a_mean)
@printf("   σ²_e   │ %8.4f │ %8.4f │ %8.4f │ %8.4f\n",
        σ²_e_true, vc_em.σ²_e, vc_ai.σ²_e, σ²_e_mean)
@printf("    h²    │ %8.4f │ %8.4f │ %8.4f │ %8.4f\n",
        h²_true, h²_em, h²_ai, h²_mean)

println("\nRecommendations:")
println("  - EM-REML: Simple, robust, good starting point")
println("  - AI-REML: Faster convergence, standard for production")
println("  - Gibbs:   Uncertainty quantification, complex models")

# -----------------------------------------------------------------------------
# Example 11.5: Standard Errors from AI-REML
# -----------------------------------------------------------------------------

println("\n--- Example 11.5: Standard Errors ---\n")

# Approximate SE from AI matrix inverse
se = variance_component_se(reml_ai, vc_ai)

println("Standard errors of variance component estimates (AI-REML):")
@printf("  SE(σ²_a): %.4f\n", se.se_σ²_a)
@printf("  SE(σ²_e): %.4f\n", se.se_σ²_e)

println("\nCompare with Gibbs posterior SD:")
@printf("  SD(σ²_a): %.4f\n", σ²_a_sd)
@printf("  SD(σ²_e): %.4f\n", σ²_e_sd)

println("\n" * "=" ^ 70)
println("End of Chapter 11 Examples")
println("=" ^ 70)
