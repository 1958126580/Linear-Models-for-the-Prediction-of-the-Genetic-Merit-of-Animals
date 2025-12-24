# =============================================================================
# Bayesian Alphabet Methods for Genomic Prediction
# =============================================================================
#
# This file implements Bayesian methods for genomic prediction including
# BayesA, BayesB, BayesC, BayesCπ, and BayesR.
#
# These methods use MCMC (Gibbs sampling) to estimate SNP effects while
# placing different prior distributions on the effect sizes.
#
# Reference: Mrode & Pocrnic (2024), Chapter 10
#            Meuwissen et al. (2001), "Prediction of total genetic value"
#            Habier et al. (2011), "Extension of BayesB"
# =============================================================================

using Distributions
using Statistics
using LinearAlgebra
using Printf

# -----------------------------------------------------------------------------
# Abstract Types and Common Structures
# -----------------------------------------------------------------------------

"""
    AbstractBayesianMethod

Abstract type for all Bayesian alphabet methods.
"""
abstract type AbstractBayesianMethod end

"""
    BayesMCMCOptions

Options for MCMC sampling in Bayesian methods.

# Fields
- `n_iterations::Int`: Total MCMC iterations
- `burnin::Int`: Number of burn-in iterations to discard
- `thin::Int`: Thinning interval
- `verbose::Bool`: Print progress information
"""
@kwdef struct BayesMCMCOptions
    n_iterations::Int = 10000
    burnin::Int = 2000
    thin::Int = 10
    verbose::Bool = false
end

"""
    BayesMCMCResult

Results from Bayesian MCMC estimation.

# Fields
- `snp_effects::Vector{Float64}`: Posterior mean SNP effects
- `snp_variances::Vector{Float64}`: Posterior mean SNP-specific variances
- `genetic_variance::Float64`: Total genetic variance
- `residual_variance::Float64`: Residual variance
- `gebv::Vector{Float64}`: Genomic estimated breeding values
- `samples::Dict`: MCMC samples for all parameters
- `pip::Vector{Float64}`: Posterior inclusion probabilities (for mixture models)
"""
struct BayesMCMCResult
    snp_effects::Vector{Float64}
    snp_variances::Vector{Float64}
    genetic_variance::Float64
    residual_variance::Float64
    gebv::Vector{Float64}
    samples::Dict{Symbol, Any}
    pip::Vector{Float64}
end

# -----------------------------------------------------------------------------
# BayesA: SNP-specific variances with scaled inverse chi-square prior
# -----------------------------------------------------------------------------

"""
    BayesA

BayesA places a scaled inverse chi-square prior on each SNP variance,
resulting in Student-t distributed SNP effects.

# Model
y = 1μ + Mg + e

where g_j ~ N(0, σ²_gj) and σ²_gj ~ χ⁻²(ν, S)

# Fields
- `ν::Float64`: Degrees of freedom for prior
- `S::Float64`: Scale parameter for prior (computed from σ²_g / m * (ν-2)/ν)
"""
struct BayesA <: AbstractBayesianMethod
    ν::Float64
    S::Float64
end

"""
    BayesA(; ν=4.0, prior_var=0.01, n_snp=nothing)

Construct BayesA with specified prior parameters.

If `n_snp` is provided, S is computed as σ²_g / n_snp * (ν-2)/ν
where σ²_g is the prior genetic variance.
"""
function BayesA(; ν::Float64=4.0, prior_var::Float64=0.01, n_snp::Union{Int,Nothing}=nothing)
    if isnothing(n_snp)
        S = prior_var * (ν - 2) / ν
    else
        S = prior_var / n_snp * (ν - 2) / ν
    end
    return BayesA(ν, S)
end

"""
    fit_bayes(method::BayesA, y, M; options=BayesMCMCOptions())

Fit BayesA model using Gibbs sampling.

# Algorithm
1. Sample μ | rest
2. Sample each g_j | rest using conditional posterior
3. Sample σ²_gj | rest from scaled inverse chi-square
4. Sample σ²_e | rest from inverse chi-square
"""
function fit_bayes(method::BayesA, y::Vector{Float64}, M::Matrix{Float64};
                   options::BayesMCMCOptions=BayesMCMCOptions())
    n, m = size(M)
    ν, S = method.ν, method.S

    # Precompute M'M diagonals for efficiency
    m2 = vec(sum(M.^2, dims=1))

    # Initialize parameters
    μ = mean(y)
    g = zeros(m)
    σ²_g = fill(S * ν / (ν - 2), m)  # Prior mean
    σ²_e = var(y) * 0.5

    # Working vector: adjusted phenotypes
    y_corr = copy(y)

    # Storage for samples
    n_samples = div(options.n_iterations - options.burnin, options.thin)
    μ_samples = zeros(n_samples)
    g_samples = zeros(n_samples, m)
    σ²_g_samples = zeros(n_samples, m)
    σ²_e_samples = zeros(n_samples)

    sample_idx = 0

    for iter in 1:options.n_iterations
        # ------- Sample μ -------
        y_adj = y - M * g
        μ = rand(Normal(mean(y_adj), sqrt(σ²_e / n)))

        # ------- Sample each SNP effect -------
        for j in 1:m
            # Adjust phenotypes for all other effects
            y_corr .= y .- μ
            for k in 1:m
                if k != j
                    y_corr .-= M[:, k] .* g[k]
                end
            end

            # Conditional posterior for g_j
            # g_j | rest ~ N(μ_j, σ²_j)
            rhs = dot(M[:, j], y_corr)
            lhs = m2[j] / σ²_e + 1 / σ²_g[j]
            var_gj = 1 / lhs
            mean_gj = var_gj * rhs / σ²_e

            g[j] = rand(Normal(mean_gj, sqrt(var_gj)))
        end

        # ------- Sample SNP-specific variances -------
        for j in 1:m
            # σ²_gj | g_j ~ Inv-χ²(ν + 1, (νS + g_j²) / (ν + 1))
            ν_post = ν + 1
            S_post = (ν * S + g[j]^2) / ν_post
            σ²_g[j] = S_post * ν_post / rand(Chisq(ν_post))
        end

        # ------- Sample residual variance -------
        resid = y .- μ .- M * g
        sse = dot(resid, resid)
        σ²_e = sse / rand(Chisq(n - 2))

        # Store samples after burnin with thinning
        if iter > options.burnin && mod(iter - options.burnin, options.thin) == 0
            sample_idx += 1
            μ_samples[sample_idx] = μ
            g_samples[sample_idx, :] .= g
            σ²_g_samples[sample_idx, :] .= σ²_g
            σ²_e_samples[sample_idx] = σ²_e
        end

        if options.verbose && mod(iter, 1000) == 0
            @printf("BayesA Iter %5d: μ = %.4f, σ²_e = %.4f\n", iter, μ, σ²_e)
        end
    end

    # Compute posterior means
    g_mean = vec(mean(g_samples, dims=1))
    σ²_g_mean = vec(mean(σ²_g_samples, dims=1))
    σ²_e_mean = mean(σ²_e_samples)
    σ²_a = sum(σ²_g_mean .* m2) / n  # Total genetic variance

    # GEBV
    gebv = M * g_mean

    samples = Dict{Symbol, Any}(
        :μ => μ_samples,
        :g => g_samples,
        :σ²_g => σ²_g_samples,
        :σ²_e => σ²_e_samples
    )

    return BayesMCMCResult(g_mean, σ²_g_mean, σ²_a, σ²_e_mean, gebv, samples, ones(m))
end

# -----------------------------------------------------------------------------
# BayesB: Mixture model with point mass at zero
# -----------------------------------------------------------------------------

"""
    BayesB

BayesB is a mixture model where each SNP effect is either zero (with
probability π) or drawn from a t-distribution (with probability 1-π).

# Model
g_j | δ_j ~ δ_j × t(0, σ²_gj, ν) + (1-δ_j) × δ_0
δ_j ~ Bernoulli(1-π)

# Fields
- `π::Float64`: Prior probability that a SNP has zero effect
- `ν::Float64`: Degrees of freedom for non-zero effects
- `S::Float64`: Scale parameter
"""
struct BayesB <: AbstractBayesianMethod
    π::Float64
    ν::Float64
    S::Float64
end

"""
    BayesB(; π=0.95, ν=4.0, prior_var=0.01, n_snp=nothing)

Construct BayesB with specified prior parameters.
"""
function BayesB(; π::Float64=0.95, ν::Float64=4.0, prior_var::Float64=0.01,
                n_snp::Union{Int,Nothing}=nothing)
    # Scale adjusted for proportion of non-zero SNPs
    if isnothing(n_snp)
        S = prior_var * (ν - 2) / (ν * (1 - π))
    else
        S = prior_var / (n_snp * (1 - π)) * (ν - 2) / ν
    end
    return BayesB(π, ν, S)
end

"""
    fit_bayes(method::BayesB, y, M; options=BayesMCMCOptions())

Fit BayesB model using Gibbs sampling with variable selection.
"""
function fit_bayes(method::BayesB, y::Vector{Float64}, M::Matrix{Float64};
                   options::BayesMCMCOptions=BayesMCMCOptions())
    n, m = size(M)
    π, ν, S = method.π, method.ν, method.S

    m2 = vec(sum(M.^2, dims=1))

    # Initialize
    μ = mean(y)
    g = zeros(m)
    δ = zeros(Bool, m)  # Indicator: 1 if SNP included, 0 if excluded
    σ²_g = fill(S * ν / (ν - 2), m)
    σ²_e = var(y) * 0.5

    # Storage
    n_samples = div(options.n_iterations - options.burnin, options.thin)
    g_samples = zeros(n_samples, m)
    δ_samples = zeros(Bool, n_samples, m)
    σ²_e_samples = zeros(n_samples)

    sample_idx = 0

    for iter in 1:options.n_iterations
        # ------- Sample μ -------
        y_adj = y - M * g
        μ = rand(Normal(mean(y_adj), sqrt(σ²_e / n)))

        # ------- Sample δ and g jointly -------
        for j in 1:m
            # Compute y adjusted for all effects except j
            y_corr = y .- μ
            for k in 1:m
                if k != j
                    y_corr .-= M[:, k] .* g[k]
                end
            end

            # Posterior parameters if SNP is included
            rhs = dot(M[:, j], y_corr)
            lhs = m2[j] / σ²_e + 1 / σ²_g[j]
            var_gj = 1 / lhs
            mean_gj = var_gj * rhs / σ²_e

            # Bayes factor for inclusion
            # log(BF) = log p(y | δ_j=1) - log p(y | δ_j=0)
            log_bf = 0.5 * log(var_gj / σ²_g[j]) + 0.5 * mean_gj^2 / var_gj

            # Posterior probability of inclusion
            log_odds_prior = log(1 - π) - log(π)
            log_odds_post = log_odds_prior + log_bf
            prob_include = 1 / (1 + exp(-log_odds_post))

            # Sample indicator
            δ[j] = rand() < prob_include

            if δ[j]
                g[j] = rand(Normal(mean_gj, sqrt(var_gj)))
                # Update SNP variance
                ν_post = ν + 1
                S_post = (ν * S + g[j]^2) / ν_post
                σ²_g[j] = S_post * ν_post / rand(Chisq(ν_post))
            else
                g[j] = 0.0
            end
        end

        # ------- Sample residual variance -------
        resid = y .- μ .- M * g
        sse = dot(resid, resid)
        σ²_e = sse / rand(Chisq(n - 2))

        # Store samples
        if iter > options.burnin && mod(iter - options.burnin, options.thin) == 0
            sample_idx += 1
            g_samples[sample_idx, :] .= g
            δ_samples[sample_idx, :] .= δ
            σ²_e_samples[sample_idx] = σ²_e
        end

        if options.verbose && mod(iter, 1000) == 0
            n_incl = sum(δ)
            @printf("BayesB Iter %5d: μ = %.4f, σ²_e = %.4f, n_SNPs = %d\n",
                    iter, μ, σ²_e, n_incl)
        end
    end

    # Posterior means and PIP
    g_mean = vec(mean(g_samples, dims=1))
    pip = vec(mean(Float64.(δ_samples), dims=1))
    σ²_e_mean = mean(σ²_e_samples)
    σ²_a = var(M * g_mean)

    gebv = M * g_mean

    samples = Dict{Symbol, Any}(
        :g => g_samples,
        :δ => δ_samples,
        :σ²_e => σ²_e_samples
    )

    return BayesMCMCResult(g_mean, fill(mean(σ²_g), m), σ²_a, σ²_e_mean, gebv, samples, pip)
end

# -----------------------------------------------------------------------------
# BayesC: Common variance for all included SNPs
# -----------------------------------------------------------------------------

"""
    BayesC

BayesC assumes a common variance for all SNP effects (unlike BayesB which
has SNP-specific variances), with a mixture prior for inclusion.

# Model
g_j | δ_j ~ δ_j × N(0, σ²_g) + (1-δ_j) × δ_0
δ_j ~ Bernoulli(1-π)
σ²_g ~ Inv-χ²(ν, S)

# Fields
- `π::Float64`: Prior probability of zero effect
"""
struct BayesC <: AbstractBayesianMethod
    π::Float64
end

BayesC() = BayesC(0.95)

"""
    fit_bayes(method::BayesC, y, M; options=BayesMCMCOptions())

Fit BayesC model using Gibbs sampling.
"""
function fit_bayes(method::BayesC, y::Vector{Float64}, M::Matrix{Float64};
                   options::BayesMCMCOptions=BayesMCMCOptions())
    n, m = size(M)
    π = method.π

    m2 = vec(sum(M.^2, dims=1))

    # Prior parameters for common SNP variance
    ν_g = 4.0
    S_g = var(y) / (m * (1 - π)) * (ν_g - 2) / ν_g

    # Initialize
    μ = mean(y)
    g = zeros(m)
    δ = zeros(Bool, m)
    σ²_g = var(y) / (m * (1 - π))  # Common variance
    σ²_e = var(y) * 0.5

    # Storage
    n_samples = div(options.n_iterations - options.burnin, options.thin)
    g_samples = zeros(n_samples, m)
    δ_samples = zeros(Bool, n_samples, m)
    σ²_g_samples = zeros(n_samples)
    σ²_e_samples = zeros(n_samples)

    sample_idx = 0

    for iter in 1:options.n_iterations
        # ------- Sample μ -------
        y_adj = y - M * g
        μ = rand(Normal(mean(y_adj), sqrt(σ²_e / n)))

        # ------- Sample δ and g -------
        for j in 1:m
            y_corr = y .- μ
            for k in 1:m
                if k != j
                    y_corr .-= M[:, k] .* g[k]
                end
            end

            # Posterior if included
            lhs = m2[j] / σ²_e + 1 / σ²_g
            var_gj = 1 / lhs
            mean_gj = var_gj * dot(M[:, j], y_corr) / σ²_e

            # Bayes factor
            log_bf = 0.5 * log(var_gj / σ²_g) + 0.5 * mean_gj^2 / var_gj

            log_odds_prior = log(1 - π) - log(π)
            prob_include = 1 / (1 + exp(-(log_odds_prior + log_bf)))

            δ[j] = rand() < prob_include
            g[j] = δ[j] ? rand(Normal(mean_gj, sqrt(var_gj))) : 0.0
        end

        # ------- Sample common SNP variance -------
        n_incl = sum(δ)
        if n_incl > 0
            g_incl = g[δ]
            ν_post = ν_g + n_incl
            S_post = (ν_g * S_g + dot(g_incl, g_incl)) / ν_post
            σ²_g = S_post * ν_post / rand(Chisq(ν_post))
        end

        # ------- Sample residual variance -------
        resid = y .- μ .- M * g
        sse = dot(resid, resid)
        σ²_e = sse / rand(Chisq(n - 2))

        # Store samples
        if iter > options.burnin && mod(iter - options.burnin, options.thin) == 0
            sample_idx += 1
            g_samples[sample_idx, :] .= g
            δ_samples[sample_idx, :] .= δ
            σ²_g_samples[sample_idx] = σ²_g
            σ²_e_samples[sample_idx] = σ²_e
        end

        if options.verbose && mod(iter, 1000) == 0
            @printf("BayesC Iter %5d: μ = %.4f, σ²_g = %.6f, σ²_e = %.4f, n_SNPs = %d\n",
                    iter, μ, σ²_g, σ²_e, sum(δ))
        end
    end

    g_mean = vec(mean(g_samples, dims=1))
    pip = vec(mean(Float64.(δ_samples), dims=1))
    σ²_g_mean = mean(σ²_g_samples)
    σ²_e_mean = mean(σ²_e_samples)

    gebv = M * g_mean
    σ²_a = var(gebv)

    samples = Dict{Symbol, Any}(
        :g => g_samples,
        :δ => δ_samples,
        :σ²_g => σ²_g_samples,
        :σ²_e => σ²_e_samples
    )

    return BayesMCMCResult(g_mean, fill(σ²_g_mean, m), σ²_a, σ²_e_mean, gebv, samples, pip)
end

# -----------------------------------------------------------------------------
# BayesCπ: Estimates π from the data
# -----------------------------------------------------------------------------

"""
    BayesCπ

BayesCπ is similar to BayesC but estimates the proportion of zero-effect
SNPs (π) from the data using a Beta prior.

# Model
Same as BayesC, but π ~ Beta(α, β)

# Fields
- `α::Float64`: First Beta parameter (default 1)
- `β::Float64`: Second Beta parameter (default 1, giving uniform prior)
"""
struct BayesCπ <: AbstractBayesianMethod
    α::Float64
    β::Float64
end

BayesCπ() = BayesCπ(1.0, 1.0)

"""
    fit_bayes(method::BayesCπ, y, M; options=BayesMCMCOptions())

Fit BayesCπ model, estimating π from the data.
"""
function fit_bayes(method::BayesCπ, y::Vector{Float64}, M::Matrix{Float64};
                   options::BayesMCMCOptions=BayesMCMCOptions())
    n, m = size(M)
    α, β = method.α, method.β

    m2 = vec(sum(M.^2, dims=1))

    # Prior for SNP variance
    ν_g = 4.0

    # Initialize
    μ = mean(y)
    g = zeros(m)
    δ = zeros(Bool, m)
    π = 0.95  # Will be updated
    σ²_g = var(y) / (m * 0.1)
    S_g = σ²_g * (ν_g - 2) / ν_g
    σ²_e = var(y) * 0.5

    # Storage
    n_samples = div(options.n_iterations - options.burnin, options.thin)
    g_samples = zeros(n_samples, m)
    δ_samples = zeros(Bool, n_samples, m)
    π_samples = zeros(n_samples)
    σ²_e_samples = zeros(n_samples)

    sample_idx = 0

    for iter in 1:options.n_iterations
        # ------- Sample μ -------
        y_adj = y - M * g
        μ = rand(Normal(mean(y_adj), sqrt(σ²_e / n)))

        # ------- Sample δ and g -------
        for j in 1:m
            y_corr = y .- μ
            for k in 1:m
                if k != j
                    y_corr .-= M[:, k] .* g[k]
                end
            end

            lhs = m2[j] / σ²_e + 1 / σ²_g
            var_gj = 1 / lhs
            mean_gj = var_gj * dot(M[:, j], y_corr) / σ²_e

            log_bf = 0.5 * log(var_gj / σ²_g) + 0.5 * mean_gj^2 / var_gj
            log_odds_prior = log(1 - π) - log(π)
            prob_include = 1 / (1 + exp(-(log_odds_prior + log_bf)))

            δ[j] = rand() < prob_include
            g[j] = δ[j] ? rand(Normal(mean_gj, sqrt(var_gj))) : 0.0
        end

        # ------- Sample π from Beta posterior -------
        n_incl = sum(δ)
        n_excl = m - n_incl
        π = rand(Beta(α + n_excl, β + n_incl))

        # ------- Sample SNP variance -------
        if n_incl > 0
            g_incl = g[δ]
            ν_post = ν_g + n_incl
            S_post = (ν_g * S_g + dot(g_incl, g_incl)) / ν_post
            σ²_g = S_post * ν_post / rand(Chisq(ν_post))
        end

        # ------- Sample residual variance -------
        resid = y .- μ .- M * g
        sse = dot(resid, resid)
        σ²_e = sse / rand(Chisq(n - 2))

        if iter > options.burnin && mod(iter - options.burnin, options.thin) == 0
            sample_idx += 1
            g_samples[sample_idx, :] .= g
            δ_samples[sample_idx, :] .= δ
            π_samples[sample_idx] = π
            σ²_e_samples[sample_idx] = σ²_e
        end

        if options.verbose && mod(iter, 1000) == 0
            @printf("BayesCπ Iter %5d: π = %.4f, n_SNPs = %d\n", iter, π, sum(δ))
        end
    end

    g_mean = vec(mean(g_samples, dims=1))
    pip = vec(mean(Float64.(δ_samples), dims=1))
    π_mean = mean(π_samples)
    σ²_e_mean = mean(σ²_e_samples)

    gebv = M * g_mean
    σ²_a = var(gebv)

    samples = Dict{Symbol, Any}(
        :g => g_samples,
        :δ => δ_samples,
        :π => π_samples,
        :σ²_e => σ²_e_samples
    )

    return BayesMCMCResult(g_mean, fill(σ²_g, m), σ²_a, σ²_e_mean, gebv, samples, pip)
end

# -----------------------------------------------------------------------------
# BayesR: Mixture of Normal distributions
# -----------------------------------------------------------------------------

"""
    BayesR

BayesR models SNP effects as a mixture of K normal distributions with
different variances, allowing for SNPs with small, medium, and large effects.

# Model
g_j | k_j ~ N(0, γ_k × σ²_g)
k_j ~ Categorical(π₁, ..., π_K)

where γ_k are variance scaling factors (e.g., 0, 0.0001, 0.001, 0.01)

# Fields
- `γ::Vector{Float64}`: Variance scaling factors (first should be 0 for null class)
- `α::Vector{Float64}`: Dirichlet prior parameters for mixture proportions
"""
struct BayesR <: AbstractBayesianMethod
    γ::Vector{Float64}
    α::Vector{Float64}
end

"""
    BayesR(; γ=[0.0, 0.0001, 0.001, 0.01], α=nothing)

Construct BayesR with specified mixture components.
"""
function BayesR(; γ::Vector{Float64}=[0.0, 0.0001, 0.001, 0.01],
                α::Union{Vector{Float64}, Nothing}=nothing)
    K = length(γ)
    if isnothing(α)
        α = ones(K)  # Uniform Dirichlet prior
    end
    return BayesR(γ, α)
end

"""
    fit_bayes(method::BayesR, y, M; options=BayesMCMCOptions())

Fit BayesR model using Gibbs sampling.
"""
function fit_bayes(method::BayesR, y::Vector{Float64}, M::Matrix{Float64};
                   options::BayesMCMCOptions=BayesMCMCOptions())
    n, m = size(M)
    γ, α = method.γ, method.α
    K = length(γ)

    m2 = vec(sum(M.^2, dims=1))

    # Initialize
    μ = mean(y)
    g = zeros(m)
    k = fill(1, m)  # Component assignments (1 = null)
    π_mix = fill(1.0 / K, K)  # Mixture proportions
    σ²_g = var(y) / mean(m2)
    σ²_e = var(y) * 0.5

    # Storage
    n_samples = div(options.n_iterations - options.burnin, options.thin)
    g_samples = zeros(n_samples, m)
    k_samples = zeros(Int, n_samples, m)
    π_samples = zeros(n_samples, K)
    σ²_e_samples = zeros(n_samples)

    sample_idx = 0

    for iter in 1:options.n_iterations
        # ------- Sample μ -------
        y_adj = y - M * g
        μ = rand(Normal(mean(y_adj), sqrt(σ²_e / n)))

        # ------- Sample k and g jointly -------
        for j in 1:m
            y_corr = y .- μ
            for l in 1:m
                if l != j
                    y_corr .-= M[:, l] .* g[l]
                end
            end

            # Compute posterior probability for each component
            log_prob = zeros(K)
            for c in 1:K
                if γ[c] == 0.0
                    # Null component: g_j = 0
                    resid_c = y_corr
                    log_prob[c] = log(π_mix[c]) - 0.5 * dot(resid_c, resid_c) / σ²_e
                else
                    # Non-null component
                    σ²_cj = γ[c] * σ²_g
                    lhs = m2[j] / σ²_e + 1 / σ²_cj
                    var_gj = 1 / lhs
                    mean_gj = var_gj * dot(M[:, j], y_corr) / σ²_e

                    # Log marginal likelihood for component c
                    log_prob[c] = log(π_mix[c]) + 0.5 * log(var_gj / σ²_cj) +
                                  0.5 * mean_gj^2 / var_gj
                end
            end

            # Normalize and sample
            log_prob .-= maximum(log_prob)
            prob = exp.(log_prob)
            prob ./= sum(prob)

            # Sample component
            u = rand()
            cumprob = 0.0
            k[j] = K
            for c in 1:K
                cumprob += prob[c]
                if u < cumprob
                    k[j] = c
                    break
                end
            end

            # Sample g given component
            if γ[k[j]] == 0.0
                g[j] = 0.0
            else
                σ²_cj = γ[k[j]] * σ²_g
                lhs = m2[j] / σ²_e + 1 / σ²_cj
                var_gj = 1 / lhs
                mean_gj = var_gj * dot(M[:, j], y_corr) / σ²_e
                g[j] = rand(Normal(mean_gj, sqrt(var_gj)))
            end
        end

        # ------- Sample mixture proportions -------
        counts = [sum(k .== c) for c in 1:K]
        π_mix = rand(Dirichlet(α + counts))

        # ------- Sample σ²_g -------
        # Sum of g²/γ for non-null SNPs
        ss = 0.0
        n_nonnull = 0
        for j in 1:m
            if γ[k[j]] > 0
                ss += g[j]^2 / γ[k[j]]
                n_nonnull += 1
            end
        end
        if n_nonnull > 0
            σ²_g = ss / rand(Chisq(n_nonnull))
        end

        # ------- Sample residual variance -------
        resid = y .- μ .- M * g
        sse = dot(resid, resid)
        σ²_e = sse / rand(Chisq(n - 2))

        if iter > options.burnin && mod(iter - options.burnin, options.thin) == 0
            sample_idx += 1
            g_samples[sample_idx, :] .= g
            k_samples[sample_idx, :] .= k
            π_samples[sample_idx, :] .= π_mix
            σ²_e_samples[sample_idx] = σ²_e
        end

        if options.verbose && mod(iter, 1000) == 0
            @printf("BayesR Iter %5d: σ²_g = %.6f, σ²_e = %.4f, π = %s\n",
                    iter, σ²_g, σ²_e, string(round.(π_mix, digits=3)))
        end
    end

    g_mean = vec(mean(g_samples, dims=1))
    pip = vec(mean(k_samples .!= 1, dims=1))  # PIP = prob not in null class
    σ²_e_mean = mean(σ²_e_samples)

    gebv = M * g_mean
    σ²_a = var(gebv)

    # Average variance per SNP
    σ²_snp = zeros(m)
    for j in 1:m
        for s in 1:n_samples
            if k_samples[s, j] > 1
                σ²_snp[j] += γ[k_samples[s, j]] * σ²_g
            end
        end
        σ²_snp[j] /= n_samples
    end

    samples = Dict{Symbol, Any}(
        :g => g_samples,
        :k => k_samples,
        :π => π_samples,
        :σ²_e => σ²_e_samples
    )

    return BayesMCMCResult(g_mean, σ²_snp, σ²_a, σ²_e_mean, gebv, samples, pip)
end

# -----------------------------------------------------------------------------
# Utility Functions
# -----------------------------------------------------------------------------

"""
    credible_interval(samples, α=0.05)

Compute (1-α)×100% credible interval from MCMC samples.
"""
function credible_interval(samples::Vector{Float64}; α::Float64=0.05)
    lower = quantile(samples, α / 2)
    upper = quantile(samples, 1 - α / 2)
    return (lower=lower, upper=upper)
end

"""
    effective_sample_size(samples)

Estimate effective sample size accounting for autocorrelation.
"""
function effective_sample_size(samples::Vector{Float64})
    n = length(samples)
    if n < 10
        return n
    end

    # Compute autocorrelation
    μ = mean(samples)
    var_s = var(samples)

    if var_s < eps()
        return 1.0
    end

    # Sum of autocorrelations
    rho_sum = 0.0
    for lag in 1:min(n-1, 100)
        rho = 0.0
        for i in 1:(n-lag)
            rho += (samples[i] - μ) * (samples[i+lag] - μ)
        end
        rho /= ((n - lag) * var_s)

        if rho < 0.05
            break
        end
        rho_sum += rho
    end

    return n / (1 + 2 * rho_sum)
end

"""
    geweke_diagnostic(samples; frac_first=0.1, frac_last=0.5)

Compute Geweke's convergence diagnostic.

Returns z-score testing if first and last portions of chain have same mean.
|z| > 2 suggests non-convergence.
"""
function geweke_diagnostic(samples::Vector{Float64}; frac_first::Float64=0.1,
                           frac_last::Float64=0.5)
    n = length(samples)
    n_first = round(Int, frac_first * n)
    n_last = round(Int, frac_last * n)

    first_samples = samples[1:n_first]
    last_samples = samples[(n-n_last+1):n]

    mean_diff = mean(first_samples) - mean(last_samples)
    se = sqrt(var(first_samples) / n_first + var(last_samples) / n_last)

    return se > eps() ? mean_diff / se : 0.0
end

"""
    summarize_mcmc(result::BayesMCMCResult)

Print summary statistics from Bayesian MCMC analysis.
"""
function summarize_mcmc(result::BayesMCMCResult)
    println("=" ^ 60)
    println("Bayesian MCMC Summary")
    println("=" ^ 60)

    # SNP effect summary
    n_included = sum(result.pip .> 0.5)
    @printf("SNPs with PIP > 0.5: %d / %d\n", n_included, length(result.pip))
    @printf("Total genetic variance: %.4f\n", result.genetic_variance)
    @printf("Residual variance: %.4f\n", result.residual_variance)

    # Top SNPs by PIP
    if n_included > 0
        println("\nTop 10 SNPs by PIP:")
        order = sortperm(result.pip, rev=true)
        for i in 1:min(10, length(order))
            j = order[i]
            @printf("  SNP %4d: effect = %8.5f, PIP = %.3f\n",
                    j, result.snp_effects[j], result.pip[j])
        end
    end

    println("=" ^ 60)
end
