# =============================================================================
# Gibbs Sampling for Variance Component Estimation
# =============================================================================
#
# This file implements Gibbs sampling (MCMC) for Bayesian estimation of
# variance components and breeding values.
#
# Reference: Mrode & Pocrnic (2024), Chapter 11
#            Sorensen & Gianola (2002), "Likelihood, Bayesian, and MCMC Methods"
# =============================================================================

"""
    GibbsSampler

Gibbs sampler for Bayesian variance component estimation.

# Fields
- `model::AbstractGeneticModel`: The statistical model
- `n_samples::Int`: Number of MCMC samples
- `burn_in::Int`: Burn-in period
- `thin::Int`: Thinning interval
- `priors::Dict`: Prior distributions
"""
mutable struct GibbsSampler <: AbstractVarianceEstimator
    model::AbstractGeneticModel
    n_samples::Int
    burn_in::Int
    thin::Int
    priors::Dict{Symbol, Any}
    verbose::Bool
end

"""
    GibbsSampler(model; n_samples=10000, burn_in=1000, thin=10, verbose=false)

Construct a Gibbs sampler.
"""
function GibbsSampler(model::AbstractGeneticModel;
                      n_samples::Int=10000, burn_in::Int=1000, thin::Int=10,
                      priors::Dict{Symbol, Any}=Dict{Symbol, Any}(),
                      verbose::Bool=false)
    # Default priors (flat/improper scaled inverse chi-square)
    default_priors = Dict{Symbol, Any}(
        :σ²_a => (df=0, scale=0),  # Flat prior
        :σ²_e => (df=0, scale=0)
    )

    merge!(default_priors, priors)

    return GibbsSampler(model, n_samples, burn_in, thin, default_priors, verbose)
end

"""
    run_gibbs_sampler(sampler::GibbsSampler)

Run Gibbs sampling algorithm.

# Returns
- `samples::Dict`: MCMC samples for each parameter
- `summary::Dict`: Posterior summary statistics
"""
function run_gibbs_sampler(sampler::GibbsSampler)
    model = sampler.model
    n_iter = sampler.n_samples + sampler.burn_in

    # Get dimensions
    y = get_observations(model)
    n = length(y)

    if hasproperty(model, :pedigree)
        n_animals = model.pedigree.n
        A_inv = Matrix(inverse_relationship_matrix(model.pedigree))
    else
        n_animals = n
        A_inv = I(n_animals)
    end

    p = size(model.X, 2)

    # Initialize parameters
    σ²_a = get_genetic_variance(model)
    σ²_e = get_residual_variance(model)
    β = zeros(p)
    u = zeros(n_animals)

    # Storage for samples (after burn-in, with thinning)
    n_stored = (sampler.n_samples) ÷ sampler.thin
    samples = Dict{Symbol, Array{Float64}}(
        :σ²_a => zeros(n_stored),
        :σ²_e => zeros(n_stored),
        :β => zeros(p, n_stored),
        :u => zeros(n_animals, n_stored)
    )

    sample_idx = 0

    for iter in 1:n_iter
        # Update fixed effects (β)
        β = sample_fixed_effects(model, y, u, σ²_e)

        # Update breeding values (u)
        u = sample_breeding_values(model, y, β, σ²_a, σ²_e, A_inv)

        # Update genetic variance (σ²_a)
        σ²_a = sample_genetic_variance(u, A_inv, sampler.priors[:σ²_a])

        # Update residual variance (σ²_e)
        resid = compute_residuals(model, y, β, u)
        σ²_e = sample_residual_variance(resid, n, p, sampler.priors[:σ²_e])

        # Store samples (after burn-in, with thinning)
        if iter > sampler.burn_in && (iter - sampler.burn_in) % sampler.thin == 0
            sample_idx += 1
            samples[:σ²_a][sample_idx] = σ²_a
            samples[:σ²_e][sample_idx] = σ²_e
            samples[:β][:, sample_idx] = β
            samples[:u][:, sample_idx] = u
        end

        if sampler.verbose && iter % 1000 == 0
            @printf("Gibbs iter %5d: σ²_a = %.4f, σ²_e = %.4f\n", iter, σ²_a, σ²_e)
        end
    end

    # Compute posterior summaries
    summary = posterior_summary(samples)

    return (samples=samples, summary=summary)
end

"""
    sample_fixed_effects(model, y, u, σ²_e)

Sample fixed effects from full conditional.

β | y, u, σ²_e ~ N(β̂, (X'X)⁻¹σ²_e)
"""
function sample_fixed_effects(model::AbstractGeneticModel, y::Vector{Float64},
                              u::Vector{Float64}, σ²_e::Float64)
    X = model.X
    Z = hasfield(typeof(model), :Z) ? model.Z : I(length(y))

    # Adjusted observations
    y_adj = y - Z * u

    # Posterior mean and variance
    XtX_inv = inv(X' * X)
    β_hat = XtX_inv * X' * y_adj
    V_β = XtX_inv * σ²_e

    # Sample from multivariate normal
    return β_hat + cholesky(Symmetric(V_β)).L * randn(length(β_hat))
end

"""
    sample_breeding_values(model, y, β, σ²_a, σ²_e, A_inv)

Sample breeding values from full conditional.

u | y, β, σ²_a, σ²_e ~ N(û, C_uu⁻¹)
"""
function sample_breeding_values(model::AbstractGeneticModel, y::Vector{Float64},
                                β::Vector{Float64}, σ²_a::Float64, σ²_e::Float64,
                                A_inv::Matrix{Float64})
    X = model.X
    Z = hasfield(typeof(model), :Z) ? model.Z : I(length(y))
    q = size(A_inv, 1)

    α = σ²_e / σ²_a

    # Adjusted observations
    y_adj = y - X * β

    # Posterior precision and mean
    C_uu = Z' * Z / σ²_e + A_inv * α / σ²_e
    r_u = Z' * y_adj / σ²_e

    # Solve for posterior mean
    u_hat = C_uu \ r_u

    # Sample using Cholesky
    try
        L = cholesky(Symmetric(C_uu))
        z = randn(q)
        return u_hat + L.L' \ z
    catch
        # If Cholesky fails, just return posterior mean
        return u_hat
    end
end

"""
    sample_genetic_variance(u, A_inv, prior)

Sample genetic variance from full conditional.

σ²_a | u ~ Inv-χ²(df + q, (scale + u'A⁻¹u)/(df + q))
"""
function sample_genetic_variance(u::Vector{Float64}, A_inv::Matrix{Float64}, prior)
    q = length(u)
    df_prior = prior.df
    scale_prior = prior.scale

    # Posterior parameters
    df_post = df_prior + q
    scale_post = scale_prior + u' * A_inv * u

    # Sample from scaled inverse chi-squared
    return scale_post / rand(Chisq(df_post))
end

"""
    sample_residual_variance(resid, n, p, prior)

Sample residual variance from full conditional.

σ²_e | e ~ Inv-χ²(df + n - p, (scale + e'e)/(df + n - p))
"""
function sample_residual_variance(resid::Vector{Float64}, n::Int, p::Int, prior)
    df_prior = prior.df
    scale_prior = prior.scale

    # Posterior parameters
    df_post = df_prior + n - p
    scale_post = scale_prior + resid' * resid

    # Sample from scaled inverse chi-squared
    return scale_post / rand(Chisq(df_post))
end

"""
    compute_residuals(model, y, β, u)

Compute model residuals.
"""
function compute_residuals(model::AbstractGeneticModel, y::Vector{Float64},
                          β::Vector{Float64}, u::Vector{Float64})
    X = model.X
    Z = hasfield(typeof(model), :Z) ? model.Z : I(length(y))
    return y - X * β - Z * u
end

"""
    posterior_summary(samples::Dict)

Compute posterior summary statistics from MCMC samples.
"""
function posterior_summary(samples::Dict)
    summary = Dict{Symbol, NamedTuple}()

    for (param, values) in samples
        if values isa Vector
            summary[param] = (
                mean = mean(values),
                std = std(values),
                median = median(values),
                lower_95 = quantile(values, 0.025),
                upper_95 = quantile(values, 0.975)
            )
        elseif values isa Matrix
            n_params = size(values, 1)
            means = vec(mean(values, dims=2))
            stds = vec(std(values, dims=2))
            summary[param] = (
                mean = means,
                std = stds,
                median = [median(values[i, :]) for i in 1:n_params],
                lower_95 = [quantile(values[i, :], 0.025) for i in 1:n_params],
                upper_95 = [quantile(values[i, :], 0.975) for i in 1:n_params]
            )
        end
    end

    return summary
end

"""
    geweke_diagnostic(samples::Vector{Float64}; frac1=0.1, frac2=0.5)

Compute Geweke convergence diagnostic.

Compares means of first and last portions of the chain.
"""
function geweke_diagnostic(samples::Vector{Float64}; frac1::Float64=0.1, frac2::Float64=0.5)
    n = length(samples)
    n1 = Int(floor(frac1 * n))
    n2 = Int(floor(frac2 * n))

    first_portion = samples[1:n1]
    last_portion = samples[(n-n2+1):n]

    mean1 = mean(first_portion)
    mean2 = mean(last_portion)
    var1 = var(first_portion) / n1
    var2 = var(last_portion) / n2

    z = (mean1 - mean2) / sqrt(var1 + var2)

    return (z_score = z, p_value = 2 * (1 - cdf(Normal(), abs(z))))
end

"""
    effective_sample_size(samples::Vector{Float64})

Compute effective sample size accounting for autocorrelation.
"""
function effective_sample_size(samples::Vector{Float64})
    n = length(samples)

    # Compute autocorrelations
    max_lag = min(n - 1, 100)
    acf = zeros(max_lag + 1)

    samples_centered = samples .- mean(samples)
    var_samples = var(samples)

    for lag in 0:max_lag
        acf[lag + 1] = mean(samples_centered[1:(n-lag)] .* samples_centered[(lag+1):n]) / var_samples
    end

    # Sum of autocorrelations (using initial positive sequence estimator)
    sum_acf = 1.0
    for lag in 1:max_lag
        if acf[lag + 1] + acf[min(lag + 2, max_lag + 1)] > 0
            sum_acf += 2 * acf[lag + 1]
        else
            break
        end
    end

    return n / sum_acf
end
