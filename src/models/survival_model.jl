# =============================================================================
# Survival Analysis Models for Longevity Traits
# =============================================================================
#
# This file implements survival analysis models for analyzing longevity and
# time-to-event data in animal breeding. The primary focus is on the Cox
# proportional hazards model and its extensions.
#
# Reference: Mrode & Pocrnic (2024), Chapter 13
#            Ducrocq & Casella (1996), "A Bayesian analysis of mixed survival models"
#            Schneider et al. (2005), "Survival analysis applied to genetic data"
# =============================================================================

using Distributions
using LinearAlgebra
using Statistics
using Printf

# -----------------------------------------------------------------------------
# Data Structures
# -----------------------------------------------------------------------------

"""
    SurvivalRecord

A single survival/longevity record.

# Fields
- `id::Int`: Animal ID
- `time::Float64`: Observed time (age at culling or censoring)
- `status::Bool`: Event status (true = event/culled, false = censored)
- `covariates::Vector{Float64}`: Time-independent covariates
"""
struct SurvivalRecord
    id::Int
    time::Float64
    status::Bool  # true = event occurred, false = censored
    covariates::Vector{Float64}
end

"""
    SurvivalData

Collection of survival records with metadata.

# Fields
- `records::Vector{SurvivalRecord}`: Individual records
- `n_animals::Int`: Number of animals
- `n_events::Int`: Number of uncensored events
- `n_covariates::Int`: Number of covariates
- `max_time::Float64`: Maximum observed time
"""
struct SurvivalData
    records::Vector{SurvivalRecord}
    n_animals::Int
    n_events::Int
    n_covariates::Int
    max_time::Float64
end

"""
    SurvivalData(ids, times, status, X)

Construct SurvivalData from arrays.
"""
function SurvivalData(ids::Vector{Int}, times::Vector{Float64},
                      status::Vector{Bool}, X::Matrix{Float64})
    n = length(ids)
    @assert length(times) == n
    @assert length(status) == n
    @assert size(X, 1) == n

    records = [SurvivalRecord(ids[i], times[i], status[i], X[i, :]) for i in 1:n]
    n_events = sum(status)
    n_covariates = size(X, 2)
    max_time = maximum(times)

    return SurvivalData(records, n, n_events, n_covariates, max_time)
end

# -----------------------------------------------------------------------------
# Weibull Baseline Hazard
# -----------------------------------------------------------------------------

"""
    WeibullHazard

Weibull baseline hazard function: h₀(t) = ρλ(λt)^(ρ-1)

# Fields
- `ρ::Float64`: Shape parameter (ρ > 1: increasing hazard, ρ < 1: decreasing)
- `λ::Float64`: Scale parameter
"""
mutable struct WeibullHazard
    ρ::Float64  # Shape
    λ::Float64  # Scale
end

WeibullHazard() = WeibullHazard(1.0, 0.01)

"""
    baseline_hazard(h::WeibullHazard, t)

Compute Weibull baseline hazard at time t.
"""
function baseline_hazard(h::WeibullHazard, t::Float64)
    return h.ρ * h.λ * (h.λ * t)^(h.ρ - 1)
end

"""
    cumulative_hazard(h::WeibullHazard, t)

Compute cumulative Weibull hazard: H₀(t) = (λt)^ρ
"""
function cumulative_hazard(h::WeibullHazard, t::Float64)
    return (h.λ * t)^h.ρ
end

"""
    log_baseline_hazard(h::WeibullHazard, t)

Compute log of baseline hazard.
"""
function log_baseline_hazard(h::WeibullHazard, t::Float64)
    return log(h.ρ) + log(h.λ) + (h.ρ - 1) * log(h.λ * t)
end

# -----------------------------------------------------------------------------
# Cox Proportional Hazards Model
# -----------------------------------------------------------------------------

"""
    CoxModel

Cox proportional hazards model for survival analysis.

The hazard function is: h(t | x, u) = h₀(t) × exp(x'β + u)

where:
- h₀(t) is the baseline hazard (Weibull parameterization)
- x'β are fixed effects (e.g., herd-year-season)
- u is the additive genetic effect (sire or animal)

# Fields
- `data::SurvivalData`: Survival data
- `pedigree::Pedigree`: Pedigree for genetic effects
- `baseline::WeibullHazard`: Baseline hazard specification
- `σ²_u::Float64`: Genetic variance (on log-hazard scale)
- `model_type::Symbol`: :sire or :animal
"""
mutable struct CoxModel <: AbstractGeneticModel
    data::SurvivalData
    pedigree::Pedigree
    baseline::WeibullHazard
    σ²_u::Float64
    model_type::Symbol  # :sire or :animal
end

"""
    CoxModel(data, pedigree; σ²_u=0.1, model_type=:sire)

Construct a Cox proportional hazards model.
"""
function CoxModel(data::SurvivalData, pedigree::Pedigree;
                  σ²_u::Float64=0.1, model_type::Symbol=:sire)
    baseline = WeibullHazard()
    return CoxModel(data, pedigree, baseline, σ²_u, model_type)
end

# -----------------------------------------------------------------------------
# Log-Likelihood and Derivatives
# -----------------------------------------------------------------------------

"""
    cox_log_likelihood(model::CoxModel, β, u)

Compute log-likelihood for Cox model.

For subject i with event indicator δ_i:
log L = Σᵢ δᵢ [log h₀(tᵢ) + x'ᵢβ + uᵢ] - Σᵢ H₀(tᵢ)exp(x'ᵢβ + uᵢ)
"""
function cox_log_likelihood(model::CoxModel, β::Vector{Float64}, u::Vector{Float64})
    data = model.data
    h = model.baseline

    loglik = 0.0
    for rec in data.records
        η = dot(rec.covariates, β) + u[rec.id]
        exp_η = exp(η)

        if rec.status  # Event occurred
            loglik += log_baseline_hazard(h, rec.time) + η
        end
        loglik -= cumulative_hazard(h, rec.time) * exp_η
    end

    return loglik
end

"""
    cox_partial_log_likelihood(model::CoxModel, β)

Compute Cox partial likelihood (marginal over baseline hazard).

log L_partial = Σᵢ δᵢ [x'ᵢβ - log(Σⱼ∈R(tᵢ) exp(x'ⱼβ))]

where R(t) is the risk set at time t.
"""
function cox_partial_log_likelihood(model::CoxModel, β::Vector{Float64})
    data = model.data

    # Sort by time
    order = sortperm([r.time for r in data.records])
    sorted_records = data.records[order]

    loglik = 0.0
    n = length(sorted_records)

    # Compute risk set sums efficiently
    for i in 1:n
        rec = sorted_records[i]
        if rec.status
            η_i = dot(rec.covariates, β)

            # Risk set at time t_i
            risk_sum = 0.0
            for j in i:n  # All subjects still at risk
                η_j = dot(sorted_records[j].covariates, β)
                risk_sum += exp(η_j)
            end

            loglik += η_i - log(risk_sum)
        end
    end

    return loglik
end

# -----------------------------------------------------------------------------
# Estimation via Gibbs Sampling
# -----------------------------------------------------------------------------

"""
    SurvivalMCMCOptions

Options for survival model MCMC estimation.
"""
@kwdef struct SurvivalMCMCOptions
    n_iterations::Int = 10000
    burnin::Int = 2000
    thin::Int = 10
    verbose::Bool = false
end

"""
    SurvivalMCMCResult

Results from survival model MCMC estimation.

# Fields
- `β::Vector{Float64}`: Posterior mean fixed effects
- `u::Vector{Float64}`: Posterior mean genetic effects (EBVs)
- `σ²_u::Float64`: Posterior mean genetic variance
- `ρ::Float64`: Posterior mean Weibull shape
- `λ::Float64`: Posterior mean Weibull scale
- `samples::Dict`: All MCMC samples
"""
struct SurvivalMCMCResult
    β::Vector{Float64}
    u::Vector{Float64}
    σ²_u::Float64
    ρ::Float64
    λ::Float64
    samples::Dict{Symbol, Any}
end

"""
    fit_survival_model(model::CoxModel; options=SurvivalMCMCOptions())

Fit survival model using Gibbs sampling.

# Algorithm (per iteration)
1. Sample β | rest using Metropolis-Hastings
2. Sample u | rest from multivariate normal (with A-inverse)
3. Sample σ²_u | u from inverse chi-square
4. Sample Weibull parameters | rest using Metropolis-Hastings
"""
function fit_survival_model(model::CoxModel; options::SurvivalMCMCOptions=SurvivalMCMCOptions())
    data = model.data
    ped = model.pedigree
    n = data.n_animals
    p = data.n_covariates

    # Get A-inverse
    A_inv = Matrix(inverse_relationship_matrix(ped))
    n_genetic = size(A_inv, 1)

    # Initialize parameters
    β = zeros(p)
    u = zeros(n_genetic)
    σ²_u = model.σ²_u
    ρ = model.baseline.ρ
    λ = model.baseline.λ

    # Proposal standard deviations (tuned during burnin)
    σ_β = fill(0.1, p)
    σ_ρ = 0.1
    σ_λ = 0.001

    # Storage
    n_samples = div(options.n_iterations - options.burnin, options.thin)
    β_samples = zeros(n_samples, p)
    u_samples = zeros(n_samples, n_genetic)
    σ²_u_samples = zeros(n_samples)
    ρ_samples = zeros(n_samples)
    λ_samples = zeros(n_samples)

    sample_idx = 0

    # Acceptance counters
    accept_β = zeros(Int, p)
    accept_ρ = 0
    accept_λ = 0

    for iter in 1:options.n_iterations
        # Update baseline hazard in model
        model.baseline.ρ = ρ
        model.baseline.λ = λ

        # ------- Sample β using Metropolis-Hastings -------
        for j in 1:p
            β_prop = copy(β)
            β_prop[j] = β[j] + σ_β[j] * randn()

            loglik_curr = cox_log_likelihood(model, β, u)
            loglik_prop = cox_log_likelihood(model, β_prop, u)

            log_accept = loglik_prop - loglik_curr

            if log(rand()) < log_accept
                β[j] = β_prop[j]
                accept_β[j] += 1
            end
        end

        # ------- Sample u from conditional posterior -------
        # u | rest ~ N(μ_u, Σ_u)
        # This is a simplified update assuming conjugate prior
        for i in 1:n_genetic
            # Get animals with this genetic effect
            animal_indices = findall(r -> r.id == i, data.records)

            if isempty(animal_indices)
                # No data: sample from prior
                prior_var = σ²_u / (A_inv[i, i] + 1e-6)
                prior_mean = 0.0
                u[i] = rand(Normal(prior_mean, sqrt(prior_var)))
            else
                # Has data: simplified Metropolis update
                u_prop = u[i] + 0.1 * randn()

                u_curr = copy(u)
                u_test = copy(u)
                u_test[i] = u_prop

                loglik_curr = cox_log_likelihood(model, β, u_curr)
                loglik_prop = cox_log_likelihood(model, β, u_test)

                # Prior ratio
                log_prior_ratio = -0.5 * (u_prop^2 - u[i]^2) * A_inv[i, i] / σ²_u

                if log(rand()) < (loglik_prop - loglik_curr + log_prior_ratio)
                    u[i] = u_prop
                end
            end
        end

        # ------- Sample σ²_u from inverse chi-square -------
        # σ²_u | u ~ Inv-χ²(ν + n, (νS + u'A⁻¹u) / (ν + n))
        ν_prior = 4.0
        S_prior = 0.1
        ν_post = ν_prior + n_genetic
        S_post = (ν_prior * S_prior + dot(u, A_inv * u)) / ν_post
        σ²_u = S_post * ν_post / rand(Chisq(ν_post))

        # ------- Sample Weibull ρ using Metropolis-Hastings -------
        ρ_prop = ρ + σ_ρ * randn()
        if ρ_prop > 0.01  # Ensure positive
            model_prop = deepcopy(model)
            model_prop.baseline.ρ = ρ_prop

            loglik_curr = cox_log_likelihood(model, β, u)
            loglik_prop = cox_log_likelihood(model_prop, β, u)

            # Prior: ρ ~ Gamma(1, 1) => log-prior = -ρ
            log_prior_ratio = -(ρ_prop - ρ)

            if log(rand()) < (loglik_prop - loglik_curr + log_prior_ratio)
                ρ = ρ_prop
                accept_ρ += 1
            end
        end

        # ------- Sample Weibull λ using Metropolis-Hastings -------
        λ_prop = λ + σ_λ * randn()
        if λ_prop > 0.0001  # Ensure positive
            model_prop = deepcopy(model)
            model_prop.baseline.λ = λ_prop

            loglik_curr = cox_log_likelihood(model, β, u)
            loglik_prop = cox_log_likelihood(model_prop, β, u)

            if log(rand()) < (loglik_prop - loglik_curr)
                λ = λ_prop
                accept_λ += 1
            end
        end

        # Store samples after burnin
        if iter > options.burnin && mod(iter - options.burnin, options.thin) == 0
            sample_idx += 1
            β_samples[sample_idx, :] .= β
            u_samples[sample_idx, :] .= u
            σ²_u_samples[sample_idx] = σ²_u
            ρ_samples[sample_idx] = ρ
            λ_samples[sample_idx] = λ
        end

        # Adapt proposal SDs during burnin
        if iter <= options.burnin && mod(iter, 100) == 0
            for j in 1:p
                rate = accept_β[j] / 100
                if rate < 0.2
                    σ_β[j] *= 0.8
                elseif rate > 0.5
                    σ_β[j] *= 1.2
                end
                accept_β[j] = 0
            end
        end

        if options.verbose && mod(iter, 1000) == 0
            @printf("Survival Iter %5d: ρ = %.3f, λ = %.5f, σ²_u = %.4f\n",
                    iter, ρ, λ, σ²_u)
        end
    end

    # Compute posterior means
    β_mean = vec(mean(β_samples, dims=1))
    u_mean = vec(mean(u_samples, dims=1))
    σ²_u_mean = mean(σ²_u_samples)
    ρ_mean = mean(ρ_samples)
    λ_mean = mean(λ_samples)

    samples = Dict{Symbol, Any}(
        :β => β_samples,
        :u => u_samples,
        :σ²_u => σ²_u_samples,
        :ρ => ρ_samples,
        :λ => λ_samples
    )

    return SurvivalMCMCResult(β_mean, u_mean, σ²_u_mean, ρ_mean, λ_mean, samples)
end

# -----------------------------------------------------------------------------
# Sire Model for Survival
# -----------------------------------------------------------------------------

"""
    SireSurvivalModel

Sire model for survival analysis.

The model is: h(t | x, s) = h₀(t) × exp(x'β + s)

where s is the sire effect with s ~ N(0, Aσ²_s)
and heritability h² = 4σ²_s / (σ²_s + π²/3) for log-logistic baseline.
"""
struct SireSurvivalModel <: AbstractGeneticModel
    data::SurvivalData
    sire_pedigree::Pedigree
    baseline::WeibullHazard
    σ²_s::Float64
end

"""
    SireSurvivalModel(data, sires, sire_ped; σ²_s=0.05)

Construct sire survival model.

# Arguments
- `data::SurvivalData`: Survival data
- `sires::Vector{Int}`: Sire ID for each animal
- `sire_ped::Pedigree`: Pedigree among sires
"""
function SireSurvivalModel(data::SurvivalData, sires::Vector{Int},
                           sire_ped::Pedigree; σ²_s::Float64=0.05)
    baseline = WeibullHazard()
    return SireSurvivalModel(data, sire_ped, baseline, σ²_s)
end

# -----------------------------------------------------------------------------
# Heritability on Underlying Scale
# -----------------------------------------------------------------------------

"""
    survival_heritability(σ²_u, σ²_e=π²/3; model=:weibull)

Compute heritability from log-scale variance components.

For proportional hazards with Weibull baseline:
- The residual variance on log-time scale is π²/(6ρ²) for Weibull
- For log-logistic: σ²_e = π²/3

# Arguments
- `σ²_u::Float64`: Genetic variance on log-hazard scale
- `σ²_e::Float64`: Residual variance (default π²/3 for log-logistic)
- `model::Symbol`: Baseline hazard type

# Returns
Heritability on underlying liability scale.
"""
function survival_heritability(σ²_u::Float64; σ²_e::Float64=π^2/3, model::Symbol=:weibull)
    return σ²_u / (σ²_u + σ²_e)
end

"""
    sire_to_additive_variance(σ²_s)

Convert sire variance to additive genetic variance.

For sire model: σ²_a = 4σ²_s
"""
function sire_to_additive_variance(σ²_s::Float64)
    return 4 * σ²_s
end

# -----------------------------------------------------------------------------
# Kaplan-Meier Survival Curve
# -----------------------------------------------------------------------------

"""
    kaplan_meier(times, status)

Compute Kaplan-Meier survival curve.

# Returns
- `times::Vector{Float64}`: Event times
- `survival::Vector{Float64}`: Survival probabilities S(t)
- `se::Vector{Float64}`: Standard errors (Greenwood's formula)
"""
function kaplan_meier(times::Vector{Float64}, status::Vector{Bool})
    n = length(times)

    # Sort by time
    order = sortperm(times)
    t_sorted = times[order]
    δ_sorted = status[order]

    # Get unique event times
    event_times = unique(t_sorted[δ_sorted])
    sort!(event_times)

    km_times = Float64[0.0]
    km_survival = Float64[1.0]
    km_se = Float64[0.0]

    S = 1.0
    var_log_S = 0.0

    for t in event_times
        # Number at risk just before time t
        at_risk = sum(t_sorted .>= t)

        # Number of events at time t
        d = sum((t_sorted .== t) .& δ_sorted)

        # Kaplan-Meier update
        if at_risk > 0
            S *= (at_risk - d) / at_risk

            # Greenwood's formula for variance
            if at_risk > d
                var_log_S += d / (at_risk * (at_risk - d))
            end
        end

        push!(km_times, t)
        push!(km_survival, S)
        push!(km_se, S * sqrt(var_log_S))
    end

    return (times=km_times, survival=km_survival, se=km_se)
end

# -----------------------------------------------------------------------------
# Relative Risk and Breeding Values
# -----------------------------------------------------------------------------

"""
    relative_risk(u)

Convert breeding value on log-hazard scale to relative risk.

RR = exp(u)

A relative risk of 1.1 means 10% higher risk of culling.
"""
relative_risk(u::Float64) = exp(u)

"""
    expected_survival_time(u, baseline::WeibullHazard)

Compute expected survival time for animal with EBV u.

For Weibull: E[T] = Γ(1 + 1/ρ) / (λ × exp(u/ρ))
"""
function expected_survival_time(u::Float64, baseline::WeibullHazard)
    ρ, λ = baseline.ρ, baseline.λ
    return gamma(1 + 1/ρ) / (λ * exp(u / ρ))
end

# -----------------------------------------------------------------------------
# Model Comparison
# -----------------------------------------------------------------------------

"""
    survival_dic(result::SurvivalMCMCResult, model::CoxModel)

Compute Deviance Information Criterion for survival model.

DIC = D̄ + pD

where D̄ is posterior mean deviance and pD is effective number of parameters.
"""
function survival_dic(result::SurvivalMCMCResult, model::CoxModel)
    # Compute deviance at posterior means
    model.baseline.ρ = result.ρ
    model.baseline.λ = result.λ

    D_mean = -2 * cox_log_likelihood(model, result.β, result.u)

    # Compute mean deviance from samples
    n_samples = size(result.samples[:β], 1)
    D_samples = zeros(n_samples)

    for s in 1:n_samples
        β_s = result.samples[:β][s, :]
        u_s = result.samples[:u][s, :]
        ρ_s = result.samples[:ρ][s]
        λ_s = result.samples[:λ][s]

        model.baseline.ρ = ρ_s
        model.baseline.λ = λ_s

        D_samples[s] = -2 * cox_log_likelihood(model, β_s, u_s)
    end

    D_bar = mean(D_samples)
    pD = D_bar - D_mean  # Effective number of parameters

    return (DIC=D_bar + pD, pD=pD, D_bar=D_bar)
end

# -----------------------------------------------------------------------------
# Prediction and Reliability
# -----------------------------------------------------------------------------

"""
    predict_survival(result::SurvivalMCMCResult, t, x, animal_id)

Predict survival probability at time t for animal with covariates x.

S(t | x, u) = exp(-H₀(t) × exp(x'β + u))
"""
function predict_survival(result::SurvivalMCMCResult, t::Float64,
                          x::Vector{Float64}, animal_id::Int)
    β = result.β
    u = animal_id <= length(result.u) ? result.u[animal_id] : 0.0

    h = WeibullHazard(result.ρ, result.λ)
    H0 = cumulative_hazard(h, t)

    η = dot(x, β) + u
    S = exp(-H0 * exp(η))

    return S
end

"""
    ebv_reliability_survival(result::SurvivalMCMCResult, animal_id)

Compute reliability of EBV for survival model.

Uses posterior variance from MCMC samples.
"""
function ebv_reliability_survival(result::SurvivalMCMCResult, animal_id::Int)
    u_samples = result.samples[:u][:, animal_id]
    σ²_u = result.σ²_u

    # Posterior variance
    pev = var(u_samples)

    # Reliability = 1 - PEV/σ²_u
    rel = max(0.0, 1 - pev / σ²_u)

    return rel
end

# -----------------------------------------------------------------------------
# Summary Function
# -----------------------------------------------------------------------------

"""
    summarize_survival(result::SurvivalMCMCResult)

Print summary of survival model results.
"""
function summarize_survival(result::SurvivalMCMCResult)
    println("=" ^ 60)
    println("Survival Model Summary")
    println("=" ^ 60)

    println("\nWeibull Baseline Hazard:")
    @printf("  Shape (ρ): %.4f\n", result.ρ)
    @printf("  Scale (λ): %.6f\n", result.λ)

    println("\nVariance Components:")
    @printf("  Genetic variance (σ²_u): %.4f\n", result.σ²_u)

    h2 = survival_heritability(result.σ²_u)
    @printf("  Heritability (h²): %.4f\n", h2)

    println("\nFixed Effects:")
    for (i, β) in enumerate(result.β)
        @printf("  β[%d]: %.4f\n", i, β)
    end

    println("\nTop 10 Animals by EBV (lowest risk):")
    order = sortperm(result.u)
    for i in 1:min(10, length(order))
        j = order[i]
        rr = relative_risk(result.u[j])
        @printf("  Animal %4d: EBV = %7.4f, RR = %.3f\n", j, result.u[j], rr)
    end

    println("=" ^ 60)
end
