# =============================================================================
# Threshold Model for Categorical Traits
# =============================================================================
#
# This file implements the threshold model for analyzing categorical/binary
# traits using an underlying liability scale.
#
# Applications include:
# - Calving difficulty (dystocia)
# - Disease resistance (sick/healthy)
# - Fertility (pregnant/open)
# - Survival (alive/dead)
#
# Reference: Mrode & Pocrnic (2024), Chapter 13
#            Gianola & Foulley (1983), "Sire evaluation for ordered categorical data"
# =============================================================================

"""
    ThresholdModel

Threshold model for categorical trait analysis.

# Model
    l = Xβ + Zu + e

where:
- l: Underlying liability (unobserved continuous variable)
- y: Observed category (determined by thresholds on l)
- For binary: y = 1 if l > τ, y = 0 otherwise

# Categories
For J categories, there are J-1 thresholds τ₁ < τ₂ < ... < τ_{J-1}
    y = j if τ_{j-1} < l ≤ τ_j

# Estimation
Uses iterative algorithms:
- Gibbs sampling (Bayesian)
- EM algorithm
- Newton-Raphson/Fisher scoring

# Fields
- `y::Vector{Int}`: Observed categories (1, 2, ..., J)
- `X::Matrix{Float64}`: Fixed effects design matrix
- `Z::Matrix{Float64}`: Random effects design matrix
- `pedigree::Pedigree`: Pedigree
- `n_categories::Int`: Number of categories
- `thresholds::Vector{Float64}`: Threshold values (J-1 thresholds)
- `σ²_a::Float64`: Additive genetic variance (on liability scale)

# Reference
Mrode & Pocrnic (2024), Chapter 13
"""
mutable struct ThresholdModel <: AbstractGeneticModel
    y::Vector{Int}
    X::Matrix{Float64}
    Z::Matrix{Float64}
    pedigree::Pedigree
    n_categories::Int
    thresholds::Vector{Float64}
    σ²_a::Float64
    σ²_e::Float64
    liability::Vector{Float64}
    variance_components::VarianceComponents
end

"""
    ThresholdModel(; y, X, pedigree, n_categories=2, σ²_a=1.0)

Construct a Threshold Model.

For identification, residual variance is fixed at 1.0 and first threshold at 0.
"""
function ThresholdModel(; y::Vector{Int}, X::Matrix,
                        pedigree::Pedigree,
                        n_categories::Int=2,
                        σ²_a::Float64=1.0,
                        animal_ids::Vector{Int}=Int[])
    n = length(y)
    n_animals = pedigree.n

    @assert all(1 .<= y .<= n_categories) "Categories must be 1 to $n_categories"
    @assert size(X, 1) == n "X must have $n rows"

    # Build Z matrix
    if isempty(animal_ids)
        animal_ids = collect(1:n)
    end

    Z = zeros(n, n_animals)
    for (i, animal) in enumerate(animal_ids)
        idx = haskey(pedigree.id_map, animal) ? pedigree.id_map[animal] : animal
        Z[i, idx] = 1.0
    end

    # Initialize thresholds (J-1 thresholds for J categories)
    # First threshold fixed at 0 for identification
    if n_categories == 2
        thresholds = [0.0]
    else
        thresholds = collect(range(-2, 2, length=n_categories-1))
        thresholds[1] = 0.0  # Fix first threshold
    end

    # Residual variance fixed at 1 for identification
    σ²_e = 1.0

    # Initialize liability
    liability = zeros(n)
    for i in 1:n
        # Initialize at category midpoint on standard normal
        if n_categories == 2
            liability[i] = y[i] == 1 ? -0.5 : 0.5
        else
            liability[i] = thresholds[min(y[i], n_categories-1)]
        end
    end

    vc = VarianceComponents(σ²_a=σ²_a, σ²_e=σ²_e)

    return ThresholdModel(
        y,
        Float64.(X),
        Z,
        pedigree,
        n_categories,
        thresholds,
        σ²_a,
        σ²_e,
        liability,
        vc
    )
end

"""
    setup_mme(model::ThresholdModel)

Construct MME for Threshold Model (on liability scale).

Same structure as animal model but with liability as response.
"""
function setup_mme(model::ThresholdModel)
    X = model.X
    Z = model.Z
    l = model.liability

    n = length(l)
    p = size(X, 2)
    q = size(Z, 2)

    α = model.σ²_e / model.σ²_a
    A_inv = Matrix(inverse_relationship_matrix(model.pedigree))

    # Build coefficient matrix
    total_size = p + q
    C = zeros(total_size, total_size)

    C[1:p, 1:p] = X' * X
    C[1:p, (p+1):end] = X' * Z
    C[(p+1):end, 1:p] = Z' * X
    C[(p+1):end, (p+1):end] = Z' * Z + α * A_inv

    # RHS (using current liability estimates)
    r = zeros(total_size)
    r[1:p] = X' * l
    r[(p+1):end] = Z' * l

    effect_ranges = Dict(:fixed => 1:p, :animal => (p+1):(p+q))

    return MMESystem(
        sparse(C),
        r,
        p,
        Dict(:animal => q),
        [:fixed, :animal],
        effect_ranges,
        Diagonal(ones(n)),
        Dict(:animal => α * A_inv)
    )
end

"""
    sample_liability!(model::ThresholdModel, solutions::Dict)

Sample liabilities from truncated normal distribution.

For observation i in category j:
    l_i ~ TN(μ_i, 1, τ_{j-1}, τ_j)

where μ_i = x_i'β + z_i'u
"""
function sample_liability!(model::ThresholdModel, solutions::Dict)
    β = solutions[:fixed]
    u = solutions[:animal]

    μ = model.X * β + model.Z * u

    for i in 1:length(model.y)
        cat = model.y[i]

        # Get truncation bounds
        if cat == 1
            lower = -Inf
            upper = model.thresholds[1]
        elseif cat == model.n_categories
            lower = model.thresholds[end]
            upper = Inf
        else
            lower = model.thresholds[cat-1]
            upper = model.thresholds[cat]
        end

        # Sample from truncated normal
        model.liability[i] = sample_truncated_normal(μ[i], model.σ²_e, lower, upper)
    end
end

"""
    sample_truncated_normal(μ::Float64, σ²::Float64, lower::Float64, upper::Float64)

Sample from truncated normal distribution using inverse CDF method.
"""
function sample_truncated_normal(μ::Float64, σ²::Float64, lower::Float64, upper::Float64)
    σ = sqrt(σ²)
    d = Normal(μ, σ)

    # CDF values at bounds
    Φ_lower = lower == -Inf ? 0.0 : cdf(d, lower)
    Φ_upper = upper == Inf ? 1.0 : cdf(d, upper)

    # Sample uniform on (Φ_lower, Φ_upper) and invert
    u = Φ_lower + rand() * (Φ_upper - Φ_lower)

    return quantile(d, clamp(u, 1e-10, 1-1e-10))
end

"""
    estimate_threshold_model!(model::ThresholdModel; n_iter=1000, burn_in=100)

Estimate threshold model using Gibbs sampling.
"""
function estimate_threshold_model!(model::ThresholdModel; n_iter::Int=1000, burn_in::Int=100)
    # Storage for samples
    n_animals = model.pedigree.n
    p = size(model.X, 2)

    β_samples = zeros(p, n_iter)
    u_samples = zeros(n_animals, n_iter)

    for iter in 1:n_iter
        # Update MME with current liabilities
        mme = setup_mme(model)

        # Solve MME
        θ, _ = solve_mme(mme)
        solutions = extract_solutions(θ, mme)

        # Sample new liabilities
        sample_liability!(model, solutions)

        # Store samples
        β_samples[:, iter] = solutions[:fixed]
        u_samples[:, iter] = solutions[:animal]
    end

    # Posterior means (after burn-in)
    β_mean = mean(β_samples[:, (burn_in+1):end], dims=2)
    u_mean = mean(u_samples[:, (burn_in+1):end], dims=2)

    return (β=vec(β_mean), u=vec(u_mean))
end

"""
    extract_breeding_values(model::ThresholdModel, solutions::Dict)

Extract breeding values (on liability scale).
"""
function extract_breeding_values(model::ThresholdModel, solutions::Dict)
    return solutions[:animal]
end

"""
    compute_model_residuals(model::ThresholdModel, solutions::Dict)

Compute residuals on liability scale.
"""
function compute_model_residuals(model::ThresholdModel, solutions::Dict)
    β = solutions[:fixed]
    u = solutions[:animal]
    return model.liability - model.X * β - model.Z * u
end

"""
    get_genetic_variance(model::ThresholdModel)

Get genetic variance.
"""
function get_genetic_variance(model::ThresholdModel)
    return model.σ²_a
end

"""
    get_residual_variance(model::ThresholdModel)

Get residual variance.
"""
function get_residual_variance(model::ThresholdModel)
    return model.σ²_e
end

"""
    get_observations(model::ThresholdModel)

Get observations.
"""
function get_observations(model::ThresholdModel)
    return Float64.(model.y)
end

"""
    liability_to_probability(l::Float64, thresholds::Vector{Float64})

Convert liability to category probabilities.
"""
function liability_to_probability(l::Float64, thresholds::Vector{Float64})
    n_cat = length(thresholds) + 1
    probs = zeros(n_cat)

    # P(Y = 1) = Φ(τ₁ - l)
    probs[1] = cdf(Normal(0, 1), thresholds[1] - l)

    # P(Y = j) = Φ(τ_j - l) - Φ(τ_{j-1} - l)
    for j in 2:(n_cat-1)
        probs[j] = cdf(Normal(0, 1), thresholds[j] - l) -
                   cdf(Normal(0, 1), thresholds[j-1] - l)
    end

    # P(Y = J) = 1 - Φ(τ_{J-1} - l)
    probs[n_cat] = 1 - cdf(Normal(0, 1), thresholds[end] - l)

    return probs
end

"""
    heritability_liability(model::ThresholdModel)

Compute heritability on liability scale.

h² = σ²_a / (σ²_a + σ²_e)
"""
function heritability_liability(model::ThresholdModel)
    return model.σ²_a / (model.σ²_a + model.σ²_e)
end

"""
    heritability_observed(model::ThresholdModel, incidence::Float64)

Compute heritability on observed scale.

h²_obs = h²_liab * z² / (p(1-p))

where z is the height of the normal density at the threshold
and p is the incidence (proportion in higher category).
"""
function heritability_observed(model::ThresholdModel, incidence::Float64)
    h²_liab = heritability_liability(model)

    # Height of normal density at threshold
    τ = quantile(Normal(0, 1), 1 - incidence)
    z = pdf(Normal(0, 1), τ)

    return h²_liab * z^2 / (incidence * (1 - incidence))
end
