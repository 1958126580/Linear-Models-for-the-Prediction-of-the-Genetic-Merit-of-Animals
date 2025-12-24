# =============================================================================
# Base Model Infrastructure
# =============================================================================
#
# This file provides the base infrastructure for all genetic evaluation models
# in the package, including common functions, dispatching mechanisms, and
# model validation utilities.
#
# Reference: Mrode & Pocrnic (2024), Chapters 3-12
# =============================================================================

"""
    ModelConfig

Configuration parameters for model fitting.

# Fields
- `check_data::Bool`: Validate input data
- `check_convergence::Bool`: Verify solver convergence
- `compute_reliability::Bool`: Compute reliabilities after solving
- `compute_residuals::Bool`: Compute model residuals
- `store_mme::Bool`: Store MME system in solution object
- `verbose::Bool`: Print progress information
"""
@kwdef struct ModelConfig
    check_data::Bool = true
    check_convergence::Bool = true
    compute_reliability::Bool = true
    compute_residuals::Bool = true
    store_mme::Bool = false
    verbose::Bool = false
end

# =============================================================================
# Generic Model Interface
# =============================================================================

"""
    setup_mme(model::AbstractGeneticModel)

Construct Mixed Model Equations for a genetic model.

This is the primary dispatch point for building MME from different model types.
Each model type should implement its own method.

# Returns
- `MMESystem`: Complete MME system ready for solving
"""
function setup_mme(model::AbstractGeneticModel)
    error("setup_mme not implemented for $(typeof(model))")
end

"""
    solve(model::AbstractGeneticModel;
          options::SolverOptions=SolverOptions(),
          config::ModelConfig=ModelConfig())

Solve a genetic model and return complete results.

This is the main entry point for fitting genetic models. It:
1. Validates input data (if config.check_data)
2. Constructs the MME system
3. Solves the MME using specified solver
4. Computes derived quantities (reliabilities, residuals)
5. Packages results into ModelSolution object

# Arguments
- `model::AbstractGeneticModel`: The model to solve
- `options::SolverOptions`: Solver configuration
- `config::ModelConfig`: Model fitting configuration

# Returns
- `ModelSolution`: Complete solution with all derived quantities

# Example
```julia
model = AnimalModel(y, X, Z, pedigree, σ²_a=20.0, σ²_e=40.0)
solution = solve(model)

# Access results
solution.breeding_values     # EBVs
solution.reliabilities       # Reliabilities
solution.fixed_effects       # Fixed effect estimates
```

# Reference
Mrode & Pocrnic (2024), Chapter 3
"""
function solve(model::AbstractGeneticModel;
               options::SolverOptions=SolverOptions(),
               config::ModelConfig=ModelConfig())

    # Validate input data
    if config.check_data
        validate_model(model)
    end

    if config.verbose
        println("Setting up Mixed Model Equations...")
    end

    # Setup MME
    mme = setup_mme(model)

    if config.verbose
        diag = coefficient_matrix_diagnostics(mme)
        println("MME System: $(diag.dimension) equations, density = $(round(diag.density * 100, digits=2))%")
        println("Solving using $(options.method) method...")
    end

    # Solve MME
    θ, convergence = solve_mme(mme, options=options)

    # Check convergence
    if config.check_convergence && !convergence.converged
        @warn "Solver did not converge within $(convergence.iterations) iterations. " *
              "Final residual: $(convergence.final_residual)"
    end

    if config.verbose && convergence.converged
        println("Converged in $(convergence.iterations) iterations ($(round(convergence.time_elapsed, digits=3))s)")
    end

    # Extract solutions
    solutions = extract_solutions(θ, mme)
    fixed_effects = solutions[:fixed]

    # Get breeding values
    bv = extract_breeding_values(model, solutions)

    # Compute reliabilities
    if config.compute_reliability
        rel = compute_model_reliability(model, mme, θ)
    else
        rel = Float64[]
    end

    # Compute PEV
    pev = compute_model_pev(model, mme, θ)

    # Compute residuals
    if config.compute_residuals
        resid = compute_model_residuals(model, solutions)
    else
        resid = Float64[]
    end

    # Compute log-likelihood
    ll = compute_log_likelihood(model, mme, θ)

    # Build solution object
    return ModelSolution(
        model,
        fixed_effects,
        solutions,
        bv,
        rel,
        pev,
        resid,
        convergence,
        ll,
        config.store_mme ? mme.C : nothing,
        config.store_mme ? mme.r : nothing
    )
end

"""
    validate_model(model::AbstractGeneticModel)

Validate model specification and input data.

Checks:
- Dimension consistency
- Missing values
- Variance components > 0
- Relationship matrix validity

# Throws
- `ArgumentError`: If validation fails
"""
function validate_model(model::AbstractGeneticModel)
    # Base implementation - override in specific models
    return true
end

"""
    extract_breeding_values(model::AbstractGeneticModel, solutions::Dict)

Extract breeding values from solution dictionary.

Override in specific models to handle model-specific random effects.
"""
function extract_breeding_values(model::AbstractGeneticModel, solutions::Dict)
    # Default: look for :animal or :random effect
    if haskey(solutions, :animal)
        return solutions[:animal]
    elseif haskey(solutions, :random)
        return solutions[:random]
    else
        return Float64[]
    end
end

"""
    compute_model_reliability(model::AbstractGeneticModel, mme::MMESystem, θ::Vector)

Compute reliabilities for breeding values.

Override in specific models for model-specific calculations.
"""
function compute_model_reliability(model::AbstractGeneticModel, mme::MMESystem, θ::Vector)
    # Get genetic variance from model
    σ²_a = get_genetic_variance(model)

    if σ²_a > 0
        return compute_reliability(mme, θ, σ²_a)
    else
        return Float64[]
    end
end

"""
    compute_model_pev(model::AbstractGeneticModel, mme::MMESystem, θ::Vector)

Compute prediction error variance for breeding values.
"""
function compute_model_pev(model::AbstractGeneticModel, mme::MMESystem, θ::Vector)
    n = size(mme.C, 1)
    if n < 2000
        return compute_pev(mme, θ, invert_full=true)
    else
        return compute_pev(mme, θ, invert_full=false)
    end
end

"""
    compute_model_residuals(model::AbstractGeneticModel, solutions::Dict)

Compute model residuals: e = y - Xβ̂ - Σ Zû

Override in specific models.
"""
function compute_model_residuals(model::AbstractGeneticModel, solutions::Dict)
    # Default implementation - override in specific models
    return Float64[]
end

"""
    compute_log_likelihood(model::AbstractGeneticModel, mme::MMESystem, θ::Vector)

Compute log-likelihood at solution.

Used for model comparison (AIC, BIC) and REML estimation.
"""
function compute_log_likelihood(model::AbstractGeneticModel, mme::MMESystem, θ::Vector)
    # Residual log-likelihood calculation
    n = length(get_observations(model))
    p = mme.n_fixed

    # Residual sum of squares
    y = get_observations(model)
    residuals = compute_model_residuals(model, extract_solutions(θ, mme))

    if isempty(residuals)
        return NaN
    end

    σ²_e = get_residual_variance(model)
    rss = sum(residuals.^2)

    # Log-likelihood (REML)
    # -2 log L = (n-p) log(σ²_e) + rss/σ²_e + log|C|
    ll = -0.5 * ((n - p) * log(σ²_e) + rss / σ²_e)

    return ll
end

"""
    get_genetic_variance(model::AbstractGeneticModel)

Get additive genetic variance from model.
"""
function get_genetic_variance(model::AbstractGeneticModel)
    if hasproperty(model, :σ²_a)
        return model.σ²_a
    elseif hasproperty(model, :variance_components)
        return model.variance_components.σ²_a
    else
        return 1.0
    end
end

"""
    get_residual_variance(model::AbstractGeneticModel)

Get residual variance from model.
"""
function get_residual_variance(model::AbstractGeneticModel)
    if hasproperty(model, :σ²_e)
        return model.σ²_e
    elseif hasproperty(model, :variance_components)
        return model.variance_components.σ²_e
    else
        return 1.0
    end
end

"""
    get_observations(model::AbstractGeneticModel)

Get observation vector from model.
"""
function get_observations(model::AbstractGeneticModel)
    if hasproperty(model, :y)
        return model.y
    elseif hasproperty(model, :observations)
        return model.observations
    else
        error("Cannot find observations in model")
    end
end

# =============================================================================
# Model Comparison and Information Criteria
# =============================================================================

"""
    aic(solution::ModelSolution)

Compute Akaike Information Criterion.

AIC = -2 log L + 2k

where k is the number of estimated parameters.

# Reference
Mrode & Pocrnic (2024), Chapter 11
"""
function aic(solution::ModelSolution)
    ll = solution.log_likelihood
    if isnan(ll)
        return NaN
    end

    # Count parameters
    k = length(solution.fixed_effects)
    for (name, effects) in solution.random_effects
        if name != :fixed
            k += 1  # Each random effect contributes one variance component
        end
    end

    return -2 * ll + 2 * k
end

"""
    bic(solution::ModelSolution, n::Int)

Compute Bayesian Information Criterion.

BIC = -2 log L + k log(n)

where k is the number of parameters and n is the sample size.
"""
function bic(solution::ModelSolution, n::Int)
    ll = solution.log_likelihood
    if isnan(ll)
        return NaN
    end

    k = length(solution.fixed_effects) + length(solution.random_effects) - 1
    return -2 * ll + k * log(n)
end

# =============================================================================
# Prediction and Inference
# =============================================================================

"""
    predict(model::AbstractGeneticModel, solution::ModelSolution;
            include_random::Bool=true)

Generate predictions from fitted model.

ŷ = Xβ̂ + Zû (if include_random=true)
ŷ = Xβ̂     (if include_random=false)

# Arguments
- `model::AbstractGeneticModel`: The fitted model
- `solution::ModelSolution`: Model solution
- `include_random::Bool`: Include random effects in prediction

# Returns
- `Vector{Float64}`: Predicted values
"""
function predict(model::AbstractGeneticModel, solution::ModelSolution;
                 include_random::Bool=true)
    # Base implementation - should be overridden
    error("predict not implemented for $(typeof(model))")
end

"""
    genetic_trend(solution::ModelSolution, birth_years::Vector{Int})

Compute genetic trend by birth year.

# Arguments
- `solution::ModelSolution`: Model solution with EBVs
- `birth_years::Vector{Int}`: Birth year for each animal

# Returns
- `DataFrame`: Year, mean EBV, std EBV, count
"""
function genetic_trend(solution::ModelSolution, birth_years::Vector{Int})
    ebvs = solution.breeding_values
    @assert length(ebvs) == length(birth_years) "EBV and birth year vectors must match"

    df = DataFrame(year=birth_years, ebv=ebvs)
    trend = combine(
        groupby(df, :year),
        :ebv => mean => :mean_ebv,
        :ebv => std => :std_ebv,
        :ebv => length => :count
    )
    sort!(trend, :year)

    return trend
end

"""
    top_animals(solution::ModelSolution, n::Int=10; ids::Vector{Int}=Int[])

Get top n animals by EBV.

# Arguments
- `solution::ModelSolution`: Model solution
- `n::Int`: Number of top animals to return
- `ids::Vector{Int}`: Optional animal IDs (defaults to 1:length(EBV))

# Returns
- `DataFrame`: Animal ID, EBV, reliability, rank
"""
function top_animals(solution::ModelSolution, n::Int=10; ids::Vector{Int}=Int[])
    ebvs = solution.breeding_values
    rels = solution.reliabilities

    if isempty(ids)
        ids = collect(1:length(ebvs))
    end

    # Create results
    df = DataFrame(
        id = ids,
        ebv = ebvs,
        reliability = isempty(rels) ? fill(NaN, length(ids)) : rels
    )

    # Sort by EBV (descending)
    sort!(df, :ebv, rev=true)

    # Add rank
    df.rank = 1:nrow(df)

    return first(df, min(n, nrow(df)))
end

# =============================================================================
# Model Diagnostics
# =============================================================================

"""
    model_diagnostics(solution::ModelSolution)

Compute comprehensive model diagnostics.

# Returns
- `NamedTuple` with:
  - `residual_stats`: Mean, SD, min, max of residuals
  - `normality_test`: Shapiro-Wilk test for residual normality
  - `ebv_stats`: Statistics of breeding values
  - `reliability_stats`: Statistics of reliabilities
  - `convergence`: Solver convergence information
"""
function model_diagnostics(solution::ModelSolution)
    residuals = solution.residuals
    ebvs = solution.breeding_values
    rels = solution.reliabilities

    return (
        residual_stats = isempty(residuals) ? nothing : (
            mean = mean(residuals),
            std = std(residuals),
            min = minimum(residuals),
            max = maximum(residuals),
            median = median(residuals)
        ),
        ebv_stats = isempty(ebvs) ? nothing : (
            mean = mean(ebvs),
            std = std(ebvs),
            min = minimum(ebvs),
            max = maximum(ebvs),
            range = maximum(ebvs) - minimum(ebvs)
        ),
        reliability_stats = isempty(rels) ? nothing : (
            mean = mean(rels),
            min = minimum(rels),
            max = maximum(rels)
        ),
        convergence = solution.convergence
    )
end

"""
    residual_plot_data(solution::ModelSolution)

Generate data for residual diagnostic plots.

# Returns
- `NamedTuple` with data for:
  - Residuals vs. fitted values
  - Q-Q plot
  - Histogram of residuals
"""
function residual_plot_data(solution::ModelSolution)
    residuals = solution.residuals

    if isempty(residuals)
        return nothing
    end

    # Standardized residuals
    std_resid = (residuals .- mean(residuals)) ./ std(residuals)

    # Q-Q plot data
    n = length(std_resid)
    theoretical_quantiles = [quantile(Normal(), (i - 0.5) / n) for i in 1:n]
    sorted_residuals = sort(std_resid)

    return (
        residuals = residuals,
        std_residuals = std_resid,
        theoretical_quantiles = theoretical_quantiles,
        sample_quantiles = sorted_residuals
    )
end

# =============================================================================
# Pretty Printing for Models
# =============================================================================

"""
    print_summary(solution::ModelSolution)

Print formatted summary of model solution.
"""
function print_summary(solution::ModelSolution)
    println("=" ^ 60)
    println("Model Solution Summary")
    println("=" ^ 60)
    println()

    # Model type
    println("Model: ", typeof(solution.model).name.name)
    println()

    # Convergence
    conv = solution.convergence
    println("Convergence:")
    println("  Status:      ", conv.converged ? "Converged" : "NOT CONVERGED")
    println("  Iterations:  ", conv.iterations)
    println("  Residual:    ", @sprintf("%.4e", conv.final_residual))
    println("  Time:        ", @sprintf("%.3f", conv.time_elapsed), " seconds")
    println()

    # Fixed effects
    println("Fixed Effects ($(length(solution.fixed_effects)) parameters):")
    for (i, β) in enumerate(solution.fixed_effects)
        println("  β[$i] = ", @sprintf("%10.4f", β))
    end
    println()

    # Breeding values summary
    if !isempty(solution.breeding_values)
        ebvs = solution.breeding_values
        println("Breeding Values ($(length(ebvs)) animals):")
        println("  Mean:    ", @sprintf("%10.4f", mean(ebvs)))
        println("  Std:     ", @sprintf("%10.4f", std(ebvs)))
        println("  Min:     ", @sprintf("%10.4f", minimum(ebvs)))
        println("  Max:     ", @sprintf("%10.4f", maximum(ebvs)))
        println()
    end

    # Reliability summary
    if !isempty(solution.reliabilities)
        rels = solution.reliabilities
        println("Reliabilities:")
        println("  Mean:    ", @sprintf("%10.4f", mean(rels)))
        println("  Min:     ", @sprintf("%10.4f", minimum(rels)))
        println("  Max:     ", @sprintf("%10.4f", maximum(rels)))
        println()
    end

    # Log-likelihood
    if !isnan(solution.log_likelihood)
        println("Log-likelihood: ", @sprintf("%.4f", solution.log_likelihood))
    end

    println("=" ^ 60)
end
