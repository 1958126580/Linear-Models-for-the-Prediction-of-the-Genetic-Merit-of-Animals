# =============================================================================
# Fixed Effects Models
# =============================================================================
#
# This file implements fixed effects models for genetic evaluation, serving
# as the foundation for mixed models. Fixed effects typically include:
# - Contemporary groups (herd-year-season)
# - Sex and age effects
# - Genetic groups for base population animals
#
# Reference: Mrode & Pocrnic (2024), Chapter 3
#            Henderson (1984), "Applications of Linear Models in Animal Breeding"
# =============================================================================

"""
    FixedEffectsModel

Fixed effects linear model for genetic evaluation.

# Model
    y = Xβ + e

where:
- y: Vector of observations
- X: Design matrix for fixed effects
- β: Vector of fixed effect parameters
- e: Vector of residuals ~ N(0, Iσ²_e)

# Fields
- `y::Vector{Float64}`: Observations
- `X::Matrix{Float64}`: Design matrix
- `effect_names::Vector{Symbol}`: Names of fixed effects
- `effect_levels::Dict{Symbol, Vector}`: Levels for each factor effect
- `σ²_e::Float64`: Residual variance

# Construction
```julia
# From design matrix
model = FixedEffectsModel(y, X, σ²_e=40.0)

# From factor data
model = FixedEffectsModel(
    y = observations,
    factors = [(:herd, herd_codes), (:sex, sex_codes)],
    σ²_e = 40.0
)
```

# Reference
Mrode & Pocrnic (2024), Chapter 3, Section 3.2
"""
mutable struct FixedEffectsModel <: AbstractGeneticModel
    y::Vector{Float64}
    X::Matrix{Float64}
    effect_names::Vector{Symbol}
    effect_levels::Dict{Symbol, Vector}
    σ²_e::Float64
    weights::Vector{Float64}
end

"""
    FixedEffectsModel(y::Vector, X::Matrix; σ²_e::Float64=1.0, weights::Vector{Float64}=Float64[])

Construct fixed effects model from observations and design matrix.
"""
function FixedEffectsModel(y::Vector, X::Matrix;
                           σ²_e::Float64=1.0,
                           weights::Vector{Float64}=Float64[])
    n = length(y)
    p = size(X, 2)

    @assert size(X, 1) == n "Design matrix rows must match observations"

    if isempty(weights)
        weights = ones(n)
    end

    return FixedEffectsModel(
        Float64.(y),
        Float64.(X),
        [Symbol("β$i") for i in 1:p],
        Dict{Symbol, Vector}(),
        σ²_e,
        Float64.(weights)
    )
end

"""
    FixedEffectsModel(; y::Vector, factors::Vector{Tuple{Symbol, Vector}},
                      covariates::Vector{Tuple{Symbol, Vector}}=Tuple{Symbol, Vector}[],
                      σ²_e::Float64=1.0, include_intercept::Bool=false)

Construct fixed effects model from factor and covariate data.

# Arguments
- `y::Vector`: Observations
- `factors::Vector{Tuple{Symbol, Vector}}`: Factor effects as (name, levels) pairs
- `covariates::Vector{Tuple{Symbol, Vector}}`: Continuous covariates as (name, values) pairs
- `σ²_e::Float64`: Residual variance
- `include_intercept::Bool`: Include intercept column

# Example
```julia
model = FixedEffectsModel(
    y = [4.5, 2.9, 3.9, 3.5, 5.0],
    factors = [(:herd, [1, 1, 2, 2, 2])],
    σ²_e = 40.0
)
```
"""
function FixedEffectsModel(; y::Vector, factors::Vector{Tuple{Symbol, Vector}},
                           covariates::Vector{Tuple{Symbol, Vector}}=Tuple{Symbol, Vector}[],
                           σ²_e::Float64=1.0,
                           include_intercept::Bool=false,
                           weights::Vector{Float64}=Float64[])
    n = length(y)

    # Build design matrix
    X_blocks = Matrix{Float64}[]
    effect_names = Symbol[]
    effect_levels = Dict{Symbol, Vector}()

    # Add intercept if requested
    if include_intercept
        push!(X_blocks, ones(n, 1))
        push!(effect_names, :intercept)
    end

    # Add factor effects
    for (name, levels) in factors
        unique_levels = unique(levels)
        n_levels = length(unique_levels)
        level_map = Dict(l => i for (i, l) in enumerate(unique_levels))

        # Create dummy coding matrix
        X_factor = zeros(n, n_levels)
        for (i, level) in enumerate(levels)
            X_factor[i, level_map[level]] = 1.0
        end

        push!(X_blocks, X_factor)
        push!(effect_names, name)
        effect_levels[name] = unique_levels
    end

    # Add covariates
    for (name, values) in covariates
        @assert length(values) == n "Covariate length must match observations"
        push!(X_blocks, reshape(Float64.(values), n, 1))
        push!(effect_names, name)
    end

    # Combine design matrix
    X = hcat(X_blocks...)

    if isempty(weights)
        weights = ones(n)
    end

    return FixedEffectsModel(
        Float64.(y),
        X,
        effect_names,
        effect_levels,
        σ²_e,
        Float64.(weights)
    )
end

"""
    setup_mme(model::FixedEffectsModel)

Construct normal equations for fixed effects model.

For the model y = Xβ + e:
    X'X β̂ = X'y

With weights W:
    X'WX β̂ = X'Wy

# Returns
- `MMESystem`: Normal equations system
"""
function setup_mme(model::FixedEffectsModel)
    X = model.X
    y = model.y
    n = length(y)
    p = size(X, 2)

    # Build weight matrix
    W = Diagonal(model.weights)

    # Normal equations: X'WX β̂ = X'Wy
    XtW = X' * W
    C = XtW * X
    r = XtW * y

    mme = MMESystem(
        C,
        r,
        p,
        Dict{Symbol, Int}(),
        [:fixed],
        Dict(:fixed => 1:p),
        W,
        Dict{Symbol, AbstractMatrix{Float64}}()
    )

    return mme
end

"""
    solve(model::FixedEffectsModel; options::SolverOptions=SolverOptions())

Solve fixed effects model using ordinary least squares (or weighted LS).

# Returns
- `ModelSolution`: Solution containing parameter estimates and diagnostics
"""
function solve(model::FixedEffectsModel;
               options::SolverOptions=SolverOptions(),
               config::ModelConfig=ModelConfig())
    mme = setup_mme(model)

    # Solve normal equations
    try
        β, convergence = solve_mme(mme, options=options)

        # Compute residuals
        residuals = model.y - model.X * β

        # Compute fitted values and R²
        y_mean = mean(model.y)
        SS_total = sum((model.y .- y_mean).^2)
        SS_residual = sum(residuals.^2)
        R² = 1 - SS_residual / SS_total

        # Estimate σ²_e if not provided
        n = length(model.y)
        p = length(β)
        σ²_e_hat = SS_residual / (n - p)

        return ModelSolution(
            model,
            β,
            Dict(:fixed => β),
            Float64[],  # No breeding values
            Float64[],  # No reliabilities
            Float64[],  # No PEV
            residuals,
            convergence,
            -0.5 * (n * log(2π * model.σ²_e) + SS_residual / model.σ²_e),  # Log-likelihood
            config.store_mme ? mme.C : nothing,
            config.store_mme ? mme.r : nothing
        )
    catch e
        if isa(e, SingularException)
            # Handle rank-deficient X
            @warn "Design matrix is rank deficient. Using generalized inverse."
            β = generalized_inverse(Matrix(mme.C)) * mme.r
            residuals = model.y - model.X * β

            return ModelSolution(
                model,
                β,
                Dict(:fixed => β),
                Float64[],
                Float64[],
                Float64[],
                residuals,
                ConvergenceInfo(true, 1, 0.0, [0.0], 0.0),
                NaN,
                nothing,
                nothing
            )
        else
            rethrow(e)
        end
    end
end

"""
    predict(model::FixedEffectsModel, solution::ModelSolution)

Generate predictions from fitted fixed effects model.

ŷ = Xβ̂
"""
function predict(model::FixedEffectsModel, solution::ModelSolution)
    return model.X * solution.fixed_effects
end

"""
    compute_model_residuals(model::FixedEffectsModel, solutions::Dict)

Compute residuals for fixed effects model.
"""
function compute_model_residuals(model::FixedEffectsModel, solutions::Dict)
    β = solutions[:fixed]
    return model.y - model.X * β
end

"""
    validate_model(model::FixedEffectsModel)

Validate fixed effects model specification.
"""
function validate_model(model::FixedEffectsModel)
    n = length(model.y)
    p = size(model.X, 2)

    # Check dimensions
    @assert size(model.X, 1) == n "Design matrix rows must match observations"
    @assert length(model.weights) == n "Weights must match observations"

    # Check for all-zero columns
    zero_cols = findall(j -> all(iszero, model.X[:, j]), 1:p)
    if !isempty(zero_cols)
        @warn "Design matrix has zero columns at indices: $zero_cols"
    end

    # Check weights
    if any(w -> w < 0, model.weights)
        error("Weights cannot be negative")
    end

    return true
end

"""
    design_matrix_rank(model::FixedEffectsModel)

Check rank of the design matrix and identify dependencies.

# Returns
- `NamedTuple`: (rank, full_rank, dependencies)
"""
function design_matrix_rank(model::FixedEffectsModel)
    X = model.X
    p = size(X, 2)
    r = rank(X)

    if r < p
        # Find dependent columns using SVD
        F = svd(X)
        tol = max(size(X)...) * eps(maximum(F.S))
        null_indices = findall(s -> s < tol, F.S)

        dependencies = []
        for idx in null_indices
            # Columns contributing to null space
            contributing = findall(v -> abs(v) > 0.1, F.Vt[idx, :])
            push!(dependencies, contributing)
        end

        return (rank=r, full_rank=false, dependencies=dependencies)
    else
        return (rank=r, full_rank=true, dependencies=[])
    end
end

"""
    contrast_matrix(model::FixedEffectsModel, effect::Symbol; type::Symbol=:treatment)

Build contrast matrix for a factor effect.

# Contrast Types
- `:treatment`: Compare each level to first level (default)
- `:sum`: Sum-to-zero contrasts
- `:helmert`: Helmert contrasts
- `:deviation`: Deviation from mean

# Returns
- `Matrix{Float64}`: Contrast matrix
"""
function contrast_matrix(model::FixedEffectsModel, effect::Symbol; type::Symbol=:treatment)
    if !haskey(model.effect_levels, effect)
        error("Effect $effect not found in model")
    end

    levels = model.effect_levels[effect]
    k = length(levels)

    if type == :treatment
        # Compare each level to first level
        C = zeros(k, k-1)
        for i in 2:k
            C[i, i-1] = 1.0
            C[1, i-1] = -1.0
        end
        return C

    elseif type == :sum
        # Sum-to-zero contrasts
        C = zeros(k, k-1)
        for i in 1:(k-1)
            C[i, i] = 1.0
            C[k, i] = -1.0
        end
        return C

    elseif type == :helmert
        # Helmert contrasts
        C = zeros(k, k-1)
        for i in 1:(k-1)
            for j in 1:i
                C[j, i] = 1.0 / i
            end
            C[i+1, i] = -1.0
        end
        return C

    elseif type == :deviation
        # Deviation from mean
        C = zeros(k, k-1)
        for i in 1:(k-1)
            C[i, i] = 1.0 - 1.0/k
            for j in (i+1):k
                C[j, i] = -1.0/k
            end
        end
        return C

    else
        error("Unknown contrast type: $type")
    end
end

"""
    estimable_functions(model::FixedEffectsModel, solution::ModelSolution)

Identify estimable linear functions of parameters.

A linear function L'β is estimable if and only if L is in the row space of X.

# Returns
- `NamedTuple`: Information about estimable functions
"""
function estimable_functions(model::FixedEffectsModel, solution::ModelSolution)
    X = model.X
    p = size(X, 2)

    # Get row space basis using SVD
    F = svd(X)
    tol = max(size(X)...) * eps(maximum(F.S))
    rank_X = count(s -> s > tol, F.S)

    # Estimable functions are those in row space of X
    # V[:, 1:rank_X] spans the row space
    row_space_basis = F.V[:, 1:rank_X]

    return (
        rank = rank_X,
        n_estimable = rank_X,
        n_nonestimable = p - rank_X,
        row_space_basis = row_space_basis
    )
end

# =============================================================================
# Genetic Group Effects
# =============================================================================

"""
    GeneticGroupModel

Model with genetic groups for base population animals.

Genetic groups are used when the base population is not homogeneous,
allowing different group means for animals with unknown parents.

# Model
    y = Xβ + Qa + e

where Q assigns animals to genetic groups based on unknown parent origins.

# Reference
Mrode & Pocrnic (2024), Chapter 3, Section 3.7
Westell et al. (1988), "Genetic groups in an animal model"
"""
mutable struct GeneticGroupModel <: AbstractGeneticModel
    y::Vector{Float64}
    X::Matrix{Float64}
    Q::Matrix{Float64}
    pedigree::Pedigree
    group_assignments::Vector{Int}
    n_groups::Int
    σ²_a::Float64
    σ²_e::Float64
end

"""
    GeneticGroupModel(y, X, pedigree; group_by::Symbol=:origin, σ²_a=1.0, σ²_e=1.0)

Construct genetic group model.

# Arguments
- `y::Vector`: Observations
- `X::Matrix`: Fixed effects design matrix
- `pedigree::Pedigree`: Animal pedigree
- `group_by::Symbol`: Grouping criterion (:origin, :generation, :custom)
- `σ²_a::Float64`: Additive genetic variance
- `σ²_e::Float64`: Residual variance
"""
function GeneticGroupModel(y::Vector, X::Matrix, pedigree::Pedigree;
                           group_by::Symbol=:generation,
                           custom_groups::Vector{Int}=Int[],
                           σ²_a::Float64=1.0, σ²_e::Float64=1.0)
    n = pedigree.n

    # Assign animals to groups
    if group_by == :generation
        # Group by generation (common for base animals)
        group_assignments = pedigree.generation .+ 1
    elseif group_by == :custom
        @assert length(custom_groups) == n "Custom groups must match pedigree size"
        group_assignments = custom_groups
    else
        # Default: all base animals in one group
        group_assignments = ones(Int, n)
    end

    n_groups = maximum(group_assignments)

    # Build Q matrix
    # Q[i, g] = expected proportion of genes from group g for animal i
    Q = build_Q_matrix(pedigree, group_assignments, n_groups)

    return GeneticGroupModel(
        Float64.(y),
        Float64.(X),
        Q,
        pedigree,
        group_assignments,
        n_groups,
        σ²_a,
        σ²_e
    )
end

"""
    build_Q_matrix(pedigree::Pedigree, group_assignments::Vector{Int}, n_groups::Int)

Build the Q matrix relating animals to genetic groups.

Q[i, g] = proportion of animal i's genes from group g

For animal i with sire s and dam d:
    Q[i, :] = 0.5 * Q[s, :] + 0.5 * Q[d, :]

For base animals (unknown parents):
    Q[i, g] = 1 if animal i is in group g

# Reference
Mrode & Pocrnic (2024), Chapter 3, Section 3.7
Westell et al. (1988)
"""
function build_Q_matrix(pedigree::Pedigree, group_assignments::Vector{Int}, n_groups::Int)
    n = pedigree.n
    Q = zeros(n, n_groups)

    for i in 1:n
        s = pedigree.sires[i]
        d = pedigree.dams[i]

        if s == 0 && d == 0
            # Base animal - assign to its group
            Q[i, group_assignments[i]] = 1.0
        elseif s == 0
            # Only dam known
            Q[i, :] = 0.5 * Q[d, :]
            Q[i, group_assignments[i]] += 0.5
        elseif d == 0
            # Only sire known
            Q[i, :] = 0.5 * Q[s, :]
            Q[i, group_assignments[i]] += 0.5
        else
            # Both parents known
            Q[i, :] = 0.5 * Q[s, :] + 0.5 * Q[d, :]
        end
    end

    return Q
end
