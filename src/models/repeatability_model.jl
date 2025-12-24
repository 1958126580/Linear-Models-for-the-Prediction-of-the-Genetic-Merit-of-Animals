# =============================================================================
# Repeatability Model (BLUP)
# =============================================================================
#
# This file implements the Repeatability Model for traits with multiple
# records per animal. The model separates the animal's genetic effect from
# permanent environmental effects.
#
# Applications include:
# - Multiple lactation records in dairy cattle
# - Multiple fleece weights in sheep
# - Repeated performance measures
#
# Reference: Mrode & Pocrnic (2024), Chapter 7
#            Henderson (1984), Chapter 8
# =============================================================================

"""
    RepeatabilityModel

BLUP Repeatability Model for repeated records.

# Model
    y = Xβ + Za + Wp + e

where:
- y: Vector of observations (n × 1)
- X: Design matrix for fixed effects (n × p)
- β: Vector of fixed effects (p × 1)
- Z: Design matrix for animal genetic effects (n × q)
- a: Vector of animal breeding values (q × 1)
- W: Design matrix for permanent environmental effects (n × q)
- p: Vector of permanent environmental effects (q × 1)
- e: Vector of residuals (n × 1)

# Distributional Assumptions
- a ~ N(0, Aσ²_a)   Additive genetic effects
- p ~ N(0, Iσ²_pe)  Permanent environmental effects
- e ~ N(0, Iσ²_e)   Temporary environmental effects

# Variance Components
- σ²_a: Additive genetic variance
- σ²_pe: Permanent environmental variance
- σ²_e: Residual (temporary environmental) variance
- σ²_p = σ²_a + σ²_pe + σ²_e: Phenotypic variance
- t = (σ²_a + σ²_pe) / σ²_p: Repeatability

# Fields
- `y::Vector{Float64}`: Observations
- `X::Matrix{Float64}`: Fixed effects design matrix
- `Z::Matrix{Float64}`: Animal effects design matrix
- `W::Matrix{Float64}`: Permanent environmental effects design matrix
- `pedigree::Pedigree`: Animal pedigree
- `animal_ids::Vector{Int}`: Animal identifiers
- `σ²_a::Float64`: Additive genetic variance
- `σ²_pe::Float64`: Permanent environmental variance
- `σ²_e::Float64`: Residual variance

# Example
```julia
# Mrode Example 7.1: Multiple lactation records
ped = Pedigree([...])

y = [201, 280, 150, 200, 160, 190, 180, 250, 285, 300]  # Lactation yields
animal_of_record = [4, 4, 5, 5, 6, 6, 7, 8, 8, 8]       # Animal for each record

model = RepeatabilityModel(
    y = y,
    X = X,
    animal_of_record = animal_of_record,
    pedigree = ped,
    σ²_a = 40.0,
    σ²_pe = 15.0,
    σ²_e = 45.0
)

solution = solve(model)
```

# Reference
Mrode & Pocrnic (2024), Chapter 7
Henderson (1984), Chapter 8
"""
mutable struct RepeatabilityModel <: AbstractGeneticModel
    y::Vector{Float64}
    X::Matrix{Float64}
    Z::Matrix{Float64}
    W::Matrix{Float64}
    pedigree::Pedigree
    animal_ids::Vector{Int}
    σ²_a::Float64
    σ²_pe::Float64
    σ²_e::Float64
    variance_components::VarianceComponents
end

"""
    RepeatabilityModel(; y, X, animal_of_record, pedigree, σ²_a, σ²_pe, σ²_e)

Construct a Repeatability Model for BLUP genetic evaluation.

# Arguments
- `y::Vector`: Observations
- `X::Matrix`: Fixed effects design matrix
- `animal_of_record::Vector{Int}`: Animal ID for each observation
- `pedigree::Pedigree`: Pedigree structure
- `σ²_a::Float64`: Additive genetic variance
- `σ²_pe::Float64`: Permanent environmental variance
- `σ²_e::Float64`: Residual variance
"""
function RepeatabilityModel(; y::Vector, X::Matrix,
                            animal_of_record::Vector{Int},
                            pedigree::Pedigree,
                            σ²_a::Float64, σ²_pe::Float64, σ²_e::Float64)
    n = length(y)
    n_animals = pedigree.n

    @assert size(X, 1) == n "X must have $n rows"
    @assert length(animal_of_record) == n "animal_of_record must have $n elements"

    # Build Z and W matrices (typically identical for repeatability model)
    Z = zeros(n, n_animals)
    W = zeros(n, n_animals)

    for (i, animal) in enumerate(animal_of_record)
        idx = haskey(pedigree.id_map, animal) ? pedigree.id_map[animal] : animal
        Z[i, idx] = 1.0
        W[i, idx] = 1.0
    end

    # Variance components
    vc = VarianceComponents(σ²_a=σ²_a, σ²_e=σ²_e, σ²_pe=σ²_pe)

    return RepeatabilityModel(
        Float64.(y),
        Float64.(X),
        Z,
        W,
        pedigree,
        unique(animal_of_record),
        σ²_a,
        σ²_pe,
        σ²_e,
        vc
    )
end

"""
    RepeatabilityModel(; y, fixed_effects, animal_of_record, pedigree,
                       h², r, σ²_p=nothing)

Simplified Repeatability Model construction.

# Arguments
- `y::Vector`: Observations
- `fixed_effects::Vector{Vector}`: Fixed effect factor levels
- `animal_of_record::Vector{Int}`: Animal ID for each record
- `pedigree::Pedigree`: Pedigree
- `h²::Float64`: Heritability
- `r::Float64`: Repeatability
- `σ²_p::Float64`: Phenotypic variance (optional)
"""
function RepeatabilityModel(; y::Vector, fixed_effects::Vector{<:Vector},
                            animal_of_record::Vector{Int}, pedigree::Pedigree,
                            h²::Float64, r::Float64,
                            σ²_p::Union{Float64, Nothing}=nothing)
    n = length(y)

    @assert r >= h² "Repeatability must be >= heritability"
    @assert r <= 1.0 "Repeatability must be <= 1"

    # Estimate phenotypic variance
    if isnothing(σ²_p)
        σ²_p = var(y)
    end

    # Compute variance components
    σ²_a = h² * σ²_p
    σ²_pe = (r - h²) * σ²_p
    σ²_e = (1 - r) * σ²_p

    # Build X matrix
    X_blocks = Matrix{Float64}[]
    for fe in fixed_effects
        levels = unique(fe)
        n_levels = length(levels)
        level_map = Dict(l => i for (i, l) in enumerate(levels))

        X_fe = zeros(n, n_levels)
        for (i, level) in enumerate(fe)
            X_fe[i, level_map[level]] = 1.0
        end
        push!(X_blocks, X_fe)
    end
    X = hcat(X_blocks...)

    return RepeatabilityModel(
        y = y,
        X = X,
        animal_of_record = animal_of_record,
        pedigree = pedigree,
        σ²_a = σ²_a,
        σ²_pe = σ²_pe,
        σ²_e = σ²_e
    )
end

"""
    setup_mme(model::RepeatabilityModel)

Construct Mixed Model Equations for the Repeatability Model.

# MME Structure
    | X'X     X'Z           X'W      | | β̂ |   | X'y   |
    | Z'X   Z'Z + α₁A⁻¹     Z'W      | | â | = | Z'y   |
    | W'X     W'Z         W'W + α₂I  | | p̂ |   | W'y   |

where:
- α₁ = σ²_e / σ²_a
- α₂ = σ²_e / σ²_pe

# Returns
- `MMESystem`: Complete MME system
"""
function setup_mme(model::RepeatabilityModel)
    X = model.X
    Z = model.Z
    W = model.W
    y = model.y

    n = length(y)
    p = size(X, 2)
    q = size(Z, 2)  # Number of animals (same for Z and W)

    # Variance ratios
    α_a = model.σ²_e / model.σ²_a    # For genetic effects
    α_pe = model.σ²_e / model.σ²_pe  # For permanent environmental effects

    # Compute A⁻¹
    A_inv = inverse_relationship_matrix(model.pedigree)

    # Build coefficient matrix
    total_size = p + q + q
    C = zeros(total_size, total_size)

    # Fixed effects block
    C[1:p, 1:p] = X' * X
    C[1:p, (p+1):(p+q)] = X' * Z
    C[1:p, (p+q+1):end] = X' * W

    # Animal genetic effects block
    C[(p+1):(p+q), 1:p] = Z' * X
    C[(p+1):(p+q), (p+1):(p+q)] = Z' * Z + α_a * Matrix(A_inv)
    C[(p+1):(p+q), (p+q+1):end] = Z' * W

    # Permanent environmental effects block
    C[(p+q+1):end, 1:p] = W' * X
    C[(p+q+1):end, (p+1):(p+q)] = W' * Z
    C[(p+q+1):end, (p+q+1):end] = W' * W + α_pe * I(q)

    # Right-hand side
    r = zeros(total_size)
    r[1:p] = X' * y
    r[(p+1):(p+q)] = Z' * y
    r[(p+q+1):end] = W' * y

    # Effect ranges
    effect_ranges = Dict(
        :fixed => 1:p,
        :animal => (p+1):(p+q),
        :pe => (p+q+1):(p+2q)
    )

    return MMESystem(
        sparse(C),
        r,
        p,
        Dict(:animal => q, :pe => q),
        [:fixed, :animal, :pe],
        effect_ranges,
        Diagonal(ones(n)),
        Dict(:animal => α_a * Matrix(A_inv), :pe => α_pe * I(q))
    )
end

"""
    extract_breeding_values(model::RepeatabilityModel, solutions::Dict)

Extract animal breeding values.
"""
function extract_breeding_values(model::RepeatabilityModel, solutions::Dict)
    return solutions[:animal]
end

"""
    compute_model_residuals(model::RepeatabilityModel, solutions::Dict)

Compute residuals: e = y - Xβ̂ - Zâ - Wp̂
"""
function compute_model_residuals(model::RepeatabilityModel, solutions::Dict)
    β = solutions[:fixed]
    a = solutions[:animal]
    pe = solutions[:pe]

    return model.y - model.X * β - model.Z * a - model.W * pe
end

"""
    predict(model::RepeatabilityModel, solution::ModelSolution;
            include_random::Bool=true, include_pe::Bool=true)

Generate predictions from fitted Repeatability Model.
"""
function predict(model::RepeatabilityModel, solution::ModelSolution;
                 include_random::Bool=true, include_pe::Bool=true)
    β = solution.fixed_effects
    y_pred = model.X * β

    if include_random
        a = solution.breeding_values
        y_pred .+= model.Z * a
    end

    if include_pe && haskey(solution.random_effects, :pe)
        pe = solution.random_effects[:pe]
        y_pred .+= model.W * pe
    end

    return y_pred
end

"""
    get_genetic_variance(model::RepeatabilityModel)

Get additive genetic variance.
"""
function get_genetic_variance(model::RepeatabilityModel)
    return model.σ²_a
end

"""
    get_residual_variance(model::RepeatabilityModel)

Get residual variance.
"""
function get_residual_variance(model::RepeatabilityModel)
    return model.σ²_e
end

"""
    get_observations(model::RepeatabilityModel)

Get observation vector.
"""
function get_observations(model::RepeatabilityModel)
    return model.y
end

# =============================================================================
# Repeatability Model Specific Functions
# =============================================================================

"""
    repeatability(model::RepeatabilityModel)

Compute repeatability from variance components.

t = (σ²_a + σ²_pe) / (σ²_a + σ²_pe + σ²_e)
"""
function repeatability(model::RepeatabilityModel)
    σ²_p = model.σ²_a + model.σ²_pe + model.σ²_e
    return (model.σ²_a + model.σ²_pe) / σ²_p
end

"""
    heritability(model::RepeatabilityModel)

Compute heritability from variance components.

h² = σ²_a / (σ²_a + σ²_pe + σ²_e)
"""
function heritability(model::RepeatabilityModel)
    σ²_p = model.σ²_a + model.σ²_pe + model.σ²_e
    return model.σ²_a / σ²_p
end

"""
    permanent_environment_ratio(model::RepeatabilityModel)

Compute ratio of permanent environmental variance.

c² = σ²_pe / σ²_p
"""
function permanent_environment_ratio(model::RepeatabilityModel)
    σ²_p = model.σ²_a + model.σ²_pe + model.σ²_e
    return model.σ²_pe / σ²_p
end

"""
    record_count(model::RepeatabilityModel, animal)

Count number of records for an animal.
"""
function record_count(model::RepeatabilityModel, animal)
    idx = haskey(model.pedigree.id_map, animal) ? model.pedigree.id_map[animal] : animal
    return Int(sum(model.Z[:, idx]))
end

"""
    repeatability_summary(model::RepeatabilityModel, solution::ModelSolution)

Generate summary of repeatability model results.
"""
function repeatability_summary(model::RepeatabilityModel, solution::ModelSolution)
    n_animals = model.pedigree.n
    ebvs = solution.breeding_values
    pes = haskey(solution.random_effects, :pe) ? solution.random_effects[:pe] : fill(NaN, n_animals)

    # Count records per animal
    records_per_animal = [Int(sum(model.Z[:, i])) for i in 1:n_animals]

    # Get animal IDs
    animal_ids = [model.pedigree.reverse_map[i] for i in 1:n_animals]

    return DataFrame(
        animal = animal_ids,
        n_records = records_per_animal,
        ebv = round.(ebvs, digits=4),
        pe_effect = round.(pes, digits=4),
        total_animal = round.(ebvs .+ pes, digits=4)
    )
end

"""
    yield_deviation(model::RepeatabilityModel, solution::ModelSolution, animal)

Compute yield deviation for an animal.

YD = (Σ_j (y_j - x_j'β̂)) / n_j

where j indexes records for the animal.
"""
function yield_deviation(model::RepeatabilityModel, solution::ModelSolution, animal)
    idx = haskey(model.pedigree.id_map, animal) ? model.pedigree.id_map[animal] : animal

    # Find records for this animal
    record_mask = model.Z[:, idx] .> 0
    n_records = sum(record_mask)

    if n_records == 0
        return NaN
    end

    # Compute adjusted yields
    β = solution.fixed_effects
    y_adj = model.y .- model.X * β

    return mean(y_adj[record_mask])
end

"""
    most_probable_producing_ability(model::RepeatabilityModel, solution::ModelSolution, animal)

Compute Most Probable Producing Ability (MPPA).

MPPA = μ̂ + EBV + PE

Alternatively for animals with records:
MPPA = μ̂ + b*(YD - μ̂) where b = n*t / (1 + (n-1)*t)
"""
function most_probable_producing_ability(model::RepeatabilityModel, solution::ModelSolution, animal)
    idx = haskey(model.pedigree.id_map, animal) ? model.pedigree.id_map[animal] : animal

    ebv = solution.breeding_values[idx]
    pe = haskey(solution.random_effects, :pe) ? solution.random_effects[:pe][idx] : 0.0

    # Overall mean (first fixed effect or average)
    μ = solution.fixed_effects[1]

    return μ + ebv + pe
end
