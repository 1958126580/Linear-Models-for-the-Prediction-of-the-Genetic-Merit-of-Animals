# =============================================================================
# Multivariate (Multi-trait) Animal Model
# =============================================================================
#
# This file implements the multivariate animal model for simultaneous
# analysis of multiple correlated traits. The multivariate approach:
# - Increases accuracy when traits are genetically correlated
# - Handles missing records for some traits
# - Estimates genetic and residual (co)variances between traits
#
# Reference: Mrode & Pocrnic (2024), Chapter 5
#            Henderson & Quaas (1976), "Multiple trait evaluation"
# =============================================================================

"""
    MultivariateModel

BLUP Multivariate (multi-trait) Animal Model.

# Model (for t traits)
    y = Xβ + Za + e

where y is the stacked vector of observations sorted by trait within animal:
    y = [y₁₁, y₁₂, ..., y₁ₜ, y₂₁, ..., yₙₜ]

or sorted by animal within trait (depending on data structure).

# Distributional Assumptions
    a ~ N(0, G₀ ⊗ A)
    e ~ N(0, R₀ ⊗ I)

where:
- G₀: t × t genetic (co)variance matrix between traits
- R₀: t × t residual (co)variance matrix between traits
- A: Numerator relationship matrix
- ⊗: Kronecker product

# Fields
- `y::Vector{Float64}`: Stacked observations
- `X::Matrix{Float64}`: Fixed effects design matrix
- `Z::Matrix{Float64}`: Random effects design matrix
- `pedigree::Pedigree`: Animal pedigree
- `n_traits::Int`: Number of traits
- `trait_ids::Vector{Int}`: Trait identifier for each observation
- `animal_ids::Vector{Int}`: Animal identifier for each observation
- `G0::Matrix{Float64}`: Genetic (co)variance matrix
- `R0::Matrix{Float64}`: Residual (co)variance matrix

# Example
```julia
# Mrode Example 5.1: Two-trait analysis
ped = Pedigree([...])

# Stacked observations (trait 1 for animals 4,5, trait 2 for animals 4,5,6)
y = [4.5, 2.9, 6.8, 5.0, 7.2]
trait = [1, 1, 2, 2, 2]
animal = [4, 5, 4, 5, 6]

G0 = [20.0 18.0; 18.0 40.0]  # Genetic covariance
R0 = [40.0 11.0; 11.0 30.0]  # Residual covariance

model = MultivariateModel(
    y = y,
    trait = trait,
    animal = animal,
    fixed_effects = [(sex, [1,1,1,2,2])],  # Sex for each obs
    pedigree = ped,
    G0 = G0,
    R0 = R0
)

solution = solve(model)
```

# Reference
Mrode & Pocrnic (2024), Chapter 5
Henderson & Quaas (1976)
"""
mutable struct MultivariateModel <: AbstractGeneticModel
    y::Vector{Float64}
    X::Matrix{Float64}
    Z::Matrix{Float64}
    pedigree::Pedigree
    n_traits::Int
    trait_ids::Vector{Int}
    animal_ids::Vector{Int}
    G0::Matrix{Float64}
    R0::Matrix{Float64}
    missing_pattern::Vector{Vector{Bool}}
    variance_components::VarianceComponents
end

"""
    MultivariateModel(; y, trait, animal, fixed_effects, pedigree, G0, R0)

Construct a Multivariate Animal Model.
"""
function MultivariateModel(; y::Vector, trait::Vector{Int}, animal::Vector{Int},
                           fixed_effects::Vector{Tuple{Symbol, Vector}},
                           pedigree::Pedigree, G0::Matrix, R0::Matrix)
    n = length(y)
    n_animals = pedigree.n
    n_traits = size(G0, 1)

    @assert size(G0) == size(R0) "G0 and R0 must have same dimensions"
    @assert length(trait) == n "trait vector must have $n elements"
    @assert length(animal) == n "animal vector must have $n elements"

    # Build X matrix
    X_blocks = Matrix{Float64}[]
    for (name, levels) in fixed_effects
        @assert length(levels) == n "Fixed effect levels must have $n elements"
        unique_levels = unique(levels)
        n_levels = length(unique_levels)
        level_map = Dict(l => i for (i, l) in enumerate(unique_levels))

        X_fe = zeros(n, n_levels)
        for (i, level) in enumerate(levels)
            X_fe[i, level_map[level]] = 1.0
        end
        push!(X_blocks, X_fe)
    end
    X = hcat(X_blocks...)

    # Build Z matrix for multivariate structure
    # Each observation links to (animal, trait) combination
    Z = zeros(n, n_animals * n_traits)
    for (i, (a, t)) in enumerate(zip(animal, trait))
        a_idx = haskey(pedigree.id_map, a) ? pedigree.id_map[a] : a
        col_idx = (t - 1) * n_animals + a_idx
        Z[i, col_idx] = 1.0
    end

    # Determine missing pattern (which animals have which traits)
    missing_pattern = [falses(n_traits) for _ in 1:n_animals]
    for (a, t) in zip(animal, trait)
        a_idx = haskey(pedigree.id_map, a) ? pedigree.id_map[a] : a
        missing_pattern[a_idx][t] = true
    end

    vc = VarianceComponents(σ²_a=G0, σ²_e=R0)

    return MultivariateModel(
        Float64.(y),
        Float64.(X),
        Z,
        pedigree,
        n_traits,
        trait,
        animal,
        Float64.(G0),
        Float64.(R0),
        missing_pattern,
        vc
    )
end

"""
    setup_mme(model::MultivariateModel)

Construct MME for the Multivariate Model.

# MME Structure
    | X'R⁻¹X    X'R⁻¹Z    | | β̂ |   | X'R⁻¹y |
    | Z'R⁻¹X  Z'R⁻¹Z+G⁻¹  | | â | = | Z'R⁻¹y |

where:
    G⁻¹ = G₀⁻¹ ⊗ A⁻¹
    R⁻¹ depends on missing value pattern
"""
function setup_mme(model::MultivariateModel)
    X = model.X
    Z = model.Z
    y = model.y

    n = length(y)
    p = size(X, 2)
    n_animals = model.pedigree.n
    t = model.n_traits
    q = n_animals * t  # Total random effect levels

    # Compute G⁻¹ = G₀⁻¹ ⊗ A⁻¹
    G0_inv = inv(model.G0)
    A_inv = Matrix(inverse_relationship_matrix(model.pedigree))
    G_inv = kron(G0_inv, A_inv)

    # Build R⁻¹ (accounting for missing values)
    R0_inv = inv(model.R0)
    # Simplified: assume complete data for now
    R_diag = kron(I(n ÷ t + 1), R0_inv)

    # For now, use simplified R structure
    R_inv = Diagonal(ones(n))  # Will be refined for missing data

    # Build coefficient matrix
    XtRinv = X' * R_inv
    ZtRinv = Z' * R_inv

    C11 = XtRinv * X
    C12 = XtRinv * Z
    C21 = ZtRinv * X
    C22 = ZtRinv * Z + G_inv

    total_size = p + q
    C = zeros(total_size, total_size)
    C[1:p, 1:p] = C11
    C[1:p, (p+1):end] = C12
    C[(p+1):end, 1:p] = C21
    C[(p+1):end, (p+1):end] = C22

    # RHS
    r = zeros(total_size)
    r[1:p] = XtRinv * y
    r[(p+1):end] = ZtRinv * y

    effect_ranges = Dict(
        :fixed => 1:p,
        :animal => (p+1):(p+q)
    )

    return MMESystem(
        sparse(C),
        r,
        p,
        Dict(:animal => q),
        [:fixed, :animal],
        effect_ranges,
        R_inv,
        Dict(:animal => G_inv)
    )
end

"""
    extract_breeding_values(model::MultivariateModel, solutions::Dict)

Extract breeding values for each trait.

Returns matrix of EBVs: animals × traits
"""
function extract_breeding_values(model::MultivariateModel, solutions::Dict)
    all_bv = solutions[:animal]
    n_animals = model.pedigree.n
    t = model.n_traits

    # Reshape to animals × traits
    bv_matrix = reshape(all_bv, n_animals, t)

    return vec(bv_matrix)  # Return as vector for compatibility
end

"""
    compute_model_residuals(model::MultivariateModel, solutions::Dict)

Compute residuals.
"""
function compute_model_residuals(model::MultivariateModel, solutions::Dict)
    β = solutions[:fixed]
    a = solutions[:animal]

    return model.y - model.X * β - model.Z * a
end

"""
    get_genetic_variance(model::MultivariateModel)

Get genetic variance (returns G0 for multivariate).
"""
function get_genetic_variance(model::MultivariateModel)
    return model.G0[1, 1]  # Return first trait variance
end

"""
    get_residual_variance(model::MultivariateModel)

Get residual variance.
"""
function get_residual_variance(model::MultivariateModel)
    return model.R0[1, 1]
end

"""
    get_observations(model::MultivariateModel)

Get observation vector.
"""
function get_observations(model::MultivariateModel)
    return model.y
end

# =============================================================================
# Multivariate Model Specific Functions
# =============================================================================

"""
    genetic_correlation(model::MultivariateModel, trait1::Int, trait2::Int)

Compute genetic correlation between two traits.

r_g = σ_g12 / √(σ²_g1 × σ²_g2)
"""
function genetic_correlation(model::MultivariateModel, trait1::Int, trait2::Int)
    return model.G0[trait1, trait2] / sqrt(model.G0[trait1, trait1] * model.G0[trait2, trait2])
end

"""
    phenotypic_correlation(model::MultivariateModel, trait1::Int, trait2::Int)

Compute phenotypic correlation between two traits.
"""
function phenotypic_correlation(model::MultivariateModel, trait1::Int, trait2::Int)
    P0 = model.G0 + model.R0
    return P0[trait1, trait2] / sqrt(P0[trait1, trait1] * P0[trait2, trait2])
end

"""
    residual_correlation(model::MultivariateModel, trait1::Int, trait2::Int)

Compute residual correlation between two traits.
"""
function residual_correlation(model::MultivariateModel, trait1::Int, trait2::Int)
    return model.R0[trait1, trait2] / sqrt(model.R0[trait1, trait1] * model.R0[trait2, trait2])
end

"""
    heritability_by_trait(model::MultivariateModel)

Compute heritability for each trait.
"""
function heritability_by_trait(model::MultivariateModel)
    t = model.n_traits
    P0 = model.G0 + model.R0
    return [model.G0[i, i] / P0[i, i] for i in 1:t]
end

"""
    ebv_by_trait(model::MultivariateModel, solution::ModelSolution, animal)

Get EBVs for all traits for a specific animal.
"""
function ebv_by_trait(model::MultivariateModel, solution::ModelSolution, animal)
    idx = haskey(model.pedigree.id_map, animal) ? model.pedigree.id_map[animal] : animal
    n_animals = model.pedigree.n
    t = model.n_traits

    # Extract EBVs for this animal across all traits
    ebvs = Float64[]
    for trait in 1:t
        bv_idx = (trait - 1) * n_animals + idx
        push!(ebvs, solution.breeding_values[bv_idx])
    end

    return ebvs
end

"""
    multivariate_summary(model::MultivariateModel, solution::ModelSolution)

Generate summary of multivariate model results.
"""
function multivariate_summary(model::MultivariateModel, solution::ModelSolution)
    n_animals = model.pedigree.n
    t = model.n_traits

    # Reshape breeding values
    all_bv = haskey(solution.random_effects, :animal) ?
             solution.random_effects[:animal] :
             solution.breeding_values

    bv_matrix = reshape(all_bv, n_animals, t)

    # Build DataFrame
    df = DataFrame(animal = [model.pedigree.reverse_map[i] for i in 1:n_animals])

    for trait in 1:t
        df[!, Symbol("ebv_trait_$trait")] = round.(bv_matrix[:, trait], digits=4)
    end

    return df
end

"""
    selection_index_multivariate(model::MultivariateModel, weights::Vector{Float64})

Compute selection index combining multiple traits.

I = Σᵢ wᵢ × EBVᵢ

# Arguments
- `model::MultivariateModel`: The model
- `weights::Vector{Float64}`: Economic weights for each trait

# Returns
- Function that computes index value for a given solution and animal
"""
function selection_index_multivariate(model::MultivariateModel, weights::Vector{Float64})
    @assert length(weights) == model.n_traits "Weights must match number of traits"

    function compute_index(solution::ModelSolution, animal)
        ebvs = ebv_by_trait(model, solution, animal)
        return sum(weights .* ebvs)
    end

    return compute_index
end
