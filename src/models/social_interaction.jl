# =============================================================================
# Social Interaction and Indirect Genetic Effects Models
# =============================================================================
#
# This file implements models that account for indirect/social genetic effects,
# where an individual's phenotype is affected by the genotypes of its group mates.
#
# Reference: Mrode & Pocrnic (2024), Chapter 14
#            Muir (2005), "Incorporation of competitive effects in forest tree breeding"
#            Bijma et al. (2007), "Multilevel selection 2"
# =============================================================================

"""
    SocialInteractionModel

Model with direct and social genetic effects.

# Model
    y_i = μ + a_Di + Σ_{j≠i} a_Sj/n_g + e_i

where:
- a_Di: Direct genetic effect of individual i
- a_Sj: Social genetic effect of individual j on i
- n_g: Number of group mates

# Fields
- `y::Vector{Float64}`: Observations
- `X::Matrix{Float64}`: Fixed effects design matrix
- `Z_d::Matrix{Float64}`: Direct effects design matrix
- `Z_s::Matrix{Float64}`: Social effects design matrix
- `pedigree::Pedigree`: Pedigree
- `group_ids::Vector{Int}`: Group assignment for each observation
- `G0::Matrix{Float64}`: 2×2 covariance matrix [σ²_D, σ_DS; σ_DS, σ²_S]
- `σ²_e::Float64`: Residual variance
"""
mutable struct SocialInteractionModel <: AbstractGeneticModel
    y::Vector{Float64}
    X::Matrix{Float64}
    Z_d::Matrix{Float64}
    Z_s::Matrix{Float64}
    pedigree::Pedigree
    group_ids::Vector{Int}
    G0::Matrix{Float64}
    σ²_e::Float64
    variance_components::VarianceComponents
end

"""
    SocialInteractionModel(; y, X, animal_ids, group_ids, pedigree, σ²_D, σ²_S, σ_DS, σ²_e)

Construct a Social Interaction Model.
"""
function SocialInteractionModel(; y::Vector, X::Matrix,
                                animal_ids::Vector{Int}, group_ids::Vector{Int},
                                pedigree::Pedigree,
                                σ²_D::Float64, σ²_S::Float64, σ_DS::Float64,
                                σ²_e::Float64)
    n = length(y)
    n_animals = pedigree.n

    @assert length(animal_ids) == n
    @assert length(group_ids) == n

    # Build Z_d (direct effects design matrix)
    Z_d = zeros(n, n_animals)
    for (i, animal) in enumerate(animal_ids)
        idx = haskey(pedigree.id_map, animal) ? pedigree.id_map[animal] : animal
        Z_d[i, idx] = 1.0
    end

    # Build Z_s (social effects design matrix)
    Z_s = zeros(n, n_animals)
    unique_groups = unique(group_ids)

    for (i, animal) in enumerate(animal_ids)
        group = group_ids[i]
        # Find group mates
        group_mates_idx = findall(j -> group_ids[j] == group && animal_ids[j] != animal, 1:n)
        n_mates = length(group_mates_idx)

        if n_mates > 0
            for j in group_mates_idx
                mate = animal_ids[j]
                mate_idx = haskey(pedigree.id_map, mate) ? pedigree.id_map[mate] : mate
                Z_s[i, mate_idx] += 1.0 / n_mates
            end
        end
    end

    G0 = [σ²_D σ_DS; σ_DS σ²_S]

    vc = VarianceComponents(σ²_a=σ²_D, σ²_e=σ²_e, σ²_s=σ²_S, σ_as=σ_DS)

    return SocialInteractionModel(
        Float64.(y),
        Float64.(X),
        Z_d,
        Z_s,
        pedigree,
        group_ids,
        G0,
        σ²_e,
        vc
    )
end

"""
    setup_mme(model::SocialInteractionModel)

Construct MME for Social Interaction Model.
"""
function setup_mme(model::SocialInteractionModel)
    X = model.X
    Z_d = model.Z_d
    Z_s = model.Z_s
    y = model.y

    n = length(y)
    p = size(X, 2)
    q = size(Z_d, 2)

    # Combined Z matrix
    Z = hcat(Z_d, Z_s)

    # G inverse
    G0_inv = inv(model.G0) * model.σ²_e
    A_inv = Matrix(inverse_relationship_matrix(model.pedigree))
    G_inv = kron(G0_inv, A_inv)

    # Build coefficient matrix
    total_size = p + 2q
    C = zeros(total_size, total_size)

    C[1:p, 1:p] = X' * X
    C[1:p, (p+1):end] = X' * Z
    C[(p+1):end, 1:p] = Z' * X
    C[(p+1):end, (p+1):end] = Z' * Z + G_inv

    r = zeros(total_size)
    r[1:p] = X' * y
    r[(p+1):end] = Z' * y

    effect_ranges = Dict(
        :fixed => 1:p,
        :direct => (p+1):(p+q),
        :social => (p+q+1):(p+2q)
    )

    return MMESystem(sparse(C), r, p, Dict(:direct => q, :social => q),
                     [:fixed, :direct, :social], effect_ranges,
                     Diagonal(ones(n)), Dict(:genetic => G_inv))
end

"""
    extract_breeding_values(model::SocialInteractionModel, solutions::Dict)

Extract direct breeding values.
"""
function extract_breeding_values(model::SocialInteractionModel, solutions::Dict)
    return solutions[:direct]
end

"""
    compute_model_residuals(model::SocialInteractionModel, solutions::Dict)

Compute residuals.
"""
function compute_model_residuals(model::SocialInteractionModel, solutions::Dict)
    β = solutions[:fixed]
    a_d = solutions[:direct]
    a_s = solutions[:social]
    return model.y - model.X * β - model.Z_d * a_d - model.Z_s * a_s
end

"""
    get_genetic_variance(model::SocialInteractionModel)
"""
function get_genetic_variance(model::SocialInteractionModel)
    return model.G0[1, 1]
end

"""
    get_residual_variance(model::SocialInteractionModel)
"""
function get_residual_variance(model::SocialInteractionModel)
    return model.σ²_e
end

"""
    get_observations(model::SocialInteractionModel)
"""
function get_observations(model::SocialInteractionModel)
    return model.y
end

"""
    total_breeding_value(model::SocialInteractionModel, solution::ModelSolution, animal;
                         group_size::Int=10)

Compute Total Breeding Value including social effects.

TBV_i = a_Di + (n-1) * a_Si

where n is the group size.
"""
function total_breeding_value(model::SocialInteractionModel, solution::ModelSolution, animal;
                              group_size::Int=10)
    idx = haskey(model.pedigree.id_map, animal) ? model.pedigree.id_map[animal] : animal
    a_d = solution.random_effects[:direct][idx]
    a_s = solution.random_effects[:social][idx]
    return a_d + (group_size - 1) * a_s
end

"""
    direct_social_correlation(model::SocialInteractionModel)

Compute correlation between direct and social genetic effects.
"""
function direct_social_correlation(model::SocialInteractionModel)
    σ²_D = model.G0[1, 1]
    σ²_S = model.G0[2, 2]
    σ_DS = model.G0[1, 2]
    return σ_DS / sqrt(σ²_D * σ²_S)
end
