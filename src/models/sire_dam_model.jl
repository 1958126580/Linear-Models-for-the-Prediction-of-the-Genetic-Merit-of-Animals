# =============================================================================
# Sire-Dam Model (BLUP)
# =============================================================================
#
# This file implements the Sire-Dam Model, which estimates breeding values
# for both sires and dams. It provides more information than the Sire Model
# while being simpler than the full Animal Model.
#
# Reference: Mrode & Pocrnic (2024), Chapter 4
#            Henderson (1988), "Theoretical basis and computational methods
#            for genetic evaluation of dairy cattle"
# =============================================================================

"""
    SireDamModel

BLUP Sire-Dam Model for genetic evaluation.

# Model
    y = Xβ + Z_s*s + Z_d*d + e

where:
- y: Vector of observations
- X: Design matrix for fixed effects
- β: Vector of fixed effects
- Z_s: Design matrix for sire effects
- s: Vector of sire breeding values
- Z_d: Design matrix for dam effects
- d: Vector of dam breeding values
- e: Vector of residuals

# Distributional Assumptions
    | s |     | A_ss  A_sd |
    | d | ~ N(0, | A_sd' A_dd | × σ²_a/4)

    e ~ N(0, Iσ²_e)

# Fields
- `y::Vector{Float64}`: Observations
- `X::Matrix{Float64}`: Fixed effects design matrix
- `Z_s::Matrix{Float64}`: Sire effects design matrix
- `Z_d::Matrix{Float64}`: Dam effects design matrix
- `pedigree::Pedigree`: Pedigree
- `sire_ids::Vector{Int}`: Sire identifiers
- `dam_ids::Vector{Int}`: Dam identifiers
- `σ²_a::Float64`: Additive genetic variance
- `σ²_e::Float64`: Residual variance

# Reference
Mrode & Pocrnic (2024), Chapter 4
"""
mutable struct SireDamModel <: AbstractGeneticModel
    y::Vector{Float64}
    X::Matrix{Float64}
    Z_s::Matrix{Float64}
    Z_d::Matrix{Float64}
    pedigree::Pedigree
    sire_ids::Vector{Int}
    dam_ids::Vector{Int}
    σ²_a::Float64
    σ²_e::Float64
    A_parents::Matrix{Float64}
    variance_components::VarianceComponents
end

"""
    SireDamModel(; y, X, Z_s, Z_d, pedigree, sire_ids, dam_ids, σ²_a, σ²_e)

Construct a Sire-Dam Model for BLUP genetic evaluation.
"""
function SireDamModel(; y::Vector, X::Matrix, Z_s::Matrix, Z_d::Matrix,
                      pedigree::Pedigree, sire_ids::Vector{Int}, dam_ids::Vector{Int},
                      σ²_a::Float64, σ²_e::Float64)
    n = length(y)
    n_sires = length(sire_ids)
    n_dams = length(dam_ids)

    @assert size(X, 1) == n "X must have $n rows"
    @assert size(Z_s, 1) == n "Z_s must have $n rows"
    @assert size(Z_d, 1) == n "Z_d must have $n rows"
    @assert size(Z_s, 2) == n_sires "Z_s must have $n_sires columns"
    @assert size(Z_d, 2) == n_dams "Z_d must have $n_dams columns"

    # Build relationship matrix among all parents (sires and dams)
    all_parents = vcat(sire_ids, dam_ids)
    A_parents = relationship_coefficient_matrix(pedigree, all_parents)

    vc = VarianceComponents(σ²_a=σ²_a, σ²_e=σ²_e)

    return SireDamModel(
        Float64.(y),
        Float64.(X),
        Float64.(Z_s),
        Float64.(Z_d),
        pedigree,
        sire_ids,
        dam_ids,
        σ²_a,
        σ²_e,
        Float64.(A_parents),
        vc
    )
end

"""
    setup_mme(model::SireDamModel)

Construct Mixed Model Equations for the Sire-Dam Model.

# MME Structure
    | X'X     X'Z_s       X'Z_d     | | β̂ |   | X'y     |
    | Z_s'X   Z_s'Z_s+αA⁻¹  αA⁻¹    | | ŝ | = | Z_s'y   |
    | Z_d'X   αA⁻¹        Z_d'Z_d+αA⁻¹| | d̂ |   | Z_d'y   |

where α = σ²_e / (σ²_a/4) = 4σ²_e / σ²_a

The off-diagonal A⁻¹ blocks account for relationships between sires and dams.
"""
function setup_mme(model::SireDamModel)
    X = model.X
    Z_s = model.Z_s
    Z_d = model.Z_d
    y = model.y

    n = length(y)
    p = size(X, 2)
    n_s = size(Z_s, 2)
    n_d = size(Z_d, 2)

    # Variance ratio (for parent effects, variance = σ²_a/4)
    α = 4 * model.σ²_e / model.σ²_a

    # Compute A⁻¹ for parents
    A_inv = inv(model.A_parents)

    # Partition A⁻¹
    A_ss_inv = A_inv[1:n_s, 1:n_s]
    A_sd_inv = A_inv[1:n_s, (n_s+1):end]
    A_ds_inv = A_inv[(n_s+1):end, 1:n_s]
    A_dd_inv = A_inv[(n_s+1):end, (n_s+1):end]

    # Build coefficient matrix
    total_size = p + n_s + n_d
    C = zeros(total_size, total_size)

    # Fixed effects block
    C[1:p, 1:p] = X' * X
    C[1:p, (p+1):(p+n_s)] = X' * Z_s
    C[1:p, (p+n_s+1):end] = X' * Z_d

    # Sire block
    C[(p+1):(p+n_s), 1:p] = Z_s' * X
    C[(p+1):(p+n_s), (p+1):(p+n_s)] = Z_s' * Z_s + α * A_ss_inv
    C[(p+1):(p+n_s), (p+n_s+1):end] = α * A_sd_inv

    # Dam block
    C[(p+n_s+1):end, 1:p] = Z_d' * X
    C[(p+n_s+1):end, (p+1):(p+n_s)] = α * A_ds_inv
    C[(p+n_s+1):end, (p+n_s+1):end] = Z_d' * Z_d + α * A_dd_inv

    # Right-hand side
    r = zeros(total_size)
    r[1:p] = X' * y
    r[(p+1):(p+n_s)] = Z_s' * y
    r[(p+n_s+1):end] = Z_d' * y

    # Effect ranges
    effect_ranges = Dict(
        :fixed => 1:p,
        :sire => (p+1):(p+n_s),
        :dam => (p+n_s+1):(p+n_s+n_d)
    )

    return MMESystem(
        sparse(C),
        r,
        p,
        Dict(:sire => n_s, :dam => n_d),
        [:fixed, :sire, :dam],
        effect_ranges,
        Diagonal(ones(n)),
        Dict(:parents => α * A_inv)
    )
end

"""
    extract_breeding_values(model::SireDamModel, solutions::Dict)

Extract parent breeding values.

Returns combined sire and dam EBVs (multiplied by 2 for EBV scale).
"""
function extract_breeding_values(model::SireDamModel, solutions::Dict)
    sire_effects = solutions[:sire] .* 2.0
    dam_effects = solutions[:dam] .* 2.0
    return vcat(sire_effects, dam_effects)
end

"""
    compute_model_residuals(model::SireDamModel, solutions::Dict)

Compute residuals: e = y - Xβ̂ - Z_s*ŝ - Z_d*d̂
"""
function compute_model_residuals(model::SireDamModel, solutions::Dict)
    β = solutions[:fixed]
    s = solutions[:sire]
    d = solutions[:dam]

    return model.y - model.X * β - model.Z_s * s - model.Z_d * d
end

"""
    predict(model::SireDamModel, solution::ModelSolution; include_random::Bool=true)

Generate predictions from fitted Sire-Dam Model.
"""
function predict(model::SireDamModel, solution::ModelSolution; include_random::Bool=true)
    β = solution.fixed_effects
    y_pred = model.X * β

    if include_random
        n_sires = length(model.sire_ids)
        sire_effects = solution.breeding_values[1:n_sires] ./ 2.0
        dam_effects = solution.breeding_values[(n_sires+1):end] ./ 2.0

        y_pred .+= model.Z_s * sire_effects .+ model.Z_d * dam_effects
    end

    return y_pred
end

"""
    get_genetic_variance(model::SireDamModel)

Get additive genetic variance.
"""
function get_genetic_variance(model::SireDamModel)
    return model.σ²_a
end

"""
    get_residual_variance(model::SireDamModel)

Get residual variance.
"""
function get_residual_variance(model::SireDamModel)
    return model.σ²_e
end

"""
    get_observations(model::SireDamModel)

Get observation vector.
"""
function get_observations(model::SireDamModel)
    return model.y
end

"""
    sire_dam_summary(model::SireDamModel, solution::ModelSolution)

Generate summary of sire and dam evaluations.
"""
function sire_dam_summary(model::SireDamModel, solution::ModelSolution)
    n_sires = length(model.sire_ids)
    n_dams = length(model.dam_ids)

    sire_ebvs = solution.breeding_values[1:n_sires]
    dam_ebvs = solution.breeding_values[(n_sires+1):end]

    # Sire summary
    sire_df = DataFrame(
        parent_type = fill(:sire, n_sires),
        id = model.sire_ids,
        ebv = round.(sire_ebvs, digits=4),
        n_progeny = [Int(sum(model.Z_s[:, i])) for i in 1:n_sires]
    )

    # Dam summary
    dam_df = DataFrame(
        parent_type = fill(:dam, n_dams),
        id = model.dam_ids,
        ebv = round.(dam_ebvs, digits=4),
        n_progeny = [Int(sum(model.Z_d[:, i])) for i in 1:n_dams]
    )

    return vcat(sire_df, dam_df)
end
