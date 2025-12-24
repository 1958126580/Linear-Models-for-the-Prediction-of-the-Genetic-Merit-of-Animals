# =============================================================================
# Sire Model (BLUP)
# =============================================================================
#
# This file implements the Sire Model, a simpler alternative to the Animal
# Model that estimates breeding values for sires only. The Sire Model was
# historically important and is still used in some applications.
#
# Key characteristics:
# - Only sires are treated as random effects
# - Sire variance = σ²_a/4 (quarter of additive genetic variance)
# - Residual includes within-sire variance
# - Simpler computationally but less accurate than Animal Model
#
# Reference: Mrode & Pocrnic (2024), Chapter 4
#            Henderson (1973), "Sire evaluation and genetic trends"
# =============================================================================

"""
    SireModel

BLUP Sire Model for genetic evaluation.

# Model
    y = Xβ + Zs + e

where:
- y: Vector of observations (n × 1)
- X: Design matrix for fixed effects (n × p)
- β: Vector of fixed effects (p × 1)
- Z: Design matrix linking observations to sires (n × s)
- s: Vector of sire effects (s × 1)
- e: Vector of residuals (n × 1)

# Distributional Assumptions
- s ~ N(0, Aσ²_s)  where σ²_s = σ²_a/4 (sire variance)
- e ~ N(0, Iσ²_e)  where σ²_e includes 3/4 of σ²_a

# Fields
- `y::Vector{Float64}`: Observations
- `X::Matrix{Float64}`: Fixed effects design matrix
- `Z::Matrix{Float64}`: Sire effects design matrix
- `pedigree::Pedigree`: Pedigree (may include just sires or full pedigree)
- `sire_ids::Vector{Int}`: IDs of sires in the model
- `σ²_s::Float64`: Sire variance (= σ²_a/4)
- `σ²_e::Float64`: Residual variance

# Notes
- Sire EBV should be multiplied by 2 to get transmitting ability
- For progeny EBV: EBV_progeny ≈ 0.5 × EBV_sire (ignoring dam contribution)

# Example
```julia
# Mrode Example 4.1: Sire evaluation
ped = Pedigree([(1,0,0), (2,0,0), (3,1,0)])

y = [110.0, 100.0, 120.0, 115.0, 105.0]
sire_of_obs = [1, 1, 2, 2, 3]  # Sire for each observation

X = [1 0; 1 0; 0 1; 0 1; 0 1]  # Fixed effects
Z = zeros(5, 3)
for (i, s) in enumerate(sire_of_obs)
    Z[i, s] = 1.0
end

model = SireModel(
    y = y,
    X = X,
    Z = Z,
    pedigree = ped,
    sire_ids = [1, 2, 3],
    σ²_s = 5.0,   # σ²_a/4
    σ²_e = 60.0   # σ²_e + 3σ²_a/4
)

solution = solve(model)
```

# Reference
Mrode & Pocrnic (2024), Chapter 4
Henderson (1973)
"""
mutable struct SireModel <: AbstractGeneticModel
    y::Vector{Float64}
    X::Matrix{Float64}
    Z::Matrix{Float64}
    pedigree::Pedigree
    sire_ids::Vector{Int}
    σ²_s::Float64
    σ²_e::Float64
    A_sires::Matrix{Float64}
    variance_components::VarianceComponents
end

"""
    SireModel(; y, X, Z, pedigree, sire_ids, σ²_s, σ²_e, A_sires=nothing)

Construct a Sire Model for BLUP genetic evaluation.

# Arguments
- `y::Vector`: Observations
- `X::Matrix`: Fixed effects design matrix
- `Z::Matrix`: Sire effects design matrix
- `pedigree::Pedigree`: Pedigree structure
- `sire_ids::Vector{Int}`: Vector of sire identifiers
- `σ²_s::Float64`: Sire variance (= σ²_a/4)
- `σ²_e::Float64`: Residual variance (includes 3σ²_a/4)
- `A_sires::Matrix`: Optional precomputed relationship matrix among sires
"""
function SireModel(; y::Vector, X::Matrix, Z::Matrix,
                   pedigree::Pedigree, sire_ids::Vector{Int},
                   σ²_s::Float64, σ²_e::Float64,
                   A_sires::Union{Matrix, Nothing}=nothing)
    n = length(y)
    n_sires = length(sire_ids)

    @assert size(X, 1) == n "X must have $n rows"
    @assert size(Z, 1) == n "Z must have $n rows"
    @assert size(Z, 2) == n_sires "Z must have $n_sires columns"

    # Compute relationship matrix among sires if not provided
    if isnothing(A_sires)
        A_sires = relationship_coefficient_matrix(pedigree, sire_ids)
    end

    # Variance components (note: σ²_a = 4σ²_s)
    σ²_a = 4 * σ²_s
    vc = VarianceComponents(σ²_a=σ²_a, σ²_e=σ²_e)

    return SireModel(
        Float64.(y),
        Float64.(X),
        Float64.(Z),
        pedigree,
        sire_ids,
        σ²_s,
        σ²_e,
        Float64.(A_sires),
        vc
    )
end

"""
    SireModel(; y, sires, fixed_effects, pedigree, h², σ²_p=nothing)

Simplified Sire Model construction.

# Arguments
- `y::Vector`: Observations
- `sires::Vector`: Sire ID for each observation
- `fixed_effects::Vector{Vector}`: Fixed effect factor levels
- `pedigree::Pedigree`: Pedigree
- `h²::Float64`: Heritability
- `σ²_p::Float64`: Phenotypic variance (optional)
"""
function SireModel(; y::Vector, sires::Vector, fixed_effects::Vector{<:Vector},
                   pedigree::Pedigree, h²::Float64, σ²_p::Union{Float64, Nothing}=nothing)
    n = length(y)

    # Estimate phenotypic variance
    if isnothing(σ²_p)
        σ²_p = var(y)
    end

    # Compute variance components
    σ²_a = h² * σ²_p
    σ²_s = σ²_a / 4  # Sire variance
    σ²_e = σ²_p - σ²_s  # Residual (includes 3/4 of σ²_a)

    # Get unique sires
    unique_sires = sort(unique(sires))
    n_sires = length(unique_sires)
    sire_map = Dict(s => i for (i, s) in enumerate(unique_sires))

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

    # Build Z matrix
    Z = zeros(n, n_sires)
    for (i, s) in enumerate(sires)
        Z[i, sire_map[s]] = 1.0
    end

    return SireModel(
        y = y,
        X = X,
        Z = Z,
        pedigree = pedigree,
        sire_ids = unique_sires,
        σ²_s = σ²_s,
        σ²_e = σ²_e
    )
end

"""
    setup_mme(model::SireModel)

Construct Mixed Model Equations for the Sire Model.

# MME Structure
    | X'X    X'Z      | | β̂ |   | X'y |
    | Z'X  Z'Z + αA⁻¹ | | ŝ | = | Z'y |

where α = σ²_e / σ²_s and A is the relationship matrix among sires.

# Returns
- `MMESystem`: Complete MME system
"""
function setup_mme(model::SireModel)
    X = model.X
    Z = model.Z
    y = model.y

    n = length(y)
    p = size(X, 2)
    s = size(Z, 2)  # Number of sires

    # Variance ratio
    α = model.σ²_e / model.σ²_s

    # Compute A⁻¹ for sires
    A_inv = inv(model.A_sires)

    # Build coefficient matrix blocks
    XtX = X' * X
    XtZ = X' * Z
    ZtX = Z' * X
    ZtZ = Z' * Z

    # Build full coefficient matrix
    total_size = p + s
    C = zeros(total_size, total_size)

    # Insert blocks
    C[1:p, 1:p] = XtX
    C[1:p, (p+1):end] = XtZ
    C[(p+1):end, 1:p] = ZtX
    C[(p+1):end, (p+1):end] = ZtZ + α * A_inv

    # Build right-hand side
    r = zeros(total_size)
    r[1:p] = X' * y
    r[(p+1):end] = Z' * y

    # Create MME system
    effect_ranges = Dict(
        :fixed => 1:p,
        :sire => (p+1):(p+s)
    )

    return MMESystem(
        sparse(C),
        r,
        p,
        Dict(:sire => s),
        [:fixed, :sire],
        effect_ranges,
        Diagonal(ones(n)),
        Dict(:sire => α * A_inv)
    )
end

"""
    extract_breeding_values(model::SireModel, solutions::Dict)

Extract sire breeding values from solution dictionary.

Note: These are sire transmitting abilities (half of breeding value).
Multiply by 2 to get EBV.
"""
function extract_breeding_values(model::SireModel, solutions::Dict)
    return solutions[:sire] .* 2.0  # Convert to EBV scale
end

"""
    compute_model_residuals(model::SireModel, solutions::Dict)

Compute residuals: e = y - Xβ̂ - Zŝ
"""
function compute_model_residuals(model::SireModel, solutions::Dict)
    β = solutions[:fixed]
    s = solutions[:sire]

    return model.y - model.X * β - model.Z * s
end

"""
    predict(model::SireModel, solution::ModelSolution; include_random::Bool=true)

Generate predictions from fitted Sire Model.
"""
function predict(model::SireModel, solution::ModelSolution; include_random::Bool=true)
    β = solution.fixed_effects
    y_pred = model.X * β

    if include_random
        # Note: breeding_values are on EBV scale, sire effects are half
        sire_effects = solution.breeding_values ./ 2.0
        y_pred .+= model.Z * sire_effects
    end

    return y_pred
end

"""
    validate_model(model::SireModel)

Validate Sire Model specification.
"""
function validate_model(model::SireModel)
    n = length(model.y)
    p = size(model.X, 2)
    s = size(model.Z, 2)

    @assert size(model.X, 1) == n "X must have $n rows"
    @assert size(model.Z, 1) == n "Z must have $n rows"
    @assert length(model.sire_ids) == s "sire_ids must have $s elements"
    @assert size(model.A_sires) == (s, s) "A_sires must be $s × $s"

    @assert model.σ²_s > 0 "Sire variance must be positive"
    @assert model.σ²_e > 0 "Residual variance must be positive"

    return true
end

"""
    get_genetic_variance(model::SireModel)

Get additive genetic variance (4 × sire variance).
"""
function get_genetic_variance(model::SireModel)
    return 4 * model.σ²_s
end

"""
    get_residual_variance(model::SireModel)

Get residual variance.
"""
function get_residual_variance(model::SireModel)
    return model.σ²_e
end

"""
    get_observations(model::SireModel)

Get observation vector.
"""
function get_observations(model::SireModel)
    return model.y
end

# =============================================================================
# Sire Model Specific Functions
# =============================================================================

"""
    daughter_contribution(model::SireModel, solution::ModelSolution, sire_id)

Compute daughter contribution to sire evaluation.

# Arguments
- `model::SireModel`: The model
- `solution::ModelSolution`: Model solution
- `sire_id`: Sire identifier

# Returns
- `NamedTuple`: (n_daughters, daughter_yield_deviation, contribution)
"""
function daughter_contribution(model::SireModel, solution::ModelSolution, sire_id)
    sire_idx = findfirst(s -> s == sire_id, model.sire_ids)

    if isnothing(sire_idx)
        error("Sire $sire_id not found in model")
    end

    # Find daughters (observations for this sire)
    daughter_mask = model.Z[:, sire_idx] .> 0
    n_daughters = sum(daughter_mask)

    if n_daughters == 0
        return (n_daughters=0, yield_deviation=NaN, contribution=0.0)
    end

    # Compute yield deviations
    β = solution.fixed_effects
    y_adj = model.y .- model.X * β
    daughter_yd = mean(y_adj[daughter_mask])

    # Contribution to sire evaluation
    contribution = n_daughters

    return (n_daughters=n_daughters, yield_deviation=daughter_yd, contribution=contribution)
end

"""
    sire_summary(model::SireModel, solution::ModelSolution)

Generate summary table for sire evaluations.

# Returns
- `DataFrame`: Sire ID, EBV, reliability, n_progeny, rank
"""
function sire_summary(model::SireModel, solution::ModelSolution)
    n_sires = length(model.sire_ids)
    ebvs = solution.breeding_values
    rels = solution.reliabilities

    # Count progeny per sire
    n_progeny = [sum(model.Z[:, i]) for i in 1:n_sires]

    # Rank by EBV
    ranks = invperm(sortperm(ebvs, rev=true))

    return DataFrame(
        sire_id = model.sire_ids,
        ebv = round.(ebvs, digits=4),
        reliability = isempty(rels) ? fill(NaN, n_sires) : round.(rels, digits=4),
        n_progeny = Int.(n_progeny),
        rank = ranks
    )
end

"""
    contemporary_comparison(model::SireModel, solution::ModelSolution, sire1, sire2)

Compare two sires based on their contemporary progeny.

# Returns
- `NamedTuple`: Comparison statistics
"""
function contemporary_comparison(model::SireModel, solution::ModelSolution, sire1, sire2)
    idx1 = findfirst(s -> s == sire1, model.sire_ids)
    idx2 = findfirst(s -> s == sire2, model.sire_ids)

    ebv1 = solution.breeding_values[idx1]
    ebv2 = solution.breeding_values[idx2]

    ebv_diff = ebv1 - ebv2

    # Standard error of difference (approximate)
    pev1 = solution.pev[idx1]
    pev2 = solution.pev[idx2]
    se_diff = sqrt(pev1 + pev2)

    return (
        sire1 = sire1,
        sire2 = sire2,
        ebv_sire1 = ebv1,
        ebv_sire2 = ebv2,
        ebv_difference = ebv_diff,
        se_difference = se_diff
    )
end
