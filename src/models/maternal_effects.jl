# =============================================================================
# Maternal Effects Model (BLUP)
# =============================================================================
#
# This file implements models that account for maternal genetic and
# environmental effects on offspring performance. Maternal effects are
# important in livestock species where the dam's genotype affects
# offspring phenotype through the maternal environment.
#
# Applications include:
# - Pre-weaning growth in beef cattle and sheep
# - Litter size in pigs
# - Milk production effects on offspring
#
# Reference: Mrode & Pocrnic (2024), Chapter 6
#            Willham (1972), "The role of maternal effects in animal breeding"
# =============================================================================

"""
    MaternalEffectsModel

BLUP model with maternal genetic and environmental effects.

# Model
    y = Xβ + Z_a*a + Z_m*m + Z_c*c + e

where:
- y: Vector of observations
- X: Design matrix for fixed effects
- β: Vector of fixed effects
- Z_a: Design matrix for direct genetic effects
- a: Vector of direct breeding values
- Z_m: Design matrix for maternal genetic effects
- m: Vector of maternal breeding values
- Z_c: Design matrix for maternal permanent environmental effects
- c: Vector of maternal permanent environmental effects
- e: Vector of residuals

# Distributional Assumptions
    | a |     | σ²_a    σ_am   |
    | m | ~ N(0, | σ_am   σ²_m   | ⊗ A)

    c ~ N(0, Iσ²_c)
    e ~ N(0, Iσ²_e)

# Key Parameters
- σ²_a: Direct additive genetic variance
- σ²_m: Maternal additive genetic variance
- σ_am: Covariance between direct and maternal (can be negative)
- σ²_c: Maternal permanent environmental variance
- σ²_e: Residual variance

# Fields
- `y::Vector{Float64}`: Observations
- `X::Matrix{Float64}`: Fixed effects design matrix
- `Z_a::Matrix{Float64}`: Direct genetic effects design matrix
- `Z_m::Matrix{Float64}`: Maternal genetic effects design matrix
- `Z_c::Matrix{Float64}`: Maternal permanent environmental design matrix
- `pedigree::Pedigree`: Pedigree
- `G0::Matrix{Float64}`: 2×2 (co)variance matrix for direct and maternal
- `σ²_c::Float64`: Maternal permanent environmental variance
- `σ²_e::Float64`: Residual variance

# Example
```julia
# Mrode Example 6.1: Pre-weaning gain with maternal effects
ped = Pedigree([...])

y = [4.5, 2.9, 3.9, 3.5, 5.0]
dam_of_animal = [2, 4, 5, 5, 6]

model = MaternalEffectsModel(
    y = y,
    X = X,
    animal_of_obs = [4, 5, 6, 7, 8],
    dam_of_obs = dam_of_animal,
    pedigree = ped,
    σ²_a = 150.0,     # Direct genetic variance
    σ²_m = 90.0,      # Maternal genetic variance
    σ_am = -40.0,     # Direct-maternal covariance (negative)
    σ²_c = 0.0,       # No maternal PE
    σ²_e = 350.0
)

solution = solve(model)
```

# Reference
Mrode & Pocrnic (2024), Chapter 6
Willham (1972)
Meyer (1989), "Estimation of genetic parameters"
"""
mutable struct MaternalEffectsModel <: AbstractGeneticModel
    y::Vector{Float64}
    X::Matrix{Float64}
    Z_a::Matrix{Float64}
    Z_m::Matrix{Float64}
    Z_c::Matrix{Float64}
    pedigree::Pedigree
    G0::Matrix{Float64}
    σ²_c::Float64
    σ²_e::Float64
    variance_components::VarianceComponents
end

"""
    MaternalEffectsModel(; y, X, animal_of_obs, dam_of_obs, pedigree,
                         σ²_a, σ²_m, σ_am, σ²_c=0.0, σ²_e)

Construct a Maternal Effects Model.
"""
function MaternalEffectsModel(; y::Vector, X::Matrix,
                              animal_of_obs::Vector{Int}, dam_of_obs::Vector{Int},
                              pedigree::Pedigree,
                              σ²_a::Float64, σ²_m::Float64, σ_am::Float64,
                              σ²_c::Float64=0.0, σ²_e::Float64)
    n = length(y)
    n_animals = pedigree.n

    @assert size(X, 1) == n "X must have $n rows"
    @assert length(animal_of_obs) == n "animal_of_obs must have $n elements"
    @assert length(dam_of_obs) == n "dam_of_obs must have $n elements"

    # Build Z_a (direct genetic effects design matrix)
    Z_a = zeros(n, n_animals)
    for (i, animal) in enumerate(animal_of_obs)
        idx = haskey(pedigree.id_map, animal) ? pedigree.id_map[animal] : animal
        Z_a[i, idx] = 1.0
    end

    # Build Z_m (maternal genetic effects design matrix)
    Z_m = zeros(n, n_animals)
    for (i, dam) in enumerate(dam_of_obs)
        if dam > 0
            idx = haskey(pedigree.id_map, dam) ? pedigree.id_map[dam] : dam
            Z_m[i, idx] = 1.0
        end
    end

    # Build Z_c (maternal permanent environmental design matrix)
    # Unique dams only
    unique_dams = filter(d -> d > 0, unique(dam_of_obs))
    n_dams = length(unique_dams)
    dam_map = Dict(d => i for (i, d) in enumerate(unique_dams))

    Z_c = zeros(n, n_dams > 0 ? n_dams : 1)
    for (i, dam) in enumerate(dam_of_obs)
        if dam > 0 && haskey(dam_map, dam)
            Z_c[i, dam_map[dam]] = 1.0
        end
    end

    # Build G0 matrix (direct-maternal covariance)
    G0 = [σ²_a σ_am; σ_am σ²_m]

    # Ensure G0 is positive definite
    if !is_positive_definite(G0)
        @warn "G0 matrix is not positive definite. Adjusting..."
        G0 = make_positive_definite(G0)
    end

    vc = VarianceComponents(
        σ²_a = σ²_a,
        σ²_e = σ²_e,
        σ²_m = σ²_m,
        σ_am = σ_am,
        σ²_c = σ²_c > 0 ? σ²_c : nothing
    )

    return MaternalEffectsModel(
        Float64.(y),
        Float64.(X),
        Z_a,
        Z_m,
        Z_c,
        pedigree,
        G0,
        σ²_c,
        σ²_e,
        vc
    )
end

"""
    setup_mme(model::MaternalEffectsModel)

Construct Mixed Model Equations for the Maternal Effects Model.

# MME Structure (without maternal PE)
    | X'X      X'Z_a         X'Z_m        | | β̂ |   | X'y   |
    | Z_a'X  Z_a'Z_a+G⁻¹₁₁   G⁻¹₁₂        | | â | = | Z_a'y |
    | Z_m'X    G⁻¹₂₁       Z_m'Z_m+G⁻¹₂₂  | | m̂ |   | Z_m'y |

where G⁻¹ = G₀⁻¹ ⊗ A⁻¹
"""
function setup_mme(model::MaternalEffectsModel)
    X = model.X
    Z_a = model.Z_a
    Z_m = model.Z_m
    Z_c = model.Z_c
    y = model.y

    n = length(y)
    p = size(X, 2)
    q = size(Z_a, 2)  # Number of animals
    n_dams = size(Z_c, 2)

    # Compute G₀⁻¹
    G0_inv = inv(model.G0) * model.σ²_e

    # Compute A⁻¹
    A_inv = Matrix(inverse_relationship_matrix(model.pedigree))

    # Compute blocks of G⁻¹ = G₀⁻¹ ⊗ A⁻¹
    G11_inv = G0_inv[1, 1] * A_inv
    G12_inv = G0_inv[1, 2] * A_inv
    G22_inv = G0_inv[2, 2] * A_inv

    # Include maternal PE if present
    include_pe = model.σ²_c > 0 && n_dams > 0
    α_c = include_pe ? model.σ²_e / model.σ²_c : 0.0

    # Total size
    total_size = p + q + q + (include_pe ? n_dams : 0)
    C = zeros(total_size, total_size)

    # Fixed effects block
    C[1:p, 1:p] = X' * X
    C[1:p, (p+1):(p+q)] = X' * Z_a
    C[1:p, (p+q+1):(p+2q)] = X' * Z_m

    # Direct genetic effects block
    C[(p+1):(p+q), 1:p] = Z_a' * X
    C[(p+1):(p+q), (p+1):(p+q)] = Z_a' * Z_a + G11_inv
    C[(p+1):(p+q), (p+q+1):(p+2q)] = G12_inv

    # Maternal genetic effects block
    C[(p+q+1):(p+2q), 1:p] = Z_m' * X
    C[(p+q+1):(p+2q), (p+1):(p+q)] = G12_inv
    C[(p+q+1):(p+2q), (p+q+1):(p+2q)] = Z_m' * Z_m + G22_inv

    # Maternal PE block (if included)
    if include_pe
        C[1:p, (p+2q+1):end] = X' * Z_c
        C[(p+1):(p+q), (p+2q+1):end] = Z_a' * Z_c
        C[(p+q+1):(p+2q), (p+2q+1):end] = Z_m' * Z_c

        C[(p+2q+1):end, 1:p] = Z_c' * X
        C[(p+2q+1):end, (p+1):(p+q)] = Z_c' * Z_a
        C[(p+2q+1):end, (p+q+1):(p+2q)] = Z_c' * Z_m
        C[(p+2q+1):end, (p+2q+1):end] = Z_c' * Z_c + α_c * I(n_dams)
    end

    # Right-hand side
    r = zeros(total_size)
    r[1:p] = X' * y
    r[(p+1):(p+q)] = Z_a' * y
    r[(p+q+1):(p+2q)] = Z_m' * y
    if include_pe
        r[(p+2q+1):end] = Z_c' * y
    end

    # Effect ranges
    effect_ranges = Dict(
        :fixed => 1:p,
        :direct => (p+1):(p+q),
        :maternal => (p+q+1):(p+2q)
    )
    if include_pe
        effect_ranges[:maternal_pe] = (p+2q+1):(p+2q+n_dams)
    end

    return MMESystem(
        sparse(C),
        r,
        p,
        include_pe ? Dict(:direct => q, :maternal => q, :maternal_pe => n_dams) :
                     Dict(:direct => q, :maternal => q),
        include_pe ? [:fixed, :direct, :maternal, :maternal_pe] :
                     [:fixed, :direct, :maternal],
        effect_ranges,
        Diagonal(ones(n)),
        Dict(:genetic => kron(G0_inv, A_inv))
    )
end

"""
    extract_breeding_values(model::MaternalEffectsModel, solutions::Dict)

Extract direct breeding values.
"""
function extract_breeding_values(model::MaternalEffectsModel, solutions::Dict)
    return solutions[:direct]
end

"""
    compute_model_residuals(model::MaternalEffectsModel, solutions::Dict)

Compute residuals.
"""
function compute_model_residuals(model::MaternalEffectsModel, solutions::Dict)
    β = solutions[:fixed]
    a = solutions[:direct]
    m = solutions[:maternal]

    resid = model.y - model.X * β - model.Z_a * a - model.Z_m * m

    if haskey(solutions, :maternal_pe)
        c = solutions[:maternal_pe]
        resid .-= model.Z_c * c
    end

    return resid
end

"""
    get_genetic_variance(model::MaternalEffectsModel)

Get direct genetic variance.
"""
function get_genetic_variance(model::MaternalEffectsModel)
    return model.G0[1, 1]
end

"""
    get_residual_variance(model::MaternalEffectsModel)

Get residual variance.
"""
function get_residual_variance(model::MaternalEffectsModel)
    return model.σ²_e
end

"""
    get_observations(model::MaternalEffectsModel)

Get observation vector.
"""
function get_observations(model::MaternalEffectsModel)
    return model.y
end

# =============================================================================
# Maternal Effects Specific Functions
# =============================================================================

"""
    direct_maternal_correlation(model::MaternalEffectsModel)

Compute genetic correlation between direct and maternal effects.

r_am = σ_am / √(σ²_a × σ²_m)
"""
function direct_maternal_correlation(model::MaternalEffectsModel)
    σ²_a = model.G0[1, 1]
    σ²_m = model.G0[2, 2]
    σ_am = model.G0[1, 2]

    return σ_am / sqrt(σ²_a * σ²_m)
end

"""
    total_maternal_effect(model::MaternalEffectsModel, solution::ModelSolution, dam)

Compute total maternal effect (genetic + PE).

TME = m̂ + ĉ
"""
function total_maternal_effect(model::MaternalEffectsModel, solution::ModelSolution, dam)
    idx = haskey(model.pedigree.id_map, dam) ? model.pedigree.id_map[dam] : dam

    m = solution.random_effects[:maternal][idx]
    c = haskey(solution.random_effects, :maternal_pe) ?
        solution.random_effects[:maternal_pe][idx] : 0.0

    return m + c
end

"""
    maternal_heritability(model::MaternalEffectsModel)

Compute maternal heritability.

h²_m = σ²_m / σ²_p
"""
function maternal_heritability(model::MaternalEffectsModel)
    σ²_p = model.G0[1, 1] + model.G0[2, 2] + 2*model.G0[1, 2] +
           model.σ²_c + model.σ²_e
    return model.G0[2, 2] / σ²_p
end

"""
    total_heritability(model::MaternalEffectsModel)

Compute total heritability (direct + maternal effects).

h²_T = (σ²_a + 0.5σ²_m + 1.5σ_am) / σ²_p

This accounts for the covariance between direct and maternal effects
when selecting on offspring phenotype.
"""
function total_heritability(model::MaternalEffectsModel)
    σ²_a = model.G0[1, 1]
    σ²_m = model.G0[2, 2]
    σ_am = model.G0[1, 2]

    σ²_p = σ²_a + σ²_m + 2*σ_am + model.σ²_c + model.σ²_e

    # Response to selection on offspring includes dam's maternal contribution
    return (σ²_a + 0.5*σ²_m + 1.5*σ_am) / σ²_p
end

"""
    maternal_summary(model::MaternalEffectsModel, solution::ModelSolution)

Generate summary of maternal effects model results.
"""
function maternal_summary(model::MaternalEffectsModel, solution::ModelSolution)
    n_animals = model.pedigree.n
    direct = solution.random_effects[:direct]
    maternal = solution.random_effects[:maternal]

    animal_ids = [model.pedigree.reverse_map[i] for i in 1:n_animals]

    df = DataFrame(
        animal = animal_ids,
        direct_ebv = round.(direct, digits=4),
        maternal_ebv = round.(maternal, digits=4),
        total_ebv = round.(direct .+ maternal, digits=4)
    )

    if haskey(solution.random_effects, :maternal_pe)
        df.maternal_pe = round.(solution.random_effects[:maternal_pe], digits=4)
    end

    return df
end
