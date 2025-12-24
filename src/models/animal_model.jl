# =============================================================================
# Animal Model (BLUP)
# =============================================================================
#
# This file implements the Animal Model, the fundamental mixed model for
# genetic evaluation that estimates breeding values for all animals in the
# pedigree simultaneously.
#
# The Animal Model accounts for:
# - Selection and non-random mating
# - All pedigree relationships
# - Unequal information among animals
# - Multiple sources of information (ancestors, descendants, collaterals)
#
# Reference: Mrode & Pocrnic (2024), Chapter 3
#            Henderson (1973), "Sire evaluation and genetic trends"
#            Henderson (1984), "Applications of Linear Models in Animal Breeding"
# =============================================================================

"""
    AnimalModel

BLUP Animal Model for genetic evaluation.

# Model
    y = Xβ + Za + e

where:
- y: Vector of observations (n × 1)
- X: Design matrix for fixed effects (n × p)
- β: Vector of fixed effects (p × 1)
- Z: Design matrix for random animal effects (n × q)
- a: Vector of animal breeding values (q × 1)
- e: Vector of residuals (n × 1)

# Distributional Assumptions
- a ~ N(0, Aσ²_a)  where A is the numerator relationship matrix
- e ~ N(0, Rσ²_e)  typically R = I

# Fields
- `y::Vector{Float64}`: Observations
- `X::Matrix{Float64}`: Fixed effects design matrix
- `Z::Matrix{Float64}`: Random effects design matrix
- `pedigree::Pedigree`: Animal pedigree
- `σ²_a::Float64`: Additive genetic variance
- `σ²_e::Float64`: Residual variance
- `R::AbstractMatrix{Float64}`: Residual (co)variance structure
- `animal_ids::Vector`: Animal identifiers for Z columns

# Mixed Model Equations
    | X'R⁻¹X    X'R⁻¹Z  | | β̂ |   | X'R⁻¹y |
    | Z'R⁻¹X  Z'R⁻¹Z+αA⁻¹| | â | = | Z'R⁻¹y |

where α = σ²_e / σ²_a

# Example
```julia
# Mrode Example 3.1: Pre-weaning gain in beef cattle
ped = Pedigree([
    (1, 0, 0), (2, 0, 0), (3, 0, 0),
    (4, 1, 0), (5, 3, 2), (6, 1, 2),
    (7, 4, 5), (8, 3, 6)
])

y = [4.5, 2.9, 3.9, 3.5, 5.0]  # Observations for animals 4-8
X = [1 0; 1 0; 0 1; 0 1; 0 1]  # Sex effect (2 levels)
Z = I(5)                        # Identity for observed animals

model = AnimalModel(
    y = y,
    X = X,
    Z = Z,
    pedigree = ped,
    observed_animals = [4, 5, 6, 7, 8],
    σ²_a = 20.0,
    σ²_e = 40.0
)

solution = solve(model)
println(solution.breeding_values)
```

# Reference
Mrode & Pocrnic (2024), Chapter 3, Example 3.1
Henderson (1984), Chapters 4-5
"""
mutable struct AnimalModel <: AbstractGeneticModel
    y::Vector{Float64}
    X::Matrix{Float64}
    Z::Matrix{Float64}
    pedigree::Pedigree
    σ²_a::Float64
    σ²_e::Float64
    R::Union{Matrix{Float64}, Diagonal{Float64, Vector{Float64}}}
    observed_animals::Vector{Int}
    all_animals::Vector{Int}
    variance_components::VarianceComponents
end

"""
    AnimalModel(; y, X, Z, pedigree, σ²_a, σ²_e,
                observed_animals=Int[], R=nothing)

Construct an Animal Model for BLUP genetic evaluation.

# Arguments
- `y::Vector`: Observations
- `X::Matrix`: Fixed effects design matrix
- `Z::Matrix`: Random effects design matrix (links observations to animals)
- `pedigree::Pedigree`: Pedigree structure
- `σ²_a::Float64`: Additive genetic variance
- `σ²_e::Float64`: Residual variance
- `observed_animals::Vector{Int}`: IDs of animals with observations (optional)
- `R::AbstractMatrix`: Custom residual covariance (optional, default=I)

# Notes
If Z is identity or not provided, assumes observations are ordered by pedigree.
If observed_animals not provided, assumes first n animals have observations.
"""
function AnimalModel(; y::Vector, X::Matrix, Z::Union{Matrix, UniformScaling}=I,
                     pedigree::Pedigree, σ²_a::Float64, σ²_e::Float64,
                     observed_animals::Vector{Int}=Int[],
                     R::Union{AbstractMatrix, Nothing}=nothing)
    n = length(y)
    n_animals = pedigree.n
    p = size(X, 2)

    @assert size(X, 1) == n "X must have $n rows"

    # Handle Z matrix
    if Z isa UniformScaling
        if isempty(observed_animals)
            # Assume observations are for animals 1:n
            observed_animals = collect(1:n)
        end
        Z_mat = zeros(n, n_animals)
        for (i, animal) in enumerate(observed_animals)
            if haskey(pedigree.id_map, animal)
                Z_mat[i, pedigree.id_map[animal]] = 1.0
            else
                Z_mat[i, animal] = 1.0
            end
        end
        Z = Z_mat
    else
        Z = Float64.(Z)
        if isempty(observed_animals)
            # Infer from Z matrix
            observed_animals = [findfirst(j -> Z[i, j] == 1.0, 1:size(Z, 2))
                               for i in 1:n]
        end
    end

    # Handle R matrix
    if isnothing(R)
        R = Diagonal(ones(n))
    else
        R = Float64.(R)
    end

    # Variance components
    vc = VarianceComponents(σ²_a=σ²_a, σ²_e=σ²_e)

    return AnimalModel(
        Float64.(y),
        Float64.(X),
        Matrix{Float64}(Z),
        pedigree,
        σ²_a,
        σ²_e,
        R isa Diagonal ? R : Diagonal(diag(R)),
        observed_animals,
        collect(1:n_animals),
        vc
    )
end

"""
    setup_mme(model::AnimalModel)

Construct Mixed Model Equations for the Animal Model.

# MME Structure
    | X'R⁻¹X    X'R⁻¹Z    | | β̂ |   | X'R⁻¹y |
    | Z'R⁻¹X  Z'R⁻¹Z+αA⁻¹ | | â | = | Z'R⁻¹y |

where α = σ²_e / σ²_a

# Returns
- `MMESystem`: Complete MME system
"""
function setup_mme(model::AnimalModel)
    X = model.X
    Z = model.Z
    y = model.y

    n = length(y)
    p = size(X, 2)
    q = size(Z, 2)  # Number of animals

    # Variance ratio
    α = model.σ²_e / model.σ²_a

    # Compute A⁻¹
    A_inv = inverse_relationship_matrix(model.pedigree)

    # R⁻¹ (assuming diagonal for now)
    R_inv = Diagonal(1.0 ./ diag(model.R))

    # Build coefficient matrix blocks
    XtRinv = X' * R_inv
    ZtRinv = Z' * R_inv

    XtRinvX = XtRinv * X
    XtRinvZ = XtRinv * Z
    ZtRinvX = ZtRinv * X
    ZtRinvZ = ZtRinv * Z

    # Build full coefficient matrix
    total_size = p + q
    C = zeros(total_size, total_size)

    # Insert blocks
    C[1:p, 1:p] = XtRinvX
    C[1:p, (p+1):end] = XtRinvZ
    C[(p+1):end, 1:p] = ZtRinvX
    C[(p+1):end, (p+1):end] = ZtRinvZ + α * Matrix(A_inv)

    # Build right-hand side
    r = zeros(total_size)
    r[1:p] = XtRinv * y
    r[(p+1):end] = ZtRinv * y

    # Create MME system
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
        Dict(:animal => α * Matrix(A_inv))
    )
end

"""
    extract_breeding_values(model::AnimalModel, solutions::Dict)

Extract breeding values from solution dictionary.
"""
function extract_breeding_values(model::AnimalModel, solutions::Dict)
    return solutions[:animal]
end

"""
    compute_model_residuals(model::AnimalModel, solutions::Dict)

Compute residuals: e = y - Xβ̂ - Zâ
"""
function compute_model_residuals(model::AnimalModel, solutions::Dict)
    β = solutions[:fixed]
    a = solutions[:animal]

    return model.y - model.X * β - model.Z * a
end

"""
    predict(model::AnimalModel, solution::ModelSolution; include_random::Bool=true)

Generate predictions from fitted Animal Model.

ŷ = Xβ̂ + Zâ (if include_random=true)
ŷ = Xβ̂     (if include_random=false)
"""
function predict(model::AnimalModel, solution::ModelSolution; include_random::Bool=true)
    y_pred = model.X * solution.fixed_effects

    if include_random
        y_pred .+= model.Z * solution.breeding_values
    end

    return y_pred
end

"""
    validate_model(model::AnimalModel)

Validate Animal Model specification.
"""
function validate_model(model::AnimalModel)
    n = length(model.y)
    p = size(model.X, 2)
    q = size(model.Z, 2)
    n_ped = model.pedigree.n

    # Check dimensions
    @assert size(model.X, 1) == n "X must have $n rows"
    @assert size(model.Z, 1) == n "Z must have $n rows"
    @assert q == n_ped "Z columns ($q) must match pedigree size ($n_ped)"

    # Check variance components
    @assert model.σ²_a > 0 "Additive genetic variance must be positive"
    @assert model.σ²_e > 0 "Residual variance must be positive"

    # Check Z matrix
    row_sums = sum(model.Z, dims=2)
    if !all(s -> isapprox(s, 1.0) || isapprox(s, 0.0), row_sums)
        @warn "Z matrix rows should sum to 0 or 1"
    end

    return true
end

"""
    get_genetic_variance(model::AnimalModel)

Get additive genetic variance.
"""
function get_genetic_variance(model::AnimalModel)
    return model.σ²_a
end

"""
    get_residual_variance(model::AnimalModel)

Get residual variance.
"""
function get_residual_variance(model::AnimalModel)
    return model.σ²_e
end

"""
    get_observations(model::AnimalModel)

Get observation vector.
"""
function get_observations(model::AnimalModel)
    return model.y
end

# =============================================================================
# Convenience Functions for Animal Model
# =============================================================================

"""
    animal_model_simple(y, fixed_effects, pedigree; h²=0.3, σ²_p=nothing)

Simplified Animal Model construction for common cases.

# Arguments
- `y::Vector`: Observations
- `fixed_effects::Vector{Vector}`: Vector of fixed effect factor levels
- `pedigree::Pedigree`: Animal pedigree
- `h²::Float64`: Heritability (default 0.3)
- `σ²_p::Float64`: Phenotypic variance (default from data)

# Example
```julia
y = [4.5, 2.9, 3.9, 3.5, 5.0]
sex = [1, 1, 2, 2, 2]
ped = Pedigree(...)

model = animal_model_simple(y, [sex], ped, h²=0.25)
solution = solve(model)
```
"""
function animal_model_simple(y::Vector, fixed_effects::Vector{<:Vector}, pedigree::Pedigree;
                             h²::Float64=0.3, σ²_p::Union{Float64, Nothing}=nothing)
    n = length(y)

    # Estimate phenotypic variance if not provided
    if isnothing(σ²_p)
        σ²_p = var(y)
    end

    # Compute variance components
    σ²_a = h² * σ²_p
    σ²_e = (1 - h²) * σ²_p

    # Build X matrix from fixed effects
    X_blocks = Matrix{Float64}[]
    for fe in fixed_effects
        @assert length(fe) == n "Fixed effect vector must have length $n"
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

    # Z is identity for animals with observations
    # Assuming observations are for first n animals or need mapping

    return AnimalModel(
        y = y,
        X = X,
        Z = I,
        pedigree = pedigree,
        σ²_a = σ²_a,
        σ²_e = σ²_e
    )
end

"""
    ebv_summary(model::AnimalModel, solution::ModelSolution)

Generate summary table of estimated breeding values.

# Returns
- `DataFrame`: Summary with animal ID, EBV, reliability, accuracy, rank
"""
function ebv_summary(model::AnimalModel, solution::ModelSolution)
    n_animals = model.pedigree.n
    ebvs = solution.breeding_values
    rels = solution.reliabilities

    # Get original animal IDs
    animal_ids = [model.pedigree.reverse_map[i] for i in 1:n_animals]

    # Compute accuracy
    accuracies = isempty(rels) ? fill(NaN, n_animals) : sqrt.(max.(rels, 0))

    # Rank by EBV
    ranks = invperm(sortperm(ebvs, rev=true))

    return DataFrame(
        animal = animal_ids,
        ebv = round.(ebvs, digits=4),
        reliability = isempty(rels) ? fill(NaN, n_animals) : round.(rels, digits=4),
        accuracy = round.(accuracies, digits=4),
        rank = ranks
    )
end

"""
    parent_average(model::AnimalModel, solution::ModelSolution, animal)

Compute parent average EBV for an animal.

PA = (EBV_sire + EBV_dam) / 2

# Arguments
- `model::AnimalModel`: The model
- `solution::ModelSolution`: Model solution with EBVs
- `animal`: Animal identifier

# Returns
- `Float64`: Parent average breeding value
"""
function parent_average(model::AnimalModel, solution::ModelSolution, animal)
    ped = model.pedigree
    idx = haskey(ped.id_map, animal) ? ped.id_map[animal] : animal

    s = ped.sires[idx]
    d = ped.dams[idx]

    ebv_s = s > 0 ? solution.breeding_values[s] : 0.0
    ebv_d = d > 0 ? solution.breeding_values[d] : 0.0

    return 0.5 * (ebv_s + ebv_d)
end

"""
    mendelian_sampling(model::AnimalModel, solution::ModelSolution, animal)

Compute Mendelian sampling deviation for an animal.

MS = EBV - PA = EBV - 0.5*(EBV_sire + EBV_dam)

# Returns
- `Float64`: Mendelian sampling deviation
"""
function mendelian_sampling(model::AnimalModel, solution::ModelSolution, animal)
    ped = model.pedigree
    idx = haskey(ped.id_map, animal) ? ped.id_map[animal] : animal

    ebv = solution.breeding_values[idx]
    pa = parent_average(model, solution, animal)

    return ebv - pa
end
