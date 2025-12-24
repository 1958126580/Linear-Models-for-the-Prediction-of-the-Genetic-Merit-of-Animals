# =============================================================================
# Core Type Definitions for GeneticMeritModels
# =============================================================================
#
# This file defines the fundamental type hierarchy and data structures used
# throughout the package. The design follows Julia best practices for
# scientific computing with emphasis on type stability and performance.
#
# Reference: Mrode & Pocrnic (2024), Chapters 1-3
# =============================================================================

"""
    AbstractGeneticModel

Abstract supertype for all genetic evaluation models in this package.

All concrete model types (AnimalModel, SireModel, etc.) inherit from this type,
enabling polymorphic dispatch and consistent interface design.

# Interface Requirements

Subtypes must implement:
- `setup_mme(model)`: Construct mixed model equations
- `solve(model)`: Solve the model and return solutions
- `predict(model, data)`: Generate predictions from fitted model
- `breeding_values(model)`: Extract estimated breeding values
"""
abstract type AbstractGeneticModel end

"""
    AbstractVarianceEstimator

Abstract supertype for variance component estimation methods.

Subtypes include REML, EM-REML, AI-REML, and Gibbs sampling approaches.
"""
abstract type AbstractVarianceEstimator end

"""
    AbstractRelationshipMatrix

Abstract supertype for relationship matrices (A, G, H, D).

This abstraction allows unified handling of different relationship
structures in mixed model equations.
"""
abstract type AbstractRelationshipMatrix end

"""
    AbstractSolver

Abstract supertype for linear system solvers.

Subtypes implement different solution strategies:
- Direct methods (Cholesky, LU)
- Iterative methods (PCG, Gauss-Seidel, SOR)
"""
abstract type AbstractSolver end

# =============================================================================
# Solver Options and Configuration
# =============================================================================

"""
    SolverOptions

Configuration options for solving mixed model equations.

# Fields
- `method::Symbol`: Solution method (:direct, :pcg, :gauss_seidel, :sor)
- `max_iterations::Int`: Maximum iterations for iterative solvers
- `tolerance::Float64`: Convergence tolerance
- `preconditioner::Symbol`: Preconditioner type (:none, :diagonal, :jacobi, :ilu)
- `relaxation::Float64`: Relaxation parameter for SOR (ω ∈ (0, 2))
- `verbose::Bool`: Print iteration progress
- `check_positive_definite::Bool`: Verify positive definiteness of coefficient matrix

# Default Values
```julia
SolverOptions() # Uses direct Cholesky decomposition
SolverOptions(method=:pcg, max_iterations=1000, tolerance=1e-10)
```

# Reference
Mrode & Pocrnic (2024), Chapter 3, Section 3.5
"""
@kwdef struct SolverOptions
    method::Symbol = :direct
    max_iterations::Int = 5000
    tolerance::Float64 = 1e-12
    preconditioner::Symbol = :diagonal
    relaxation::Float64 = 1.0
    verbose::Bool = false
    check_positive_definite::Bool = true
    use_sparse::Bool = true
    memory_efficient::Bool = false
end

"""
    ConvergenceInfo

Information about solver convergence.

# Fields
- `converged::Bool`: Whether the solver converged
- `iterations::Int`: Number of iterations performed
- `final_residual::Float64`: Final residual norm
- `residual_history::Vector{Float64}`: History of residual norms
- `time_elapsed::Float64`: Computation time in seconds
"""
struct ConvergenceInfo
    converged::Bool
    iterations::Int
    final_residual::Float64
    residual_history::Vector{Float64}
    time_elapsed::Float64
end

# =============================================================================
# Variance Components
# =============================================================================

"""
    VarianceComponents

Container for variance-covariance components in genetic models.

# Fields
- `σ²_a::Union{Float64, Matrix{Float64}}`: Additive genetic variance (or covariance matrix)
- `σ²_e::Union{Float64, Matrix{Float64}}`: Residual variance (or covariance matrix)
- `σ²_pe::Union{Float64, Nothing}`: Permanent environmental variance
- `σ²_m::Union{Float64, Nothing}`: Maternal genetic variance
- `σ_am::Union{Float64, Nothing}`: Covariance between direct and maternal effects
- `σ²_c::Union{Float64, Nothing}`: Common environmental variance
- `σ²_s::Union{Float64, Nothing}`: Social/indirect genetic variance
- `σ_as::Union{Float64, Nothing}`: Covariance between direct and social effects

# Derived Quantities
These can be computed using accessor functions:
- `heritability(vc)`: h² = σ²_a / σ²_p
- `repeatability(vc)`: r = (σ²_a + σ²_pe) / σ²_p
- `phenotypic_variance(vc)`: σ²_p = σ²_a + σ²_pe + σ²_e + ...

# Reference
Mrode & Pocrnic (2024), Chapter 2, Table 2.1
"""
@kwdef mutable struct VarianceComponents
    σ²_a::Union{Float64, Matrix{Float64}} = 1.0
    σ²_e::Union{Float64, Matrix{Float64}} = 1.0
    σ²_pe::Union{Float64, Nothing} = nothing
    σ²_m::Union{Float64, Nothing} = nothing
    σ_am::Union{Float64, Nothing} = nothing
    σ²_c::Union{Float64, Nothing} = nothing
    σ²_s::Union{Float64, Nothing} = nothing
    σ_as::Union{Float64, Nothing} = nothing
    σ²_d::Union{Float64, Nothing} = nothing  # Dominance variance
end

"""
    phenotypic_variance(vc::VarianceComponents)

Compute total phenotypic variance from variance components.

σ²_p = σ²_a + σ²_pe + σ²_m + σ²_c + σ²_e + ...

# Arguments
- `vc::VarianceComponents`: Variance component estimates

# Returns
- `Float64`: Total phenotypic variance
"""
function phenotypic_variance(vc::VarianceComponents)
    σ²_p = vc.σ²_a isa Matrix ? vc.σ²_a[1,1] : vc.σ²_a
    σ²_p += vc.σ²_e isa Matrix ? vc.σ²_e[1,1] : vc.σ²_e

    !isnothing(vc.σ²_pe) && (σ²_p += vc.σ²_pe)
    !isnothing(vc.σ²_m) && (σ²_p += vc.σ²_m)
    !isnothing(vc.σ²_c) && (σ²_p += vc.σ²_c)
    !isnothing(vc.σ²_s) && (σ²_p += vc.σ²_s)
    !isnothing(vc.σ²_d) && (σ²_p += vc.σ²_d)

    return σ²_p
end

"""
    heritability(vc::VarianceComponents)

Compute narrow-sense heritability.

h² = σ²_a / σ²_p

# Reference
Mrode & Pocrnic (2024), Chapter 2, Equation 2.1
"""
function heritability(vc::VarianceComponents)
    σ²_a = vc.σ²_a isa Matrix ? vc.σ²_a[1,1] : vc.σ²_a
    return σ²_a / phenotypic_variance(vc)
end

"""
    repeatability(vc::VarianceComponents)

Compute repeatability for repeated records models.

r = (σ²_a + σ²_pe) / σ²_p

# Reference
Mrode & Pocrnic (2024), Chapter 7
"""
function repeatability(vc::VarianceComponents)
    σ²_a = vc.σ²_a isa Matrix ? vc.σ²_a[1,1] : vc.σ²_a
    σ²_pe = isnothing(vc.σ²_pe) ? 0.0 : vc.σ²_pe
    return (σ²_a + σ²_pe) / phenotypic_variance(vc)
end

# =============================================================================
# Model Solutions
# =============================================================================

"""
    ModelSolution{T<:AbstractGeneticModel}

Container for solutions from a fitted genetic model.

# Fields
- `model::T`: The fitted model
- `fixed_effects::Vector{Float64}`: Estimated fixed effects (β̂)
- `random_effects::Dict{Symbol, Vector{Float64}}`: Estimated random effects
- `breeding_values::Vector{Float64}`: Estimated breeding values (EBV/GEBV)
- `reliabilities::Vector{Float64}`: Reliability of breeding values (r²)
- `pev::Vector{Float64}`: Prediction error variance
- `residuals::Vector{Float64}`: Model residuals (ê = y - Xβ̂ - Zû)
- `convergence::ConvergenceInfo`: Convergence information
- `log_likelihood::Float64`: Log-likelihood at solution (for REML)
- `coefficient_matrix::AbstractMatrix`: The MME coefficient matrix (C)
- `rhs_vector::Vector{Float64}`: The right-hand side vector (r)

# Accessing Results
```julia
sol = solve(model)
sol.breeding_values      # EBVs
sol.reliabilities        # Reliabilities
sol.fixed_effects        # Fixed effect estimates
sol[:animal_effect]      # Access specific random effect
```

# Reference
Mrode & Pocrnic (2024), Chapter 3
"""
mutable struct ModelSolution{T<:AbstractGeneticModel}
    model::T
    fixed_effects::Vector{Float64}
    random_effects::Dict{Symbol, Vector{Float64}}
    breeding_values::Vector{Float64}
    reliabilities::Vector{Float64}
    pev::Vector{Float64}
    residuals::Vector{Float64}
    convergence::ConvergenceInfo
    log_likelihood::Float64
    coefficient_matrix::Union{AbstractMatrix, Nothing}
    rhs_vector::Union{Vector{Float64}, Nothing}
end

# Accessor for random effects by name
function Base.getindex(sol::ModelSolution, name::Symbol)
    return sol.random_effects[name]
end

function Base.haskey(sol::ModelSolution, name::Symbol)
    return haskey(sol.random_effects, name)
end

# =============================================================================
# Mixed Model Equations System
# =============================================================================

"""
    MMESystem

Representation of mixed model equations (MME) system.

The mixed model equations have the form:
    C * θ = r

where:
- C is the coefficient matrix
- θ is the vector of solutions [β̂; û]
- r is the right-hand side vector

# Fields
- `C::AbstractMatrix{Float64}`: Coefficient matrix (left-hand side)
- `r::Vector{Float64}`: Right-hand side vector
- `n_fixed::Int`: Number of fixed effects
- `n_random::Dict{Symbol, Int}`: Number of each random effect type
- `effect_names::Vector{Symbol}`: Names of effects in order
- `effect_ranges::Dict{Symbol, UnitRange{Int}}`: Index ranges for each effect

# Structure of C matrix
```
C = | X'R⁻¹X    X'R⁻¹Z₁   X'R⁻¹Z₂   ... |
    | Z₁'R⁻¹X   Z₁'R⁻¹Z₁+G₁⁻¹   Z₁'R⁻¹Z₂  ... |
    | Z₂'R⁻¹X   Z₂'R⁻¹Z₁   Z₂'R⁻¹Z₂+G₂⁻¹ ... |
    |  ...       ...        ...      ... |
```

# Reference
Mrode & Pocrnic (2024), Chapter 3, Equations 3.1-3.10
Henderson (1984), "Applications of Linear Models in Animal Breeding"
"""
mutable struct MMESystem
    C::AbstractMatrix{Float64}
    r::Vector{Float64}
    n_fixed::Int
    n_random::Dict{Symbol, Int}
    effect_names::Vector{Symbol}
    effect_ranges::Dict{Symbol, UnitRange{Int}}
    R_inv::Union{AbstractMatrix{Float64}, Nothing}
    G_inv::Dict{Symbol, AbstractMatrix{Float64}}
end

"""
    MMESystem()

Create an empty MME system for incremental construction.
"""
function MMESystem()
    return MMESystem(
        spzeros(0, 0),
        Float64[],
        0,
        Dict{Symbol, Int}(),
        Symbol[],
        Dict{Symbol, UnitRange{Int}}(),
        nothing,
        Dict{Symbol, AbstractMatrix{Float64}}()
    )
end

# =============================================================================
# Observation and Effect Types
# =============================================================================

"""
    Observation{T}

A single phenotypic observation with associated metadata.

# Fields
- `id::Int`: Animal identifier
- `value::T`: Observed phenotypic value
- `trait::Symbol`: Trait name (for multivariate models)
- `time::Union{Float64, Nothing}`: Time/age at observation (for longitudinal)
- `weight::Float64`: Observation weight (default 1.0)
- `group::Int`: Contemporary group or fixed effect level
"""
@kwdef struct Observation{T<:Real}
    id::Int
    value::T
    trait::Symbol = :trait1
    time::Union{Float64, Nothing} = nothing
    weight::Float64 = 1.0
    group::Int = 1
end

"""
    FixedEffect

Specification of a fixed effect in the model.

# Fields
- `name::Symbol`: Effect name
- `levels::Vector{Any}`: Factor levels or :continuous for covariates
- `type::Symbol`: :factor or :covariate
- `contrasts::Symbol`: Contrast coding (:treatment, :sum, :helmert)
"""
@kwdef struct FixedEffect
    name::Symbol
    levels::Union{Vector{Any}, Symbol}
    type::Symbol = :factor
    contrasts::Symbol = :treatment
end

"""
    RandomEffect

Specification of a random effect in the model.

# Fields
- `name::Symbol`: Effect name
- `n_levels::Int`: Number of levels
- `variance_ratio::Float64`: λ = σ²_e / σ²_effect (alpha in Mrode)
- `G_structure::Symbol`: Covariance structure (:diagonal, :A, :G, :I)
- `relationship_matrix::Union{AbstractMatrix, Nothing}`: Associated relationship matrix
"""
@kwdef struct RandomEffect
    name::Symbol
    n_levels::Int
    variance_ratio::Float64
    G_structure::Symbol = :I
    relationship_matrix::Union{AbstractMatrix, Nothing} = nothing
end

# =============================================================================
# Genetic Parameters Containers
# =============================================================================

"""
    GeneticCorrelation

Container for genetic correlation between traits.

# Fields
- `trait1::Symbol`: First trait
- `trait2::Symbol`: Second trait
- `correlation::Float64`: Genetic correlation (rg)
- `se::Float64`: Standard error of correlation estimate
"""
struct GeneticCorrelation
    trait1::Symbol
    trait2::Symbol
    correlation::Float64
    se::Float64
end

"""
    TraitParameters

Comprehensive genetic parameters for a single trait.

# Fields
- `name::Symbol`: Trait name
- `h2::Float64`: Heritability
- `σ²_a::Float64`: Additive genetic variance
- `σ²_e::Float64`: Residual variance
- `σ²_p::Float64`: Phenotypic variance
- `se_h2::Float64`: Standard error of heritability
"""
@kwdef struct TraitParameters
    name::Symbol
    h2::Float64
    σ²_a::Float64
    σ²_e::Float64
    σ²_p::Float64
    se_h2::Float64 = NaN
end

# =============================================================================
# Result Formatting Types
# =============================================================================

"""
    EBVResult

Formatted result for estimated breeding value.

# Fields
- `animal_id::Int`: Animal identifier
- `ebv::Float64`: Estimated breeding value
- `accuracy::Float64`: Selection accuracy (correlation between true and estimated BV)
- `reliability::Float64`: Reliability (r² = accuracy²)
- `pev::Float64`: Prediction error variance
- `rank::Int`: Rank among all animals
"""
struct EBVResult
    animal_id::Int
    ebv::Float64
    accuracy::Float64
    reliability::Float64
    pev::Float64
    rank::Int
end

"""
    FixedEffectResult

Formatted result for fixed effect estimate.

# Fields
- `name::Symbol`: Effect name
- `level::Any`: Factor level
- `estimate::Float64`: Parameter estimate
- `se::Float64`: Standard error
- `t_value::Float64`: t-statistic
- `p_value::Float64`: p-value (two-sided)
"""
struct FixedEffectResult
    name::Symbol
    level::Any
    estimate::Float64
    se::Float64
    t_value::Float64
    p_value::Float64
end

# =============================================================================
# Type Aliases for Convenience
# =============================================================================

"""Type alias for sparse coefficient matrix."""
const SparseCoefMatrix = SparseMatrixCSC{Float64, Int}

"""Type alias for dense coefficient matrix."""
const DenseCoefMatrix = Matrix{Float64}

"""Type alias for relationship matrix."""
const RelMatrix = Union{SparseMatrixCSC{Float64, Int}, Matrix{Float64}}

"""Type alias for genotype matrix (animals × markers)."""
const GenoMatrix = Matrix{Union{Float64, Int8}}

# =============================================================================
# Pretty Printing
# =============================================================================

function Base.show(io::IO, vc::VarianceComponents)
    println(io, "VarianceComponents:")
    println(io, "  σ²_a (additive genetic):  ", vc.σ²_a)
    println(io, "  σ²_e (residual):          ", vc.σ²_e)
    !isnothing(vc.σ²_pe) && println(io, "  σ²_pe (perm. environ.):   ", vc.σ²_pe)
    !isnothing(vc.σ²_m) && println(io, "  σ²_m (maternal genetic):  ", vc.σ²_m)
    !isnothing(vc.σ_am) && println(io, "  σ_am (direct-maternal):   ", vc.σ_am)
    !isnothing(vc.σ²_c) && println(io, "  σ²_c (common environ.):   ", vc.σ²_c)
    !isnothing(vc.σ²_s) && println(io, "  σ²_s (social/indirect):   ", vc.σ²_s)
    println(io, "  ─────────────────────────────────")
    println(io, "  h² (heritability):        ", round(heritability(vc), digits=4))
end

function Base.show(io::IO, sol::ModelSolution)
    println(io, "ModelSolution:")
    println(io, "  Model type:      ", typeof(sol.model).name.name)
    println(io, "  Fixed effects:   ", length(sol.fixed_effects), " parameters")
    println(io, "  Random effects:  ", join(keys(sol.random_effects), ", "))
    println(io, "  Breeding values: ", length(sol.breeding_values), " animals")
    println(io, "  Converged:       ", sol.convergence.converged)
    println(io, "  Iterations:      ", sol.convergence.iterations)
    println(io, "  Log-likelihood:  ", round(sol.log_likelihood, digits=4))
end

function Base.show(io::IO, mme::MMESystem)
    n = size(mme.C, 1)
    nnz_count = isa(mme.C, SparseMatrixCSC) ? nnz(mme.C) : count(!iszero, mme.C)
    density = nnz_count / (n * n) * 100

    println(io, "MMESystem:")
    println(io, "  Equations:       ", n)
    println(io, "  Fixed effects:   ", mme.n_fixed)
    println(io, "  Random effects:  ", join(["$(k): $(v)" for (k,v) in mme.n_random], ", "))
    println(io, "  Matrix density:  ", round(density, digits=2), "%")
    println(io, "  Matrix type:     ", typeof(mme.C).name.name)
end

function Base.show(io::IO, conv::ConvergenceInfo)
    println(io, "ConvergenceInfo:")
    println(io, "  Converged:       ", conv.converged)
    println(io, "  Iterations:      ", conv.iterations)
    println(io, "  Final residual:  ", @sprintf("%.2e", conv.final_residual))
    println(io, "  Time elapsed:    ", round(conv.time_elapsed, digits=3), " seconds")
end
