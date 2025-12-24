# =============================================================================
# Mixed Model Equations (MME) Construction
# =============================================================================
#
# This file implements the construction and manipulation of Henderson's
# Mixed Model Equations (MME) for genetic evaluation.
#
# The general linear mixed model is:
#     y = Xβ + Zu + e
#
# where:
#     y = vector of observations
#     X = design matrix for fixed effects
#     β = vector of fixed effects
#     Z = design matrix for random effects
#     u = vector of random effects ~ N(0, Gσ²_u)
#     e = vector of residuals ~ N(0, Rσ²_e)
#
# Henderson's Mixed Model Equations:
#     | X'R⁻¹X    X'R⁻¹Z  | | β̂ |   | X'R⁻¹y |
#     | Z'R⁻¹X  Z'R⁻¹Z+G⁻¹| | û | = | Z'R⁻¹y |
#
# Reference: Mrode & Pocrnic (2024), Chapter 3
#            Henderson (1984), "Applications of Linear Models in Animal Breeding"
# =============================================================================

"""
    setup_mme(X::AbstractMatrix, Z::AbstractMatrix, y::AbstractVector,
              G_inv::AbstractMatrix, R_inv::AbstractMatrix;
              sparse::Bool=true)

Construct Mixed Model Equations from design matrices and variance components.

# Model
    y = Xβ + Zu + e

with:
    u ~ N(0, G)
    e ~ N(0, R)

# Arguments
- `X::AbstractMatrix`: Design matrix for fixed effects (n × p)
- `Z::AbstractMatrix`: Design matrix for random effects (n × q)
- `y::AbstractVector`: Vector of observations (n × 1)
- `G_inv::AbstractMatrix`: Inverse of random effect covariance matrix (q × q)
- `R_inv::AbstractMatrix`: Inverse of residual covariance matrix (n × n)
- `sparse::Bool`: Use sparse matrix representation (default: true)

# Returns
- `MMESystem`: Complete MME system ready for solving

# Mathematical Details

The coefficient matrix C has structure:
    C = | X'R⁻¹X    X'R⁻¹Z    |
        | Z'R⁻¹X  Z'R⁻¹Z + G⁻¹ |

The right-hand side vector r is:
    r = | X'R⁻¹y |
        | Z'R⁻¹y |

# Example
```julia
# Simple animal model setup
X = [1 0; 1 0; 1 0; 0 1; 0 1]  # 2 fixed effect levels
Z = I(5)                        # Identity for 5 animals
y = [4.5, 2.9, 3.9, 3.5, 5.0]

A_inv = inverse_relationship_matrix(pedigree)
α = σ²_e / σ²_a  # Variance ratio

mme = setup_mme(X, Z, y, α * A_inv, I(5))
```

# Reference
Mrode & Pocrnic (2024), Chapter 3, Equations 3.1-3.5
Henderson (1984), Chapter 3
"""
function setup_mme(X::AbstractMatrix, Z::AbstractMatrix, y::AbstractVector,
                   G_inv::AbstractMatrix, R_inv::AbstractMatrix;
                   sparse::Bool=true)
    n = length(y)
    p = size(X, 2)
    q = size(Z, 2)

    # Validate dimensions
    @assert size(X, 1) == n "X has wrong number of rows"
    @assert size(Z, 1) == n "Z has wrong number of rows"
    @assert size(G_inv, 1) == size(G_inv, 2) == q "G_inv dimensions don't match Z"
    @assert size(R_inv, 1) == size(R_inv, 2) == n "R_inv dimensions don't match observations"

    # Precompute common terms
    XtRinv = X' * R_inv
    ZtRinv = Z' * R_inv

    # Build coefficient matrix blocks
    XtRinvX = XtRinv * X
    XtRinvZ = XtRinv * Z
    ZtRinvX = ZtRinv * X
    ZtRinvZ = ZtRinv * Z

    # Build full coefficient matrix
    total_size = p + q
    if sparse
        C = spzeros(total_size, total_size)
    else
        C = zeros(total_size, total_size)
    end

    # Insert blocks
    C[1:p, 1:p] = XtRinvX
    C[1:p, (p+1):end] = XtRinvZ
    C[(p+1):end, 1:p] = ZtRinvX
    C[(p+1):end, (p+1):end] = ZtRinvZ + G_inv

    # Build right-hand side
    r = zeros(total_size)
    r[1:p] = XtRinv * y
    r[(p+1):end] = ZtRinv * y

    # Create MME system
    effect_ranges = Dict(
        :fixed => 1:p,
        :random => (p+1):(p+q)
    )

    return MMESystem(
        C,
        r,
        p,
        Dict(:random => q),
        [:fixed, :random],
        effect_ranges,
        R_inv,
        Dict(:random => G_inv)
    )
end

"""
    setup_mme_animal_model(X::AbstractMatrix, Z::AbstractMatrix, y::AbstractVector,
                           A_inv::AbstractMatrix, σ²_a::Float64, σ²_e::Float64;
                           sparse::Bool=true)

Construct MME specifically for the animal model.

This is a convenience function that handles the variance ratio calculation
and sets up the standard animal model MME.

# Model
    y = Xβ + Za + e

with:
    a ~ N(0, Aσ²_a)
    e ~ N(0, Iσ²_e)

# Arguments
- `X::AbstractMatrix`: Fixed effects design matrix
- `Z::AbstractMatrix`: Random effects design matrix
- `y::AbstractVector`: Observations
- `A_inv::AbstractMatrix`: Inverse of numerator relationship matrix
- `σ²_a::Float64`: Additive genetic variance
- `σ²_e::Float64`: Residual variance
- `sparse::Bool`: Use sparse representation

# Returns
- `MMESystem`: Complete MME system

# Mathematical Details

The variance ratio α = σ²_e / σ²_a is used to scale A⁻¹:

    C = | X'X    X'Z       |
        | Z'X  Z'Z + αA⁻¹  |

# Reference
Mrode & Pocrnic (2024), Chapter 3, Example 3.1
"""
function setup_mme_animal_model(X::AbstractMatrix, Z::AbstractMatrix, y::AbstractVector,
                                A_inv::AbstractMatrix, σ²_a::Float64, σ²_e::Float64;
                                sparse::Bool=true)
    n = length(y)
    α = σ²_e / σ²_a

    # For simple case with R = Iσ²_e, we can simplify
    R_inv = (1.0 / σ²_e) * I(n)
    G_inv = α * A_inv

    return setup_mme(X, Z, y, Matrix(G_inv), Matrix(R_inv), sparse=sparse)
end

"""
    setup_mme_sire_model(X::AbstractMatrix, Z::AbstractMatrix, y::AbstractVector,
                         A_inv_sires::AbstractMatrix, σ²_s::Float64, σ²_e::Float64;
                         sparse::Bool=true)

Construct MME for the sire model.

# Model
    y = Xβ + Zs + e

with:
    s ~ N(0, Aσ²_s) where σ²_s = σ²_a/4
    e ~ N(0, Iσ²_e) where σ²_e includes 3/4 of genetic variance

# Arguments
- `X::AbstractMatrix`: Fixed effects design matrix
- `Z::AbstractMatrix`: Design matrix linking observations to sires
- `y::AbstractVector`: Observations
- `A_inv_sires::AbstractMatrix`: Inverse relationship matrix among sires
- `σ²_s::Float64`: Sire variance (= σ²_a / 4)
- `σ²_e::Float64`: Residual variance

# Returns
- `MMESystem`: Complete MME system

# Reference
Mrode & Pocrnic (2024), Chapter 4
"""
function setup_mme_sire_model(X::AbstractMatrix, Z::AbstractMatrix, y::AbstractVector,
                              A_inv_sires::AbstractMatrix, σ²_s::Float64, σ²_e::Float64;
                              sparse::Bool=true)
    n = length(y)
    α = σ²_e / σ²_s

    R_inv = (1.0 / σ²_e) * I(n)
    G_inv = α * A_inv_sires

    return setup_mme(X, Z, y, Matrix(G_inv), Matrix(R_inv), sparse=sparse)
end

"""
    setup_mme_repeatability(X::AbstractMatrix, Z_a::AbstractMatrix, Z_pe::AbstractMatrix,
                            y::AbstractVector, A_inv::AbstractMatrix,
                            σ²_a::Float64, σ²_pe::Float64, σ²_e::Float64;
                            sparse::Bool=true)

Construct MME for repeatability model with permanent environmental effects.

# Model
    y = Xβ + Z_a*a + Z_pe*pe + e

with:
    a ~ N(0, Aσ²_a)     # Additive genetic effects
    pe ~ N(0, Iσ²_pe)   # Permanent environmental effects
    e ~ N(0, Iσ²_e)     # Temporary environmental effects

# Arguments
- `X::AbstractMatrix`: Fixed effects design matrix
- `Z_a::AbstractMatrix`: Design matrix for additive genetic effects
- `Z_pe::AbstractMatrix`: Design matrix for permanent environmental effects
- `y::AbstractVector`: Observations
- `A_inv::AbstractMatrix`: Inverse relationship matrix
- `σ²_a::Float64`: Additive genetic variance
- `σ²_pe::Float64`: Permanent environmental variance
- `σ²_e::Float64`: Residual variance

# Returns
- `MMESystem`: Complete MME system

# Mathematical Details

The coefficient matrix has structure:
    | X'X       X'Z_a         X'Z_pe        |
    | Z_a'X   Z_a'Z_a + α₁A⁻¹  Z_a'Z_pe     |
    | Z_pe'X   Z_pe'Z_a      Z_pe'Z_pe + α₂I |

where α₁ = σ²_e/σ²_a and α₂ = σ²_e/σ²_pe

# Reference
Mrode & Pocrnic (2024), Chapter 7
"""
function setup_mme_repeatability(X::AbstractMatrix, Z_a::AbstractMatrix, Z_pe::AbstractMatrix,
                                 y::AbstractVector, A_inv::AbstractMatrix,
                                 σ²_a::Float64, σ²_pe::Float64, σ²_e::Float64;
                                 sparse::Bool=true)
    n = length(y)
    p = size(X, 2)
    q_a = size(Z_a, 2)
    q_pe = size(Z_pe, 2)

    α_a = σ²_e / σ²_a    # Variance ratio for genetic effects
    α_pe = σ²_e / σ²_pe  # Variance ratio for permanent environmental

    # Build extended design matrix
    Z = hcat(Z_a, Z_pe)

    # Build block-diagonal G inverse
    G_inv_blocks = [α_a * A_inv, α_pe * I(q_pe)]
    G_inv = direct_sum(G_inv_blocks)

    # Standard R inverse
    R_inv = I(n)

    mme = setup_mme(X, Z, y, Matrix(G_inv), Matrix(R_inv), sparse=sparse)

    # Update effect ranges
    mme.n_random = Dict(:animal => q_a, :pe => q_pe)
    mme.effect_ranges = Dict(
        :fixed => 1:p,
        :animal => (p+1):(p+q_a),
        :pe => (p+q_a+1):(p+q_a+q_pe)
    )

    return mme
end

"""
    setup_mme_multivariate(X::AbstractMatrix, Z::AbstractMatrix, y::AbstractVector,
                           trait_indices::Vector{Int}, G0::AbstractMatrix, R0::AbstractMatrix,
                           A_inv::AbstractMatrix; sparse::Bool=true)

Construct MME for multivariate (multi-trait) animal model.

# Model (for t traits)
    y* = X*β + Z*a + e

where y* is the stacked vector of observations sorted by trait.

# Arguments
- `X::AbstractMatrix`: Fixed effects design matrix (for stacked data)
- `Z::AbstractMatrix`: Random effects design matrix (for stacked data)
- `y::AbstractVector`: Stacked observations (sorted by trait)
- `trait_indices::Vector{Int}`: Trait identifier for each observation
- `G0::AbstractMatrix`: Genetic covariance matrix between traits (t × t)
- `R0::AbstractMatrix`: Residual covariance matrix between traits (t × t)
- `A_inv::AbstractMatrix`: Inverse relationship matrix

# Returns
- `MMESystem`: Complete MME system

# Mathematical Details

For t traits and q animals:
    G = G₀ ⊗ A (tq × tq)
    G⁻¹ = G₀⁻¹ ⊗ A⁻¹

The coefficient matrix is built using Kronecker products.

# Reference
Mrode & Pocrnic (2024), Chapter 5
"""
function setup_mme_multivariate(X::AbstractMatrix, Z::AbstractMatrix, y::AbstractVector,
                                trait_indices::Vector{Int}, G0::AbstractMatrix, R0::AbstractMatrix,
                                A_inv::AbstractMatrix; sparse::Bool=true)
    n = length(y)
    p = size(X, 2)
    q = size(Z, 2)
    t = size(G0, 1)  # Number of traits

    # Compute inverse covariance matrices
    G0_inv = inv(G0)
    R0_inv = inv(R0)

    # Build G inverse using Kronecker product
    G_inv = kron(G0_inv, A_inv)

    # Build R inverse - this depends on data structure
    # For balanced data, R_inv = R0_inv ⊗ I
    # For unbalanced data, need to handle missing values
    n_per_trait = n ÷ t
    R_inv = kron(R0_inv, I(n_per_trait))

    return setup_mme(X, Z, y, Matrix(G_inv), Matrix(R_inv), sparse=sparse)
end

"""
    setup_mme_maternal(X::AbstractMatrix, Z_a::AbstractMatrix, Z_m::AbstractMatrix,
                       y::AbstractVector, A_inv::AbstractMatrix,
                       G0::AbstractMatrix, σ²_e::Float64;
                       sparse::Bool=true)

Construct MME for maternal effects model.

# Model
    y = Xβ + Z_a*a + Z_m*m + e

with:
    | a |     | σ²_a   σ_am |
    | m | ~ N(0, | σ_am  σ²_m | ⊗ A)

    e ~ N(0, Iσ²_e)

# Arguments
- `X::AbstractMatrix`: Fixed effects design matrix
- `Z_a::AbstractMatrix`: Design matrix for direct genetic effects
- `Z_m::AbstractMatrix`: Design matrix for maternal genetic effects
- `y::AbstractVector`: Observations
- `A_inv::AbstractMatrix`: Inverse relationship matrix
- `G0::AbstractMatrix`: 2×2 covariance matrix for direct and maternal effects
- `σ²_e::Float64`: Residual variance

# Returns
- `MMESystem`: Complete MME system

# Reference
Mrode & Pocrnic (2024), Chapter 6
"""
function setup_mme_maternal(X::AbstractMatrix, Z_a::AbstractMatrix, Z_m::AbstractMatrix,
                            y::AbstractVector, A_inv::AbstractMatrix,
                            G0::AbstractMatrix, σ²_e::Float64;
                            sparse::Bool=true)
    n = length(y)
    p = size(X, 2)
    q = size(Z_a, 2)

    # G0 is the 2×2 covariance matrix [σ²_a, σ_am; σ_am, σ²_m]
    G0_inv = inv(G0)

    # Build G inverse using Kronecker product: G⁻¹ = G₀⁻¹ ⊗ A⁻¹
    G_inv = kron(G0_inv, A_inv)

    # Extended design matrix [Z_a | Z_m]
    Z = hcat(Z_a, Z_m)

    # Standard residual structure
    R_inv = (1.0 / σ²_e) * I(n)

    mme = setup_mme(X, Z, y, Matrix(G_inv), Matrix(R_inv), sparse=sparse)

    # Update effect descriptions
    mme.n_random = Dict(:direct => q, :maternal => q)
    mme.effect_ranges = Dict(
        :fixed => 1:p,
        :direct => (p+1):(p+q),
        :maternal => (p+q+1):(p+2q)
    )

    return mme
end

"""
    add_equations!(mme::MMESystem, C_add::AbstractMatrix, r_add::AbstractVector,
                   effect_name::Symbol)

Add equations to an existing MME system.

Used for incrementally building complex models or adding constraints.

# Arguments
- `mme::MMESystem`: Existing MME system (modified in place)
- `C_add::AbstractMatrix`: Additional coefficient matrix block
- `r_add::AbstractVector`: Additional RHS elements
- `effect_name::Symbol`: Name for the new effect

# Reference
Used in building complex models with multiple random effects.
"""
function add_equations!(mme::MMESystem, C_add::AbstractMatrix, r_add::AbstractVector,
                        effect_name::Symbol)
    old_size = size(mme.C, 1)
    add_size = size(C_add, 1)
    new_size = old_size + add_size

    # Extend coefficient matrix
    if issparse(mme.C)
        C_new = spzeros(new_size, new_size)
    else
        C_new = zeros(new_size, new_size)
    end

    # Copy existing data
    C_new[1:old_size, 1:old_size] = mme.C

    # Add new block (lower right)
    C_new[(old_size+1):new_size, (old_size+1):new_size] = C_add

    # Extend RHS
    r_new = vcat(mme.r, r_add)

    # Update MME system
    mme.C = C_new
    mme.r = r_new
    mme.n_random[effect_name] = add_size
    push!(mme.effect_names, effect_name)
    mme.effect_ranges[effect_name] = (old_size+1):new_size

    return mme
end

"""
    absorb_fixed_effects(mme::MMESystem)

Absorb fixed effects from MME to create reduced system.

Returns a system with only random effects, useful when fixed effects
are nuisance parameters.

# Arguments
- `mme::MMESystem`: Full MME system

# Returns
- `(C_reduced, r_reduced)`: Reduced coefficient matrix and RHS

# Mathematical Details

Given:
    | C₁₁  C₁₂ | | β̂ |   | r₁ |
    | C₂₁  C₂₂ | | û | = | r₂ |

Returns:
    C* = C₂₂ - C₂₁C₁₁⁻C₁₂
    r* = r₂ - C₂₁C₁₁⁻r₁

where C₁₁⁻ is a generalized inverse.

# Reference
Henderson (1984), Chapter 4
Mrode & Pocrnic (2024), Chapter 3, Section 3.4
"""
function absorb_fixed_effects(mme::MMESystem)
    p = mme.n_fixed
    fixed_indices = collect(1:p)

    return absorption(mme.C, mme.r, fixed_indices)
end

"""
    extract_solutions(θ::AbstractVector, mme::MMESystem)

Extract and organize solutions from the solution vector.

# Arguments
- `θ::AbstractVector`: Solution vector from MME
- `mme::MMESystem`: MME system with effect information

# Returns
- `Dict{Symbol, Vector{Float64}}`: Solutions organized by effect type
"""
function extract_solutions(θ::AbstractVector, mme::MMESystem)
    solutions = Dict{Symbol, Vector{Float64}}()

    for (name, range) in mme.effect_ranges
        solutions[name] = θ[range]
    end

    return solutions
end

"""
    coefficient_matrix_diagnostics(mme::MMESystem)

Compute diagnostic statistics for the MME coefficient matrix.

# Returns
- `NamedTuple` with:
  - `dimension`: Matrix size
  - `density`: Proportion of non-zero elements
  - `condition_number`: Condition number (expensive for large systems)
  - `positive_definite`: Whether matrix is positive definite
  - `symmetric`: Whether matrix is symmetric (should always be true)

# Reference
Mrode & Pocrnic (2024), Chapter 3, Section 3.5
"""
function coefficient_matrix_diagnostics(mme::MMESystem)
    C = mme.C
    n = size(C, 1)

    # Compute density
    if issparse(C)
        nnz_count = nnz(C)
    else
        nnz_count = count(!iszero, C)
    end
    density = nnz_count / (n * n)

    # Check symmetry
    symmetric = isapprox(C, C', rtol=1e-10)

    # Check positive definiteness (only for smaller matrices)
    pos_def = n < 1000 ? is_positive_definite(C) : nothing

    # Compute condition number (only for smaller matrices)
    cond_num = n < 500 ? cond(Matrix(C)) : nothing

    return (
        dimension = n,
        n_fixed = mme.n_fixed,
        n_random = mme.n_random,
        density = density,
        sparsity = 1 - density,
        condition_number = cond_num,
        positive_definite = pos_def,
        symmetric = symmetric
    )
end
