# =============================================================================
# Random Regression Model for Longitudinal Data
# =============================================================================
#
# This file implements Random Regression Models (RRM) for analyzing
# longitudinal/repeated measures data where the trajectory over time
# is of interest. Common applications include:
# - Test-day milk yields in dairy cattle
# - Growth curves
# - Feed intake over time
#
# Reference: Mrode & Pocrnic (2024), Chapter 9
#            Schaeffer (2004), "Application of random regression models"
# =============================================================================

"""
    RandomRegressionModel

Random Regression Model for longitudinal genetic data.

# Model
    y_ij = Σ_k β_k*φ_k(t_ij) + Σ_k a_ik*φ_k(t_ij) + Σ_k p_ik*φ_k(t_ij) + e_ij

where:
- y_ij: j-th observation on animal i at time t_ij
- φ_k(t): k-th basis function evaluated at time t
- β_k: Fixed regression coefficients
- a_ik: Random regression coefficients for additive genetic effect
- p_ik: Random regression coefficients for permanent environment
- e_ij: Residual

# Basis Functions
- Legendre polynomials (recommended)
- Splines (B-splines)
- Wilmink function (for lactation)
- Ali-Schaeffer function

# Fields
- `y::Vector{Float64}`: Observations
- `t::Vector{Float64}`: Time points
- `animal_ids::Vector{Int}`: Animal for each observation
- `X::Matrix{Float64}`: Fixed effects design matrix
- `Φ::Matrix{Float64}`: Basis function matrix
- `pedigree::Pedigree`: Pedigree
- `order_genetic::Int`: Order of polynomial for genetic RR
- `order_pe::Int`: Order of polynomial for PE
- `K_a::Matrix{Float64}`: Covariance matrix for genetic RR coefficients
- `K_pe::Matrix{Float64}`: Covariance matrix for PE RR coefficients
- `σ²_e::Vector{Float64}`: Residual variance (may vary with time)

# Reference
Mrode & Pocrnic (2024), Chapter 9
"""
mutable struct RandomRegressionModel <: AbstractGeneticModel
    y::Vector{Float64}
    t::Vector{Float64}
    animal_ids::Vector{Int}
    X::Matrix{Float64}
    Φ::Matrix{Float64}
    pedigree::Pedigree
    order_genetic::Int
    order_pe::Int
    K_a::Matrix{Float64}
    K_pe::Matrix{Float64}
    σ²_e::Float64
    basis_type::Symbol
    variance_components::VarianceComponents
end

"""
    legendre_polynomials(t::Float64, order::Int; normalized::Bool=true)

Compute Legendre polynomials up to specified order.

# Arguments
- `t::Float64`: Time point (should be standardized to [-1, 1])
- `order::Int`: Maximum polynomial order (0-based)
- `normalized::Bool`: Use normalized polynomials

# Returns
- `Vector{Float64}`: Polynomial values [P_0(t), P_1(t), ..., P_order(t)]
"""
function legendre_polynomials(t::Float64, order::Int; normalized::Bool=true)
    P = zeros(order + 1)

    P[1] = 1.0
    if order >= 1
        P[2] = t
    end

    for k in 2:order
        P[k+1] = ((2k - 1) * t * P[k] - (k - 1) * P[k-1]) / k
    end

    if normalized
        for k in 0:order
            P[k+1] *= sqrt((2k + 1) / 2)
        end
    end

    return P
end

"""
    standardize_time(t::Vector{Float64}; min_t=nothing, max_t=nothing)

Standardize time to [-1, 1] interval for Legendre polynomials.
"""
function standardize_time(t::Vector{Float64}; min_t=nothing, max_t=nothing)
    t_min = isnothing(min_t) ? minimum(t) : min_t
    t_max = isnothing(max_t) ? maximum(t) : max_t

    return 2 .* (t .- t_min) ./ (t_max - t_min) .- 1
end

"""
    build_basis_matrix(t::Vector{Float64}, order::Int; basis::Symbol=:legendre)

Build basis function matrix for random regression.

# Arguments
- `t::Vector{Float64}`: Time points (standardized)
- `order::Int`: Maximum polynomial order
- `basis::Symbol`: Basis type (:legendre, :polynomial)

# Returns
- `Matrix{Float64}`: n × (order+1) basis matrix
"""
function build_basis_matrix(t::Vector{Float64}, order::Int; basis::Symbol=:legendre)
    n = length(t)
    Φ = zeros(n, order + 1)

    for i in 1:n
        if basis == :legendre
            Φ[i, :] = legendre_polynomials(t[i], order)
        elseif basis == :polynomial
            for k in 0:order
                Φ[i, k+1] = t[i]^k
            end
        else
            error("Unknown basis: $basis")
        end
    end

    return Φ
end

"""
    RandomRegressionModel(; y, t, animal_ids, fixed_effects, pedigree,
                          order_genetic, order_pe, K_a, K_pe, σ²_e,
                          basis=:legendre)

Construct a Random Regression Model.
"""
function RandomRegressionModel(; y::Vector, t::Vector, animal_ids::Vector{Int},
                               fixed_effects::Matrix,
                               pedigree::Pedigree,
                               order_genetic::Int, order_pe::Int,
                               K_a::Matrix, K_pe::Matrix,
                               σ²_e::Float64,
                               basis::Symbol=:legendre)
    n = length(y)

    @assert length(t) == n "Time vector must match observations"
    @assert length(animal_ids) == n "Animal IDs must match observations"
    @assert size(K_a, 1) == order_genetic + 1 "K_a size must match genetic order"
    @assert size(K_pe, 1) == order_pe + 1 "K_pe size must match PE order"

    # Standardize time
    t_std = standardize_time(t)

    # Build basis matrix for observations
    Φ = build_basis_matrix(t_std, max(order_genetic, order_pe), basis=basis)

    vc = VarianceComponents(σ²_a=K_a, σ²_e=σ²_e, σ²_pe=K_pe[1,1])

    return RandomRegressionModel(
        Float64.(y),
        Float64.(t_std),
        animal_ids,
        Float64.(fixed_effects),
        Φ,
        pedigree,
        order_genetic,
        order_pe,
        Float64.(K_a),
        Float64.(K_pe),
        σ²_e,
        basis,
        vc
    )
end

"""
    setup_mme(model::RandomRegressionModel)

Construct MME for Random Regression Model.
"""
function setup_mme(model::RandomRegressionModel)
    n = length(model.y)
    p = size(model.X, 2)
    n_animals = model.pedigree.n
    k_a = model.order_genetic + 1
    k_pe = model.order_pe + 1

    # Number of random regression coefficients
    q_a = n_animals * k_a
    q_pe = n_animals * k_pe

    # Build Z_a and Z_pe design matrices
    Z_a = zeros(n, q_a)
    Z_pe = zeros(n, q_pe)

    for (i, animal) in enumerate(model.animal_ids)
        a_idx = haskey(model.pedigree.id_map, animal) ? model.pedigree.id_map[animal] : animal

        # Genetic RR coefficients for this observation
        for k in 1:k_a
            col_idx = (a_idx - 1) * k_a + k
            Z_a[i, col_idx] = model.Φ[i, k]
        end

        # PE RR coefficients
        for k in 1:k_pe
            col_idx = (a_idx - 1) * k_pe + k
            Z_pe[i, col_idx] = model.Φ[i, k]
        end
    end

    # Build G inverse for genetic effects: G⁻¹ = K_a⁻¹ ⊗ A⁻¹
    K_a_inv = inv(model.K_a)
    A_inv = Matrix(inverse_relationship_matrix(model.pedigree))
    G_a_inv = kron(K_a_inv, A_inv)

    # Build G inverse for PE effects: G_pe⁻¹ = K_pe⁻¹ ⊗ I
    K_pe_inv = inv(model.K_pe)
    G_pe_inv = kron(K_pe_inv, I(n_animals))

    # Variance ratio scaling
    R_inv = (1/model.σ²_e) * I(n)

    # Build coefficient matrix
    total_size = p + q_a + q_pe
    C = zeros(total_size, total_size)

    # Fixed effects
    C[1:p, 1:p] = model.X' * R_inv * model.X
    C[1:p, (p+1):(p+q_a)] = model.X' * R_inv * Z_a
    C[1:p, (p+q_a+1):end] = model.X' * R_inv * Z_pe

    # Genetic RR
    C[(p+1):(p+q_a), 1:p] = Z_a' * R_inv * model.X
    C[(p+1):(p+q_a), (p+1):(p+q_a)] = Z_a' * R_inv * Z_a + G_a_inv
    C[(p+1):(p+q_a), (p+q_a+1):end] = Z_a' * R_inv * Z_pe

    # PE RR
    C[(p+q_a+1):end, 1:p] = Z_pe' * R_inv * model.X
    C[(p+q_a+1):end, (p+1):(p+q_a)] = Z_pe' * R_inv * Z_a
    C[(p+q_a+1):end, (p+q_a+1):end] = Z_pe' * R_inv * Z_pe + G_pe_inv

    # RHS
    r = zeros(total_size)
    r[1:p] = model.X' * R_inv * model.y
    r[(p+1):(p+q_a)] = Z_a' * R_inv * model.y
    r[(p+q_a+1):end] = Z_pe' * R_inv * model.y

    effect_ranges = Dict(
        :fixed => 1:p,
        :genetic_rr => (p+1):(p+q_a),
        :pe_rr => (p+q_a+1):(p+q_a+q_pe)
    )

    return MMESystem(
        sparse(C),
        r,
        p,
        Dict(:genetic_rr => q_a, :pe_rr => q_pe),
        [:fixed, :genetic_rr, :pe_rr],
        effect_ranges,
        R_inv,
        Dict(:genetic_rr => G_a_inv, :pe_rr => G_pe_inv)
    )
end

"""
    extract_breeding_values(model::RandomRegressionModel, solutions::Dict)

Extract genetic RR coefficients.
"""
function extract_breeding_values(model::RandomRegressionModel, solutions::Dict)
    return solutions[:genetic_rr]
end

"""
    compute_model_residuals(model::RandomRegressionModel, solutions::Dict)

Compute residuals.
"""
function compute_model_residuals(model::RandomRegressionModel, solutions::Dict)
    # Reconstruct predictions
    n_animals = model.pedigree.n
    k_a = model.order_genetic + 1
    k_pe = model.order_pe + 1

    β = solutions[:fixed]
    α = solutions[:genetic_rr]
    p = solutions[:pe_rr]

    y_pred = model.X * β

    for (i, animal) in enumerate(model.animal_ids)
        a_idx = haskey(model.pedigree.id_map, animal) ? model.pedigree.id_map[animal] : animal

        for k in 1:k_a
            col_idx = (a_idx - 1) * k_a + k
            y_pred[i] += model.Φ[i, k] * α[col_idx]
        end

        for k in 1:k_pe
            col_idx = (a_idx - 1) * k_pe + k
            y_pred[i] += model.Φ[i, k] * p[col_idx]
        end
    end

    return model.y - y_pred
end

"""
    get_genetic_variance(model::RandomRegressionModel)

Get genetic variance.
"""
function get_genetic_variance(model::RandomRegressionModel)
    return model.K_a[1, 1]
end

"""
    get_residual_variance(model::RandomRegressionModel)

Get residual variance.
"""
function get_residual_variance(model::RandomRegressionModel)
    return model.σ²_e
end

"""
    get_observations(model::RandomRegressionModel)

Get observations.
"""
function get_observations(model::RandomRegressionModel)
    return model.y
end

"""
    predict_trajectory(model::RandomRegressionModel, solution::ModelSolution,
                       animal, time_points::Vector{Float64})

Predict genetic trajectory for an animal at specified time points.
"""
function predict_trajectory(model::RandomRegressionModel, solution::ModelSolution,
                            animal, time_points::Vector{Float64})
    idx = haskey(model.pedigree.id_map, animal) ? model.pedigree.id_map[animal] : animal
    k_a = model.order_genetic + 1
    α = solution.random_effects[:genetic_rr]

    # Get RR coefficients for this animal
    start_idx = (idx - 1) * k_a + 1
    animal_coefs = α[start_idx:(start_idx + k_a - 1)]

    # Standardize time points
    t_std = standardize_time(time_points)

    # Compute trajectory
    trajectory = zeros(length(time_points))
    for (i, t) in enumerate(t_std)
        Φ_t = legendre_polynomials(t, model.order_genetic)
        trajectory[i] = dot(Φ_t, animal_coefs)
    end

    return trajectory
end
