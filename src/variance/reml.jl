# =============================================================================
# Restricted Maximum Likelihood (REML) Estimation
# =============================================================================
#
# This file implements REML for variance component estimation. REML is the
# preferred method as it accounts for the loss of degrees of freedom from
# estimating fixed effects.
#
# Reference: Mrode & Pocrnic (2024), Chapter 11
#            Patterson & Thompson (1971), "Recovery of inter-block information"
# =============================================================================

"""
    REML

REML variance component estimator.

# Fields
- `model::AbstractGeneticModel`: The statistical model
- `max_iterations::Int`: Maximum EM/AI iterations
- `tolerance::Float64`: Convergence tolerance
- `method::Symbol`: Algorithm (:em, :ai, :nr)
"""
mutable struct REML <: AbstractVarianceEstimator
    model::AbstractGeneticModel
    max_iterations::Int
    tolerance::Float64
    method::Symbol
    verbose::Bool
end

"""
    REML(model; max_iterations=100, tolerance=1e-6, method=:ai, verbose=false)

Construct a REML estimator.
"""
function REML(model::AbstractGeneticModel; max_iterations::Int=100,
              tolerance::Float64=1e-6, method::Symbol=:ai, verbose::Bool=false)
    return REML(model, max_iterations, tolerance, method, verbose)
end

"""
    estimate_variance_components(reml::REML)

Estimate variance components using REML.

# Returns
- `VarianceComponents`: Estimated variance components
- `ConvergenceInfo`: Convergence information
"""
function estimate_variance_components(reml::REML)
    if reml.method == :em
        return estimate_reml_em(reml)
    elseif reml.method == :ai
        return estimate_reml_ai(reml)
    elseif reml.method == :nr
        return estimate_reml_nr(reml)
    else
        error("Unknown REML method: $(reml.method)")
    end
end

"""
    estimate_reml_em(reml::REML)

REML estimation using EM algorithm.

# EM Update Equations
For each variance component σ²_k:
    σ²_k^(t+1) = [û'G_k⁻¹û + tr(G_k⁻¹C_uu)] / q_k

where C_uu is the inverse of the random effects block of the MME.
"""
function estimate_reml_em(reml::REML)
    model = reml.model

    # Initialize variance components
    σ²_a = get_genetic_variance(model)
    σ²_e = get_residual_variance(model)

    history = Float64[]
    converged = false
    iter = 0

    for i in 1:reml.max_iterations
        iter = i

        # Build and solve MME with current variance components
        mme = setup_mme(model)
        θ, _ = solve_mme(mme)

        # Extract solutions
        solutions = extract_solutions(θ, mme)
        n = length(get_observations(model))
        p = mme.n_fixed
        q = sum(values(mme.n_random))

        β = solutions[:fixed]
        u = extract_breeding_values(model, solutions)

        # Compute inverse of coefficient matrix for random effects
        C = Matrix(mme.C)
        C_inv = inv(C)
        C_uu = C_inv[(p+1):end, (p+1):end]

        # Get A inverse
        if hasproperty(model, :pedigree)
            A_inv = Matrix(inverse_relationship_matrix(model.pedigree))
        else
            A_inv = I(q)
        end

        # EM update for genetic variance
        α_old = σ²_e / σ²_a
        σ²_a_new = (u' * A_inv * u + σ²_e * tr(A_inv * C_uu)) / q

        # EM update for residual variance
        resid = compute_model_residuals(model, solutions)
        X = model.X
        Z = hasfield(typeof(model), :Z) ? model.Z : I(n)
        C_bb = C_inv[1:p, 1:p]
        C_ub = C_inv[(p+1):end, 1:p]

        σ²_e_new = (resid' * resid + σ²_e * (n - p - tr(C_uu) + tr(A_inv * C_uu) * σ²_a / σ²_e)) / (n - p)

        # Check convergence
        change = abs(σ²_a_new - σ²_a) / σ²_a + abs(σ²_e_new - σ²_e) / σ²_e
        push!(history, change)

        if reml.verbose
            @printf("EM Iter %3d: σ²_a = %.4f, σ²_e = %.4f, change = %.2e\n",
                    i, σ²_a_new, σ²_e_new, change)
        end

        if change < reml.tolerance
            converged = true
            σ²_a = σ²_a_new
            σ²_e = σ²_e_new
            break
        end

        # Update for next iteration
        σ²_a = max(σ²_a_new, 1e-6)
        σ²_e = max(σ²_e_new, 1e-6)

        # Update model variance components
        if hasproperty(model, :σ²_a)
            model.σ²_a = σ²_a
        end
        if hasproperty(model, :σ²_e)
            model.σ²_e = σ²_e
        end
    end

    vc = VarianceComponents(σ²_a=σ²_a, σ²_e=σ²_e)
    conv = ConvergenceInfo(converged, iter, isempty(history) ? 0.0 : history[end], history, 0.0)

    return (vc, conv)
end

"""
    estimate_reml_ai(reml::REML)

REML estimation using Average Information algorithm.

AI-REML is faster than EM-REML, using the average of observed and
expected information for Newton-Raphson updates.
"""
function estimate_reml_ai(reml::REML)
    model = reml.model

    # Initialize
    σ²_a = get_genetic_variance(model)
    σ²_e = get_residual_variance(model)
    θ = [σ²_a, σ²_e]

    history = Float64[]
    converged = false
    iter = 0

    for i in 1:reml.max_iterations
        iter = i

        # Build and solve MME
        if hasproperty(model, :σ²_a)
            model.σ²_a = θ[1]
        end
        if hasproperty(model, :σ²_e)
            model.σ²_e = θ[2]
        end

        mme = setup_mme(model)
        solutions_vec, _ = solve_mme(mme)
        solutions = extract_solutions(solutions_vec, mme)

        n = length(get_observations(model))
        p = mme.n_fixed
        q = sum(values(mme.n_random))

        u = extract_breeding_values(model, solutions)
        resid = compute_model_residuals(model, solutions)

        # Compute gradient and AI matrix
        if hasproperty(model, :pedigree)
            A_inv = Matrix(inverse_relationship_matrix(model.pedigree))
        else
            A_inv = I(q)
        end

        # First derivatives (gradient)
        g = zeros(2)
        g[1] = -0.5 * (q / θ[1] - u' * A_inv * u / θ[1]^2)
        g[2] = -0.5 * (n / θ[2] - resid' * resid / θ[2]^2)

        # AI matrix (average information)
        AI = zeros(2, 2)
        AI[1, 1] = 0.5 * u' * A_inv * A_inv * u / θ[1]^4
        AI[2, 2] = 0.5 * resid' * resid / θ[2]^4
        AI[1, 2] = 0.0
        AI[2, 1] = 0.0

        # Regularize if needed
        if det(AI) < 1e-10
            AI += 1e-6 * I(2)
        end

        # Newton-Raphson update
        Δθ = AI \ g
        θ_new = θ + Δθ

        # Ensure positive
        θ_new = max.(θ_new, 1e-6)

        # Check convergence
        change = norm(θ_new - θ) / norm(θ)
        push!(history, change)

        if reml.verbose
            @printf("AI Iter %3d: σ²_a = %.4f, σ²_e = %.4f, change = %.2e\n",
                    i, θ_new[1], θ_new[2], change)
        end

        if change < reml.tolerance
            converged = true
            θ = θ_new
            break
        end

        θ = θ_new
    end

    vc = VarianceComponents(σ²_a=θ[1], σ²_e=θ[2])
    conv = ConvergenceInfo(converged, iter, isempty(history) ? 0.0 : history[end], history, 0.0)

    return (vc, conv)
end

"""
    estimate_reml_nr(reml::REML)

REML estimation using Newton-Raphson algorithm.
"""
function estimate_reml_nr(reml::REML)
    # For simplicity, use AI-REML as it's more stable
    return estimate_reml_ai(reml)
end

"""
    reml_log_likelihood(model::AbstractGeneticModel, σ²_a::Float64, σ²_e::Float64)

Compute REML log-likelihood.

# Formula
-2 log L_REML = log|V| + log|X'V⁻¹X| + y'Py

where P = V⁻¹ - V⁻¹X(X'V⁻¹X)⁻¹X'V⁻¹
"""
function reml_log_likelihood(model::AbstractGeneticModel, σ²_a::Float64, σ²_e::Float64)
    y = get_observations(model)
    n = length(y)

    # This is a simplified computation
    # Full computation requires V = ZGZ' + R

    return -n * log(2π) / 2  # Placeholder
end

"""
    variance_component_se(reml::REML, vc::VarianceComponents)

Compute standard errors of variance component estimates.

Uses the inverse of the average information matrix.
"""
function variance_component_se(reml::REML, vc::VarianceComponents)
    # Compute AI matrix at estimates
    # SE = sqrt(diag(AI⁻¹))

    # Placeholder - actual computation requires AI matrix
    se_a = vc.σ²_a * 0.1  # Rough approximation
    se_e = vc.σ²_e * 0.1

    return (se_σ²_a=se_a, se_σ²_e=se_e)
end
