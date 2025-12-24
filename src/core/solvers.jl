# =============================================================================
# Solvers for Mixed Model Equations
# =============================================================================
#
# This file implements various solution methods for Henderson's Mixed Model
# Equations (MME), including:
# - Direct methods (Cholesky decomposition, LU factorization)
# - Iterative methods (Gauss-Seidel, SOR, Preconditioned Conjugate Gradient)
#
# For large-scale genetic evaluations, iterative methods are often necessary
# due to memory constraints with direct methods.
#
# Reference: Mrode & Pocrnic (2024), Chapter 3, Section 3.5
#            Misztal et al. (2014), "Methods for genomic evaluation"
# =============================================================================

"""
    solve_mme(mme::MMESystem; options::SolverOptions=SolverOptions())

Solve Mixed Model Equations and return solutions.

This is the main entry point for solving MME. The method automatically
selects an appropriate solver based on system size and user options.

# Arguments
- `mme::MMESystem`: The MME system to solve
- `options::SolverOptions`: Solver configuration

# Returns
- `(solutions, convergence_info)`: Solution vector and convergence diagnostics

# Methods
- `:direct`: Cholesky decomposition (recommended for small systems)
- `:pcg`: Preconditioned Conjugate Gradient (recommended for large sparse systems)
- `:gauss_seidel`: Gauss-Seidel iteration
- `:sor`: Successive Over-Relaxation

# Example
```julia
mme = setup_mme_animal_model(X, Z, y, A_inv, σ²_a, σ²_e)
solutions, conv = solve_mme(mme)

# Use PCG for large systems
solutions, conv = solve_mme(mme, options=SolverOptions(method=:pcg))
```

# Reference
Mrode & Pocrnic (2024), Chapter 3
"""
function solve_mme(mme::MMESystem; options::SolverOptions=SolverOptions())
    method = options.method

    if method == :direct
        return solve_direct(mme, options)
    elseif method == :pcg
        return solve_pcg(mme, options)
    elseif method == :gauss_seidel
        return solve_gauss_seidel(mme, options)
    elseif method == :sor
        return solve_sor(mme, options)
    elseif method == :jacobi
        return solve_jacobi(mme, options)
    else
        error("Unknown solver method: $method. Use :direct, :pcg, :gauss_seidel, :sor, or :jacobi")
    end
end

"""
    solve_direct(mme::MMESystem, options::SolverOptions)

Solve MME using direct Cholesky decomposition.

This method is exact (up to numerical precision) and recommended for
systems with fewer than ~10,000 equations.

# Mathematical Details

For positive definite coefficient matrix C:
1. Compute Cholesky factorization: C = LL'
2. Solve Lz = r (forward substitution)
3. Solve L'θ = z (backward substitution)

# Computational Complexity
- Time: O(n³) for dense, O(n * bandwidth²) for banded
- Memory: O(n²) for dense

# Reference
Mrode & Pocrnic (2024), Chapter 3, Section 3.5
"""
function solve_direct(mme::MMESystem, options::SolverOptions)
    start_time = time()
    C = mme.C
    r = mme.r
    n = size(C, 1)

    # Ensure symmetry
    C_sym = (C + C') / 2

    # Try Cholesky decomposition first
    try
        if issparse(C_sym)
            # Use sparse Cholesky
            F = cholesky(Symmetric(sparse(C_sym)))
            θ = F \ r
        else
            # Use dense Cholesky
            F = cholesky(Symmetric(Matrix(C_sym)))
            θ = F \ r
        end

        elapsed = time() - start_time
        convergence = ConvergenceInfo(
            true,
            1,
            0.0,
            [0.0],
            elapsed
        )

        return (θ, convergence)

    catch e
        if isa(e, PosDefException)
            # Fall back to LU decomposition for non-positive-definite systems
            @warn "Coefficient matrix not positive definite. Using LU decomposition."
            return solve_lu(mme, options)
        else
            rethrow(e)
        end
    end
end

"""
    solve_lu(mme::MMESystem, options::SolverOptions)

Solve MME using LU decomposition.

Fallback method when Cholesky fails (non-positive-definite matrix).

# Mathematical Details
1. Compute LU factorization: C = LU
2. Solve Lz = r
3. Solve Uθ = z

# Reference
Mrode & Pocrnic (2024), Appendix A
"""
function solve_lu(mme::MMESystem, options::SolverOptions)
    start_time = time()
    C = Matrix(mme.C)
    r = mme.r

    # LU decomposition
    F = lu(C)
    θ = F \ r

    elapsed = time() - start_time
    convergence = ConvergenceInfo(
        true,
        1,
        0.0,
        [0.0],
        elapsed
    )

    return (θ, convergence)
end

"""
    solve_pcg(mme::MMESystem, options::SolverOptions)

Solve MME using Preconditioned Conjugate Gradient method.

PCG is the method of choice for large-scale genetic evaluations with
millions of equations. It exploits sparsity and only requires matrix-vector
products.

# Algorithm
```
r₀ = b - Ax₀
z₀ = M⁻¹r₀
p₀ = z₀
for k = 0, 1, 2, ...
    αₖ = (rₖ'zₖ) / (pₖ'Apₖ)
    xₖ₊₁ = xₖ + αₖpₖ
    rₖ₊₁ = rₖ - αₖApₖ
    if ||rₖ₊₁|| < tol: break
    zₖ₊₁ = M⁻¹rₖ₊₁
    βₖ = (rₖ₊₁'zₖ₊₁) / (rₖ'zₖ)
    pₖ₊₁ = zₖ₊₁ + βₖpₖ
```

# Preconditioners
- `:diagonal`: Jacobi preconditioner (M = diag(C))
- `:block_diagonal`: Block diagonal preconditioner
- `:none`: No preconditioning

# Computational Complexity
- Time per iteration: O(nnz) where nnz is number of non-zeros
- Total time: O(nnz * √κ) where κ is condition number

# Reference
Mrode & Pocrnic (2024), Chapter 3, Section 3.5
Misztal & Gianola (1987), "Indirect solution of mixed model equations"
"""
function solve_pcg(mme::MMESystem, options::SolverOptions)
    start_time = time()
    C = mme.C
    r = mme.r
    n = size(C, 1)

    # Initialize solution
    θ = zeros(n)

    # Setup preconditioner
    M_inv = build_preconditioner(C, options.preconditioner)

    # Initial residual
    residual = r - C * θ
    z = M_inv * residual
    p = copy(z)

    rz_old = dot(residual, z)
    residual_norm = norm(residual)
    initial_residual = residual_norm
    residual_history = [residual_norm]

    converged = false
    iter = 0

    if options.verbose
        println("PCG Iteration Progress:")
        println("─" ^ 50)
        @printf("  Iter    Residual      Relative\n")
        @printf("  %4d    %.4e    %.4e\n", 0, residual_norm, 1.0)
    end

    for k in 1:options.max_iterations
        iter = k

        # Matrix-vector product
        Ap = C * p

        # Step size
        α = rz_old / dot(p, Ap)

        # Update solution
        θ .+= α .* p

        # Update residual
        residual .-= α .* Ap
        residual_norm = norm(residual)
        push!(residual_history, residual_norm)

        if options.verbose && (k % 100 == 0 || k <= 10)
            @printf("  %4d    %.4e    %.4e\n", k, residual_norm, residual_norm/initial_residual)
        end

        # Check convergence
        if residual_norm < options.tolerance * initial_residual || residual_norm < options.tolerance
            converged = true
            break
        end

        # Apply preconditioner
        z = M_inv * residual

        # Update direction
        rz_new = dot(residual, z)
        β = rz_new / rz_old
        p .= z .+ β .* p
        rz_old = rz_new
    end

    if options.verbose
        println("─" ^ 50)
        println(converged ? "Converged!" : "Did not converge!")
    end

    elapsed = time() - start_time
    convergence = ConvergenceInfo(
        converged,
        iter,
        residual_norm,
        residual_history,
        elapsed
    )

    return (θ, convergence)
end

"""
    build_preconditioner(C::AbstractMatrix, type::Symbol)

Build preconditioner for iterative solvers.

# Preconditioner Types
- `:diagonal`: M = diag(C), cheap but may have slow convergence
- `:block_diagonal`: Block diagonal based on effect structure
- `:none`: Identity (no preconditioning)

# Returns
Preconditioner as a function or matrix for solving M⁻¹v
"""
function build_preconditioner(C::AbstractMatrix, type::Symbol)
    n = size(C, 1)

    if type == :none
        return I(n)
    elseif type == :diagonal || type == :jacobi
        # Jacobi preconditioner: M = diag(C)
        d = diag(C)
        # Ensure positive diagonal
        d_safe = [abs(di) > 1e-15 ? di : 1.0 for di in d]
        return Diagonal(1.0 ./ d_safe)
    elseif type == :block_diagonal
        # Simple block diagonal - use diagonal for now
        d = diag(C)
        d_safe = [abs(di) > 1e-15 ? di : 1.0 for di in d]
        return Diagonal(1.0 ./ d_safe)
    else
        @warn "Unknown preconditioner type: $type. Using diagonal."
        d = diag(C)
        d_safe = [abs(di) > 1e-15 ? di : 1.0 for di in d]
        return Diagonal(1.0 ./ d_safe)
    end
end

"""
    solve_gauss_seidel(mme::MMESystem, options::SolverOptions)

Solve MME using Gauss-Seidel iteration.

Gauss-Seidel uses the most recent values of all unknowns as they become
available within each iteration.

# Algorithm
For each equation i:
    θᵢ = (rᵢ - Σⱼ<ᵢ Cᵢⱼθⱼ - Σⱼ>ᵢ Cᵢⱼθⱼ) / Cᵢᵢ

# Convergence
Guaranteed for positive definite matrices. Convergence rate depends on
the spectral radius of the iteration matrix.

# Reference
Mrode & Pocrnic (2024), Chapter 3, Section 3.5
"""
function solve_gauss_seidel(mme::MMESystem, options::SolverOptions)
    start_time = time()
    C = Matrix(mme.C)
    r = mme.r
    n = size(C, 1)

    # Initialize solution
    θ = zeros(n)

    # Extract diagonal
    D = diag(C)

    residual_norm = norm(r - C * θ)
    initial_residual = residual_norm
    residual_history = [residual_norm]

    converged = false
    iter = 0

    if options.verbose
        println("Gauss-Seidel Iteration Progress:")
        println("─" ^ 50)
    end

    for k in 1:options.max_iterations
        iter = k
        θ_old = copy(θ)

        # Gauss-Seidel iteration
        for i in 1:n
            σ = r[i]
            for j in 1:n
                if j != i
                    σ -= C[i, j] * θ[j]
                end
            end
            θ[i] = σ / D[i]
        end

        # Check convergence
        residual_norm = norm(r - C * θ)
        push!(residual_history, residual_norm)
        change = norm(θ - θ_old)

        if options.verbose && (k % 100 == 0 || k <= 10)
            @printf("  Iter %4d: residual = %.4e, change = %.4e\n", k, residual_norm, change)
        end

        if residual_norm < options.tolerance * initial_residual ||
           change < options.tolerance
            converged = true
            break
        end
    end

    elapsed = time() - start_time
    convergence = ConvergenceInfo(
        converged,
        iter,
        residual_norm,
        residual_history,
        elapsed
    )

    return (θ, convergence)
end

"""
    solve_sor(mme::MMESystem, options::SolverOptions)

Solve MME using Successive Over-Relaxation (SOR).

SOR is an acceleration of Gauss-Seidel using a relaxation parameter ω.

# Algorithm
For each equation i:
    θᵢ = (1-ω)θᵢ + ω * (rᵢ - Σⱼ<ᵢ Cᵢⱼθⱼ - Σⱼ>ᵢ Cᵢⱼθⱼ) / Cᵢᵢ

# Relaxation Parameter
- ω = 1.0: Equivalent to Gauss-Seidel
- ω ∈ (1, 2): Over-relaxation (can accelerate convergence)
- ω ∈ (0, 1): Under-relaxation (may help stability)

Optimal ω depends on the spectral radius of the Jacobi iteration matrix.

# Reference
Mrode & Pocrnic (2024), Chapter 3, Section 3.5
"""
function solve_sor(mme::MMESystem, options::SolverOptions)
    start_time = time()
    C = Matrix(mme.C)
    r = mme.r
    n = size(C, 1)
    ω = options.relaxation

    # Validate relaxation parameter
    if ω <= 0 || ω >= 2
        @warn "Relaxation parameter ω = $ω outside (0, 2). Setting to 1.5"
        ω = 1.5
    end

    # Initialize solution
    θ = zeros(n)

    # Extract diagonal
    D = diag(C)

    residual_norm = norm(r - C * θ)
    initial_residual = residual_norm
    residual_history = [residual_norm]

    converged = false
    iter = 0

    if options.verbose
        println("SOR Iteration Progress (ω = $ω):")
        println("─" ^ 50)
    end

    for k in 1:options.max_iterations
        iter = k
        θ_old = copy(θ)

        # SOR iteration
        for i in 1:n
            σ = r[i]
            for j in 1:n
                if j != i
                    σ -= C[i, j] * θ[j]
                end
            end
            θ[i] = (1 - ω) * θ_old[i] + ω * σ / D[i]
        end

        # Check convergence
        residual_norm = norm(r - C * θ)
        push!(residual_history, residual_norm)
        change = norm(θ - θ_old)

        if options.verbose && (k % 100 == 0 || k <= 10)
            @printf("  Iter %4d: residual = %.4e, change = %.4e\n", k, residual_norm, change)
        end

        if residual_norm < options.tolerance * initial_residual ||
           change < options.tolerance
            converged = true
            break
        end
    end

    elapsed = time() - start_time
    convergence = ConvergenceInfo(
        converged,
        iter,
        residual_norm,
        residual_history,
        elapsed
    )

    return (θ, convergence)
end

"""
    solve_jacobi(mme::MMESystem, options::SolverOptions)

Solve MME using Jacobi iteration.

Jacobi iteration updates all unknowns simultaneously using values from
the previous iteration.

# Algorithm
θ^(k+1) = D⁻¹(r - (L + U)θ^(k))

where D is the diagonal, L is the strictly lower triangular, and U is
the strictly upper triangular part of C.

# Reference
Mrode & Pocrnic (2024), Chapter 3
"""
function solve_jacobi(mme::MMESystem, options::SolverOptions)
    start_time = time()
    C = Matrix(mme.C)
    r = mme.r
    n = size(C, 1)

    # Initialize solution
    θ = zeros(n)

    # Extract components
    D_inv = Diagonal(1.0 ./ diag(C))
    R = C - Diagonal(diag(C))  # Off-diagonal part

    residual_norm = norm(r - C * θ)
    initial_residual = residual_norm
    residual_history = [residual_norm]

    converged = false
    iter = 0

    if options.verbose
        println("Jacobi Iteration Progress:")
        println("─" ^ 50)
    end

    for k in 1:options.max_iterations
        iter = k
        θ_old = copy(θ)

        # Jacobi iteration
        θ = D_inv * (r - R * θ_old)

        # Check convergence
        residual_norm = norm(r - C * θ)
        push!(residual_history, residual_norm)
        change = norm(θ - θ_old)

        if options.verbose && (k % 100 == 0 || k <= 10)
            @printf("  Iter %4d: residual = %.4e, change = %.4e\n", k, residual_norm, change)
        end

        if residual_norm < options.tolerance * initial_residual ||
           change < options.tolerance
            converged = true
            break
        end
    end

    elapsed = time() - start_time
    convergence = ConvergenceInfo(
        converged,
        iter,
        residual_norm,
        residual_history,
        elapsed
    )

    return (θ, convergence)
end

"""
    compute_pev(mme::MMESystem, θ::AbstractVector; invert_full::Bool=false)

Compute Prediction Error Variance (PEV) for random effects.

PEV = Var(û - u) = C²² where C⁻¹ is the coefficient matrix inverse
and C²² is the block corresponding to random effects.

# Arguments
- `mme::MMESystem`: The MME system
- `θ::AbstractVector`: Solution vector
- `invert_full::Bool`: Compute full inverse (expensive) or diagonal approximation

# Returns
- `Vector{Float64}`: PEV for each random effect level

# Mathematical Details

For the MME system:
    C⁻¹ = | C¹¹  C¹² |
          | C²¹  C²² |

The PEV for random effect i is PEV_i = σ²_e * C²²_ii

# Reference
Mrode & Pocrnic (2024), Chapter 3, Section 3.6
Henderson (1975), "Best Linear Unbiased Estimation and Prediction"
"""
function compute_pev(mme::MMESystem, θ::AbstractVector; invert_full::Bool=false)
    n = size(mme.C, 1)
    p = mme.n_fixed

    if invert_full && n < 5000
        # Full matrix inversion (exact but expensive)
        C_inv = inv(Matrix(mme.C))
        # Extract diagonal of C²² block
        pev = diag(C_inv)[(p+1):end]
    else
        # Diagonal approximation using iterative method
        pev = zeros(n - p)
        for i in 1:length(pev)
            idx = p + i
            pev[i] = compute_pev_element(mme, idx)
        end
    end

    return pev
end

"""
    compute_pev_element(mme::MMESystem, idx::Int)

Compute single PEV element using iterative approximation.

Uses the relation: C⁻¹_ii = (e_i' C⁻¹ e_i)

where e_i is the i-th unit vector.
"""
function compute_pev_element(mme::MMESystem, idx::Int)
    n = size(mme.C, 1)
    e_i = zeros(n)
    e_i[idx] = 1.0

    # Solve C x = e_i to get i-th column of C⁻¹
    # Use simplified direct solve for single vector
    try
        x = Matrix(mme.C) \ e_i
        return x[idx]
    catch
        # Fall back to diagonal approximation
        return 1.0 / mme.C[idx, idx]
    end
end

"""
    compute_reliability(mme::MMESystem, θ::AbstractVector, σ²_a::Float64;
                       invert_full::Bool=false)

Compute reliability (r²) of estimated breeding values.

r² = 1 - PEV/σ²_a

# Arguments
- `mme::MMESystem`: The MME system
- `θ::AbstractVector`: Solution vector
- `σ²_a::Float64`: Additive genetic variance
- `invert_full::Bool`: Use full matrix inversion

# Returns
- `Vector{Float64}`: Reliability for each animal

# Reference
Mrode & Pocrnic (2024), Chapter 3, Section 3.6
"""
function compute_reliability(mme::MMESystem, θ::AbstractVector, σ²_a::Float64;
                            invert_full::Bool=false)
    pev = compute_pev(mme, θ, invert_full=invert_full)
    reliability = 1.0 .- pev ./ σ²_a
    # Ensure reliability is in [0, 1]
    return clamp.(reliability, 0.0, 1.0)
end

"""
    compute_accuracy(reliability::Vector{Float64})

Compute selection accuracy from reliability.

Accuracy = √(reliability) = correlation between true and estimated BV

# Reference
Mrode & Pocrnic (2024), Chapter 3
"""
function compute_accuracy(reliability::Vector{Float64})
    return sqrt.(max.(reliability, 0.0))
end
