# =============================================================================
# Matrix Operations for Mixed Model Equations
# =============================================================================
#
# This file implements essential matrix operations used throughout genetic
# evaluation, including efficient sparse matrix handling, Kronecker products,
# and specialized operations for relationship matrices.
#
# Reference: Mrode & Pocrnic (2024), Chapter 3 and Appendix A
# Henderson (1984), "Applications of Linear Models in Animal Breeding"
# =============================================================================

"""
    make_sparse(M::AbstractMatrix; threshold::Float64=1e-15)

Convert a matrix to sparse format, dropping near-zero elements.

# Arguments
- `M::AbstractMatrix`: Input matrix
- `threshold::Float64`: Values below this magnitude are treated as zero

# Returns
- `SparseMatrixCSC{Float64, Int}`: Sparse representation

# Example
```julia
A = [1.0 0.0 0.5; 0.0 1.0 0.0; 0.5 0.0 1.0]
A_sparse = make_sparse(A)
```
"""
function make_sparse(M::AbstractMatrix; threshold::Float64=1e-15)
    rows = Int[]
    cols = Int[]
    vals = Float64[]

    for j in 1:size(M, 2)
        for i in 1:size(M, 1)
            if abs(M[i,j]) > threshold
                push!(rows, i)
                push!(cols, j)
                push!(vals, M[i,j])
            end
        end
    end

    return sparse(rows, cols, vals, size(M, 1), size(M, 2))
end

"""
    make_dense(M::SparseMatrixCSC)

Convert sparse matrix to dense format.

# Arguments
- `M::SparseMatrixCSC`: Sparse input matrix

# Returns
- `Matrix{Float64}`: Dense representation
"""
function make_dense(M::SparseMatrixCSC)
    return Matrix(M)
end

"""
    safe_inverse(M::AbstractMatrix; regularization::Float64=0.0)

Compute matrix inverse with optional regularization for numerical stability.

For ill-conditioned matrices, adds a small diagonal regularization term:
    M_reg = M + λI

# Arguments
- `M::AbstractMatrix`: Square matrix to invert
- `regularization::Float64`: Regularization parameter λ (default 0.0)

# Returns
- `Matrix{Float64}`: Inverse of (possibly regularized) matrix

# Throws
- `SingularException`: If matrix is singular even after regularization

# Reference
Mrode & Pocrnic (2024), Chapter 3, Section 3.5 (Numerical considerations)
"""
function safe_inverse(M::AbstractMatrix; regularization::Float64=0.0)
    n = size(M, 1)
    @assert size(M, 1) == size(M, 2) "Matrix must be square"

    # Apply regularization if needed
    M_reg = regularization > 0 ? M + regularization * I : M

    # Check condition number
    cond_num = cond(Matrix(M_reg))
    if cond_num > 1e12
        @warn "Matrix is ill-conditioned (κ = $cond_num). Results may be numerically unstable."
    end

    return inv(Matrix(M_reg))
end

"""
    sparse_inverse(M::SparseMatrixCSC)

Compute inverse of sparse matrix, returning sparse result if appropriate.

Uses Cholesky decomposition for positive definite matrices when possible.

# Arguments
- `M::SparseMatrixCSC`: Sparse square matrix

# Returns
- `AbstractMatrix{Float64}`: Inverse (sparse if sufficiently sparse)
"""
function sparse_inverse(M::SparseMatrixCSC)
    n = size(M, 1)

    # Try Cholesky decomposition first (for positive definite matrices)
    try
        F = cholesky(Symmetric(M))
        # Compute inverse via Cholesky factor
        M_inv = F \ Matrix(I, n, n)
        # Return sparse if result is sparse enough
        if count(!iszero, M_inv) / (n * n) < 0.3
            return make_sparse(M_inv)
        else
            return M_inv
        end
    catch e
        # Fall back to general inverse
        return inv(Matrix(M))
    end
end

"""
    generalized_inverse(M::AbstractMatrix; method::Symbol=:moore_penrose)

Compute generalized inverse (Moore-Penrose pseudoinverse) of a matrix.

The generalized inverse G satisfies:
    MGM = M
    GMG = G
    (MG)' = MG
    (GM)' = GM

# Arguments
- `M::AbstractMatrix`: Input matrix (may be singular)
- `method::Symbol`: Method to use (:moore_penrose, :reflexive)

# Returns
- `Matrix{Float64}`: Generalized inverse

# Reference
Mrode & Pocrnic (2024), Chapter 3, Appendix A.2
Searle (1982), "Matrix Algebra Useful for Statistics"
"""
function generalized_inverse(M::AbstractMatrix; method::Symbol=:moore_penrose)
    # Use SVD for Moore-Penrose pseudoinverse
    F = svd(Matrix(M))
    tol = max(size(M)...) * eps(maximum(F.S))

    # Compute reciprocal of singular values (with tolerance for near-zero values)
    S_inv = [s > tol ? 1/s : 0.0 for s in F.S]

    return F.V * Diagonal(S_inv) * F.U'
end

"""
    kronecker_product(A::AbstractMatrix, B::AbstractMatrix)

Compute Kronecker product A ⊗ B efficiently.

For matrices A (m×n) and B (p×q), returns matrix of size (mp × nq) where
    (A ⊗ B)[i,j] = A[ceil(i/p), ceil(j/q)] * B[mod1(i,p), mod1(j,q)]

# Arguments
- `A::AbstractMatrix`: First matrix
- `B::AbstractMatrix`: Second matrix

# Returns
- `Matrix{Float64}`: Kronecker product

# Reference
Mrode & Pocrnic (2024), Chapter 5 (Multivariate models)
"""
function kronecker_product(A::AbstractMatrix, B::AbstractMatrix)
    return kron(A, B)
end

"""
    direct_sum(matrices::Vector{<:AbstractMatrix})

Compute direct sum (block diagonal) of matrices.

For matrices A₁, A₂, ..., Aₖ, returns:
    | A₁  0   0  ... |
    | 0   A₂  0  ... |
    | 0   0   A₃ ... |
    | ... ... ... ...|

# Arguments
- `matrices::Vector{<:AbstractMatrix}`: Vector of matrices

# Returns
- `AbstractMatrix{Float64}`: Block diagonal matrix

# Example
```julia
A1 = [1.0 0.5; 0.5 1.0]
A2 = [1.0 0.25; 0.25 1.0]
D = direct_sum([A1, A2])  # 4×4 block diagonal
```
"""
function direct_sum(matrices::Vector{<:AbstractMatrix})
    # Calculate total dimensions
    total_rows = sum(size(m, 1) for m in matrices)
    total_cols = sum(size(m, 2) for m in matrices)

    # Determine if sparse representation is appropriate
    use_sparse = all(m -> isa(m, SparseMatrixCSC), matrices) ||
                 total_rows * total_cols > 10000

    if use_sparse
        result = spzeros(total_rows, total_cols)
    else
        result = zeros(total_rows, total_cols)
    end

    row_offset = 0
    col_offset = 0

    for M in matrices
        r, c = size(M)
        result[(row_offset+1):(row_offset+r), (col_offset+1):(col_offset+c)] .= M
        row_offset += r
        col_offset += c
    end

    return result
end

"""
    block_diagonal(blocks::AbstractMatrix...)

Variadic version of direct_sum for convenience.

# Example
```julia
D = block_diagonal(A1, A2, A3)
```
"""
function block_diagonal(blocks::AbstractMatrix...)
    return direct_sum(collect(blocks))
end

"""
    symmetric_matrix(lower::AbstractMatrix)

Create symmetric matrix from lower triangular elements.

Given a lower triangular matrix L, returns L + L' - diag(L).

# Arguments
- `lower::AbstractMatrix`: Lower triangular matrix

# Returns
- `Matrix{Float64}`: Symmetric matrix
"""
function symmetric_matrix(lower::AbstractMatrix)
    return Symmetric(lower + lower' - Diagonal(diag(lower)))
end

"""
    extract_submatrix(M::AbstractMatrix, rows::AbstractVector{Int}, cols::AbstractVector{Int})

Extract submatrix efficiently, handling both sparse and dense matrices.

# Arguments
- `M::AbstractMatrix`: Source matrix
- `rows::AbstractVector{Int}`: Row indices
- `cols::AbstractVector{Int}`: Column indices

# Returns
- `AbstractMatrix{Float64}`: Extracted submatrix
"""
function extract_submatrix(M::AbstractMatrix, rows::AbstractVector{Int}, cols::AbstractVector{Int})
    return M[rows, cols]
end

"""
    insert_submatrix!(M::AbstractMatrix, sub::AbstractMatrix,
                      row_start::Int, col_start::Int)

Insert submatrix into larger matrix at specified position.

# Arguments
- `M::AbstractMatrix`: Target matrix (modified in place)
- `sub::AbstractMatrix`: Submatrix to insert
- `row_start::Int`: Starting row index
- `col_start::Int`: Starting column index

# Reference
Used extensively in building MME coefficient matrices.
"""
function insert_submatrix!(M::AbstractMatrix, sub::AbstractMatrix,
                           row_start::Int, col_start::Int)
    r, c = size(sub)
    M[row_start:(row_start+r-1), col_start:(col_start+c-1)] .= sub
    return M
end

"""
    add_to_submatrix!(M::AbstractMatrix, sub::AbstractMatrix,
                      row_start::Int, col_start::Int)

Add submatrix to existing values at specified position.

Used for accumulating contributions to MME coefficient matrix.

# Arguments
- `M::AbstractMatrix`: Target matrix (modified in place)
- `sub::AbstractMatrix`: Submatrix to add
- `row_start::Int`: Starting row index
- `col_start::Int`: Starting column index
"""
function add_to_submatrix!(M::AbstractMatrix, sub::AbstractMatrix,
                           row_start::Int, col_start::Int)
    r, c = size(sub)
    M[row_start:(row_start+r-1), col_start:(col_start+c-1)] .+= sub
    return M
end

"""
    trace(M::AbstractMatrix)

Compute trace of a matrix (sum of diagonal elements).

# Arguments
- `M::AbstractMatrix`: Square matrix

# Returns
- `Float64`: Trace value
"""
function trace(M::AbstractMatrix)
    return tr(M)
end

"""
    quadratic_form(x::AbstractVector, M::AbstractMatrix, y::AbstractVector)

Compute quadratic form x'My efficiently.

# Arguments
- `x::AbstractVector`: Left vector
- `M::AbstractMatrix`: Middle matrix
- `y::AbstractVector`: Right vector

# Returns
- `Float64`: Quadratic form value
"""
function quadratic_form(x::AbstractVector, M::AbstractMatrix, y::AbstractVector)
    return dot(x, M * y)
end

"""
    quadratic_form(x::AbstractVector, M::AbstractMatrix)

Compute symmetric quadratic form x'Mx.

# Arguments
- `x::AbstractVector`: Vector
- `M::AbstractMatrix`: Symmetric matrix

# Returns
- `Float64`: Quadratic form value
"""
function quadratic_form(x::AbstractVector, M::AbstractMatrix)
    return dot(x, M * x)
end

"""
    cholesky_factor(M::AbstractMatrix)

Compute Cholesky factor L such that M = LL'.

# Arguments
- `M::AbstractMatrix`: Symmetric positive definite matrix

# Returns
- `LowerTriangular{Float64}`: Lower Cholesky factor

# Throws
- `PosDefException`: If matrix is not positive definite

# Reference
Mrode & Pocrnic (2024), Chapter 3, Section 3.5
"""
function cholesky_factor(M::AbstractMatrix)
    return cholesky(Symmetric(Matrix(M))).L
end

"""
    is_positive_definite(M::AbstractMatrix; tol::Float64=1e-10)

Check if matrix is positive definite.

Uses eigenvalue decomposition to verify all eigenvalues are positive.

# Arguments
- `M::AbstractMatrix`: Symmetric matrix to check
- `tol::Float64`: Tolerance for minimum eigenvalue

# Returns
- `Bool`: True if positive definite
"""
function is_positive_definite(M::AbstractMatrix; tol::Float64=1e-10)
    try
        eigenvalues = eigvals(Symmetric(Matrix(M)))
        return minimum(eigenvalues) > tol
    catch
        return false
    end
end

"""
    make_positive_definite(M::AbstractMatrix; method::Symbol=:nearest_pd)

Ensure matrix is positive definite by appropriate modification.

# Methods
- `:add_diagonal`: Add small value to diagonal
- `:nearest_pd`: Find nearest positive definite matrix (Higham algorithm)
- `:eigenvalue_clip`: Clip negative eigenvalues to small positive value

# Arguments
- `M::AbstractMatrix`: Input matrix
- `method::Symbol`: Method to use

# Returns
- `Matrix{Float64}`: Positive definite matrix

# Reference
Higham (1988), "Computing a Nearest Symmetric Positive Semidefinite Matrix"
"""
function make_positive_definite(M::AbstractMatrix; method::Symbol=:add_diagonal)
    M = Matrix(M)

    if is_positive_definite(M)
        return M
    end

    if method == :add_diagonal
        min_eig = minimum(eigvals(Symmetric(M)))
        if min_eig < 0
            M = M + (-min_eig + 1e-6) * I
        end
        return M

    elseif method == :eigenvalue_clip
        F = eigen(Symmetric(M))
        min_eig = 1e-6
        clipped_vals = max.(F.values, min_eig)
        return F.vectors * Diagonal(clipped_vals) * F.vectors'

    elseif method == :nearest_pd
        # Higham's alternating projections algorithm
        return nearest_positive_definite(M)
    else
        error("Unknown method: $method")
    end
end

"""
    nearest_positive_definite(M::AbstractMatrix; max_iter::Int=100, tol::Float64=1e-10)

Find nearest positive definite matrix using Higham's alternating projections.

# Arguments
- `M::AbstractMatrix`: Input symmetric matrix
- `max_iter::Int`: Maximum iterations
- `tol::Float64`: Convergence tolerance

# Returns
- `Matrix{Float64}`: Nearest positive definite matrix

# Reference
Higham, N.J. (1988). "Computing a Nearest Symmetric Positive Semidefinite Matrix"
"""
function nearest_positive_definite(M::AbstractMatrix; max_iter::Int=100, tol::Float64=1e-10)
    M = Matrix(M)
    Y = (M + M') / 2  # Ensure symmetric

    for _ in 1:max_iter
        # Project onto positive semidefinite cone
        F = eigen(Symmetric(Y))
        X = F.vectors * Diagonal(max.(F.values, 0)) * F.vectors'

        # Project onto symmetric matrices with same diagonal
        Y_new = (X + X') / 2

        # Check convergence
        if norm(Y_new - Y) < tol
            break
        end
        Y = Y_new
    end

    # Add small diagonal for strict positive definiteness
    min_eig = minimum(eigvals(Symmetric(Y)))
    if min_eig < 1e-10
        Y = Y + (1e-10 - min_eig) * I
    end

    return Y
end

"""
    matrix_sqrt(M::AbstractMatrix)

Compute matrix square root M^(1/2) such that M = M^(1/2) * M^(1/2).

Uses eigendecomposition: M^(1/2) = V * D^(1/2) * V'

# Arguments
- `M::AbstractMatrix`: Symmetric positive semidefinite matrix

# Returns
- `Matrix{Float64}`: Matrix square root
"""
function matrix_sqrt(M::AbstractMatrix)
    F = eigen(Symmetric(Matrix(M)))
    return F.vectors * Diagonal(sqrt.(max.(F.values, 0))) * F.vectors'
end

"""
    matrix_sqrt_inverse(M::AbstractMatrix)

Compute inverse square root M^(-1/2).

# Arguments
- `M::AbstractMatrix`: Symmetric positive definite matrix

# Returns
- `Matrix{Float64}`: Inverse matrix square root
"""
function matrix_sqrt_inverse(M::AbstractMatrix; tol::Float64=1e-10)
    F = eigen(Symmetric(Matrix(M)))
    inv_sqrt_vals = [v > tol ? 1/sqrt(v) : 0.0 for v in F.values]
    return F.vectors * Diagonal(inv_sqrt_vals) * F.vectors'
end

"""
    weighted_least_squares(X::AbstractMatrix, y::AbstractVector, W::AbstractMatrix)

Solve weighted least squares problem: minimize (y - Xβ)'W(y - Xβ).

Solution: β̂ = (X'WX)⁻¹X'Wy

# Arguments
- `X::AbstractMatrix`: Design matrix
- `y::AbstractVector`: Observations
- `W::AbstractMatrix`: Weight matrix (typically diagonal)

# Returns
- `Vector{Float64}`: Parameter estimates

# Reference
Mrode & Pocrnic (2024), Chapter 3, Section 3.2
"""
function weighted_least_squares(X::AbstractMatrix, y::AbstractVector, W::AbstractMatrix)
    XtW = X' * W
    return (XtW * X) \ (XtW * y)
end

"""
    ordinary_least_squares(X::AbstractMatrix, y::AbstractVector)

Solve ordinary least squares problem: minimize (y - Xβ)'(y - Xβ).

Solution: β̂ = (X'X)⁻¹X'y

# Arguments
- `X::AbstractMatrix`: Design matrix
- `y::AbstractVector`: Observations

# Returns
- `Vector{Float64}`: Parameter estimates
"""
function ordinary_least_squares(X::AbstractMatrix, y::AbstractVector)
    return X \ y
end

"""
    design_matrix_check(X::AbstractMatrix)

Check design matrix for common issues and return diagnostics.

# Checks
- Rank deficiency
- Collinearity
- Condition number
- Zero columns

# Arguments
- `X::AbstractMatrix`: Design matrix

# Returns
- `NamedTuple`: Diagnostics including rank, condition number, and warnings
"""
function design_matrix_check(X::AbstractMatrix)
    X = Matrix(X)
    n, p = size(X)

    # Compute rank
    r = rank(X)
    rank_deficient = r < min(n, p)

    # Compute condition number
    κ = cond(X)
    ill_conditioned = κ > 1e10

    # Check for zero columns
    zero_cols = findall(j -> all(iszero, X[:, j]), 1:p)

    # Check for highly correlated columns
    if p > 1
        correlations = cor(X)
        correlations[diagind(correlations)] .= 0
        max_cor = maximum(abs.(correlations))
        high_collinearity = max_cor > 0.999
    else
        max_cor = 0.0
        high_collinearity = false
    end

    warnings = String[]
    rank_deficient && push!(warnings, "Matrix is rank deficient (rank = $r, expected = $(min(n,p)))")
    ill_conditioned && push!(warnings, "Matrix is ill-conditioned (κ = $κ)")
    !isempty(zero_cols) && push!(warnings, "Zero columns detected: $zero_cols")
    high_collinearity && push!(warnings, "High collinearity detected (max |r| = $max_cor)")

    return (
        rank = r,
        condition_number = κ,
        zero_columns = zero_cols,
        max_correlation = max_cor,
        rank_deficient = rank_deficient,
        ill_conditioned = ill_conditioned,
        high_collinearity = high_collinearity,
        warnings = warnings
    )
end

"""
    absorption(C::AbstractMatrix, r::AbstractVector, absorb_indices::AbstractVector{Int})

Absorb equations from coefficient matrix.

Used for absorption of fixed effects when they are not of primary interest.

Given partitioned system:
    | C₁₁  C₁₂ | | θ₁ |   | r₁ |
    | C₂₁  C₂₂ | | θ₂ | = | r₂ |

Absorbing θ₁ gives:
    (C₂₂ - C₂₁C₁₁⁻¹C₁₂)θ₂ = r₂ - C₂₁C₁₁⁻¹r₁

# Arguments
- `C::AbstractMatrix`: Full coefficient matrix
- `r::AbstractVector`: Full RHS vector
- `absorb_indices::AbstractVector{Int}`: Indices of equations to absorb

# Returns
- `(C_absorbed, r_absorbed)`: Reduced system

# Reference
Mrode & Pocrnic (2024), Chapter 3, Section 3.4
Henderson (1973), "Sire evaluation and genetic trends"
"""
function absorption(C::AbstractMatrix, r::AbstractVector, absorb_indices::AbstractVector{Int})
    all_indices = 1:size(C, 1)
    keep_indices = setdiff(all_indices, absorb_indices)

    C11 = C[absorb_indices, absorb_indices]
    C12 = C[absorb_indices, keep_indices]
    C21 = C[keep_indices, absorb_indices]
    C22 = C[keep_indices, keep_indices]

    r1 = r[absorb_indices]
    r2 = r[keep_indices]

    # Compute inverse of C11 (use generalized inverse if singular)
    C11_inv = try
        inv(Matrix(C11))
    catch
        generalized_inverse(C11)
    end

    # Absorbed system
    C_absorbed = C22 - C21 * C11_inv * C12
    r_absorbed = r2 - C21 * C11_inv * r1

    return (C_absorbed, r_absorbed)
end
