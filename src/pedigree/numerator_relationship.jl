# =============================================================================
# Numerator Relationship Matrix (A) and Its Inverse
# =============================================================================
#
# This file implements the computation of the Numerator Relationship Matrix
# (A matrix) and its inverse (A⁻¹) using efficient algorithms.
#
# The A matrix contains additive genetic relationships between all pairs
# of individuals. Element a_ij represents twice the probability that alleles
# drawn randomly from individuals i and j are identical by descent (IBD).
#
# Key algorithms implemented:
# 1. Tabular method for A (Henderson, 1976)
# 2. Henderson's rules for A⁻¹ (Henderson, 1976)
# 3. Meuwissen & Luo (1992) for inbreeding calculation
#
# Reference: Mrode & Pocrnic (2024), Chapter 2
#            Henderson (1976), "A simple method for computing the inverse
#            of a numerator relationship matrix"
# =============================================================================

"""
    relationship_matrix(ped::Pedigree; method::Symbol=:tabular)

Compute the Numerator Relationship Matrix (A matrix).

The A matrix contains additive genetic relationships:
- Diagonal: a_ii = 1 + F_i (1 + inbreeding coefficient)
- Off-diagonal: a_ij = 2 * Prob(IBD alleles)

# Methods
- `:tabular`: Standard tabular method (Henderson, 1976)
- `:recursive`: Recursive computation (slower but educational)

# Arguments
- `ped::Pedigree`: Pedigree structure
- `method::Symbol`: Computation method

# Returns
- `Matrix{Float64}`: n × n relationship matrix

# Mathematical Details

For individual i with sire s and dam d:
    a_is = 0.5 * (a_ss + a_ds)  (relationship with sire)
    a_id = 0.5 * (a_sd + a_dd)  (relationship with dam)
    a_ii = 1 + 0.5 * a_sd       (self-relationship = 1 + F)

For two individuals i and j (where j is older):
    a_ij = 0.5 * (a_s_j + a_d_j)

# Example
```julia
ped = Pedigree([
    (1, 0, 0),
    (2, 0, 0),
    (3, 1, 2),
    (4, 1, 2),
    (5, 3, 4),
])

A = relationship_matrix(ped)
# 5×5 matrix with:
# - Founders (1,2): diag = 1.0, off-diag = 0.0
# - Full sibs (3,4): diag = 1.0, a_34 = 0.5
# - Animal 5: inbred, a_55 = 1.25
```

# Reference
Mrode & Pocrnic (2024), Chapter 2, Example 2.1
Henderson (1976)
"""
function relationship_matrix(ped::Pedigree; method::Symbol=:tabular)
    if !ped.sorted
        sort_pedigree!(ped)
    end

    if method == :tabular
        return relationship_matrix_tabular(ped)
    elseif method == :recursive
        return relationship_matrix_recursive(ped)
    else
        error("Unknown method: $method. Use :tabular or :recursive")
    end
end

"""
    relationship_matrix_tabular(ped::Pedigree)

Compute A matrix using Henderson's tabular method.

# Algorithm
For each animal i (in sorted order):
1. If both parents unknown: a_ii = 1
2. If one parent known: a_ii = 1, a_ij = 0.5 * a_parent_j
3. If both parents known:
   - a_ii = 1 + 0.5 * a_sd (includes inbreeding)
   - a_ij = 0.5 * (a_sj + a_dj) for j < i

# Computational Complexity
- Time: O(n²) for n animals
- Memory: O(n²)

# Reference
Henderson (1976), Section 3
Mrode & Pocrnic (2024), Chapter 2, Section 2.2
"""
function relationship_matrix_tabular(ped::Pedigree)
    n = ped.n
    A = zeros(n, n)

    for i in 1:n
        s = ped.sires[i]
        d = ped.dams[i]

        # Compute relationships with earlier animals
        for j in 1:(i-1)
            if s == 0 && d == 0
                A[i, j] = 0.0
            elseif s == 0
                A[i, j] = 0.5 * A[d, j]
            elseif d == 0
                A[i, j] = 0.5 * A[s, j]
            else
                A[i, j] = 0.5 * (A[s, j] + A[d, j])
            end
            A[j, i] = A[i, j]  # Symmetric
        end

        # Compute diagonal (self-relationship)
        if s == 0 && d == 0
            A[i, i] = 1.0
        elseif s == 0 || d == 0
            A[i, i] = 1.0
        else
            A[i, i] = 1.0 + 0.5 * A[s, d]  # 1 + F_i
        end
    end

    # Store inbreeding coefficients
    for i in 1:n
        ped.inbreeding[i] = A[i, i] - 1.0
    end

    return A
end

"""
    relationship_matrix_recursive(ped::Pedigree)

Compute A matrix using recursive definition.

This method is slower but more intuitive. Useful for verification.

# Algorithm
a_ij = 0.5 * (a_i,sj + a_i,dj) where s_j and d_j are j's parents

# Reference
Mrode & Pocrnic (2024), Chapter 2
"""
function relationship_matrix_recursive(ped::Pedigree)
    n = ped.n
    A = zeros(n, n)

    # Memoization for efficiency
    computed = falses(n, n)

    function compute_relationship(i, j)
        if i > j
            return compute_relationship(j, i)
        end

        if computed[i, j]
            return A[i, j]
        end

        s_j = ped.sires[j]
        d_j = ped.dams[j]

        if i == j
            # Diagonal element
            if s_j == 0 && d_j == 0
                val = 1.0
            elseif s_j == 0 || d_j == 0
                val = 1.0
            else
                val = 1.0 + 0.5 * compute_relationship(s_j, d_j)
            end
        else
            # Off-diagonal element
            if s_j == 0 && d_j == 0
                val = 0.0
            elseif s_j == 0
                val = 0.5 * compute_relationship(i, d_j)
            elseif d_j == 0
                val = 0.5 * compute_relationship(i, s_j)
            else
                val = 0.5 * (compute_relationship(i, s_j) + compute_relationship(i, d_j))
            end
        end

        A[i, j] = val
        A[j, i] = val
        computed[i, j] = true
        computed[j, i] = true

        return val
    end

    # Compute all elements
    for i in 1:n
        for j in i:n
            compute_relationship(i, j)
        end
    end

    # Store inbreeding
    for i in 1:n
        ped.inbreeding[i] = A[i, i] - 1.0
    end

    return A
end

"""
    inverse_relationship_matrix(ped::Pedigree; method::Symbol=:henderson)

Compute the inverse of the Numerator Relationship Matrix (A⁻¹).

A⁻¹ is computed directly from the pedigree without first forming A,
using Henderson's rules. This is much more efficient for large pedigrees.

# Methods
- `:henderson`: Henderson's rules (default, O(n))
- `:direct`: Invert A directly (for small pedigrees, O(n³))

# Henderson's Rules (with inbreeding)
For each animal i with sire s and dam d:

1. Add to A⁻¹[i,i]: α_i
2. Add to A⁻¹[s,i] and A⁻¹[i,s]: -α_i/2
3. Add to A⁻¹[d,i] and A⁻¹[i,d]: -α_i/2
4. Add to A⁻¹[s,s]: α_i/4
5. Add to A⁻¹[s,d] and A⁻¹[d,s]: α_i/4
6. Add to A⁻¹[d,d]: α_i/4

where α_i = 1/[0.5 - 0.25(F_s + F_d)] when both parents known
      α_i = 1/[0.75 - 0.25*F_known] when one parent known
      α_i = 1 when both parents unknown

# Returns
- `SparseMatrixCSC{Float64, Int}`: Sparse A⁻¹ matrix

# Reference
Mrode & Pocrnic (2024), Chapter 2, Section 2.4
Henderson (1976)
Quaas (1976)
"""
function inverse_relationship_matrix(ped::Pedigree; method::Symbol=:henderson)
    if !ped.sorted
        sort_pedigree!(ped)
    end

    if method == :henderson
        return inverse_relationship_matrix_henderson(ped)
    elseif method == :direct
        A = relationship_matrix(ped)
        return sparse(inv(A))
    else
        error("Unknown method: $method")
    end
end

"""
    inverse_relationship_matrix_henderson(ped::Pedigree)

Compute A⁻¹ using Henderson's rules.

# Algorithm
First compute inbreeding coefficients using Meuwissen & Luo (1992),
then apply Henderson's rules with inbreeding correction.

# Computational Complexity
- Time: O(n) with sparse matrix construction
- Memory: O(n) non-zero elements (approximately 5n)

# Reference
Henderson (1976)
Mrode & Pocrnic (2024), Chapter 2, Equations 2.8-2.10
"""
function inverse_relationship_matrix_henderson(ped::Pedigree)
    n = ped.n

    # Compute inbreeding coefficients if not already done
    if any(isnan, ped.inbreeding)
        compute_inbreeding_meuwissen_luo!(ped)
    end

    F = ped.inbreeding

    # Build A⁻¹ as sparse matrix
    rows = Int[]
    cols = Int[]
    vals = Float64[]

    function add_element!(i, j, val)
        push!(rows, i)
        push!(cols, j)
        push!(vals, val)
        if i != j
            push!(rows, j)
            push!(cols, i)
            push!(vals, val)
        end
    end

    for i in 1:n
        s = ped.sires[i]
        d = ped.dams[i]

        # Compute α_i (Mendelian sampling variance factor)
        if s == 0 && d == 0
            # Both parents unknown
            α = 1.0
        elseif s == 0
            # Only dam known
            α = 4.0 / (3.0 - F[d])
        elseif d == 0
            # Only sire known
            α = 4.0 / (3.0 - F[s])
        else
            # Both parents known
            α = 4.0 / (2.0 - F[s] - F[d])
        end

        # Apply Henderson's rules
        add_element!(i, i, α)

        if s != 0
            add_element!(s, i, -α/2)
            add_element!(s, s, α/4)
        end

        if d != 0
            add_element!(d, i, -α/2)
            add_element!(d, d, α/4)
        end

        if s != 0 && d != 0
            add_element!(s, d, α/4)
        end
    end

    return sparse(rows, cols, vals, n, n)
end

"""
    average_relationship(ped::Pedigree, animals::Vector=Int[])

Compute average relationship among a group of animals.

If no animals specified, computes average for all animals.

# Arguments
- `ped::Pedigree`: The pedigree
- `animals::Vector`: Animal identifiers (original IDs)

# Returns
- `Float64`: Average pairwise relationship

# Reference
Mrode & Pocrnic (2024), Chapter 2
"""
function average_relationship(ped::Pedigree, animals::Vector=Int[])
    if isempty(animals)
        indices = 1:ped.n
    else
        indices = [ped.id_map[a] for a in animals]
    end

    n = length(indices)
    if n < 2
        return 0.0
    end

    A = relationship_matrix(ped)

    total = 0.0
    count = 0
    for i in 1:n
        for j in (i+1):n
            total += A[indices[i], indices[j]]
            count += 1
        end
    end

    return total / count
end

"""
    pairwise_relationship(ped::Pedigree, animal1, animal2)

Compute relationship between two specific animals.

# Arguments
- `ped::Pedigree`: The pedigree
- `animal1, animal2`: Animal identifiers

# Returns
- `Float64`: Additive genetic relationship

# Example
```julia
r = pairwise_relationship(ped, 3, 4)  # Relationship between animals 3 and 4
```
"""
function pairwise_relationship(ped::Pedigree, animal1, animal2)
    idx1 = haskey(ped.id_map, animal1) ? ped.id_map[animal1] : animal1
    idx2 = haskey(ped.id_map, animal2) ? ped.id_map[animal2] : animal2

    @assert 1 <= idx1 <= ped.n "Animal $animal1 not in pedigree"
    @assert 1 <= idx2 <= ped.n "Animal $animal2 not in pedigree"

    # Use recursive formula to avoid computing full A
    function compute_a(i, j)
        if i > j
            return compute_a(j, i)
        end

        s_j = ped.sires[j]
        d_j = ped.dams[j]

        if i == j
            if s_j == 0 && d_j == 0
                return 1.0
            elseif s_j == 0 || d_j == 0
                return 1.0
            else
                return 1.0 + 0.5 * compute_a(s_j, d_j)
            end
        else
            if s_j == 0 && d_j == 0
                return 0.0
            elseif s_j == 0
                return 0.5 * compute_a(i, d_j)
            elseif d_j == 0
                return 0.5 * compute_a(i, s_j)
            else
                return 0.5 * (compute_a(i, s_j) + compute_a(i, d_j))
            end
        end
    end

    return compute_a(idx1, idx2)
end

"""
    relationship_coefficient_matrix(ped::Pedigree)

Compute the relationship coefficient matrix for sires.

Used in the sire model where only sire relationships are needed.

# Returns
- `Matrix{Float64}`: Relationship matrix among sires only
"""
function relationship_coefficient_matrix(ped::Pedigree, sire_ids::Vector)
    n_sires = length(sire_ids)
    A_sires = zeros(n_sires, n_sires)

    for i in 1:n_sires
        for j in i:n_sires
            r = pairwise_relationship(ped, sire_ids[i], sire_ids[j])
            A_sires[i, j] = r
            A_sires[j, i] = r
        end
    end

    return A_sires
end

"""
    cholesky_decomposition_A(ped::Pedigree)

Compute Cholesky decomposition A = LL' efficiently from pedigree.

L_ij = 0.5 * (L_s,j + L_d,j) for j < i
L_ii = √(0.5 - 0.25(F_s + F_d))

# Returns
- `LowerTriangular{Float64}`: Lower Cholesky factor L

# Reference
Mrode & Pocrnic (2024), Chapter 2
Henderson (1976)
"""
function cholesky_decomposition_A(ped::Pedigree)
    n = ped.n

    # Ensure inbreeding is computed
    if any(isnan, ped.inbreeding)
        compute_inbreeding_meuwissen_luo!(ped)
    end

    F = ped.inbreeding
    L = zeros(n, n)

    for i in 1:n
        s = ped.sires[i]
        d = ped.dams[i]

        # Compute off-diagonal elements
        for j in 1:(i-1)
            if s == 0 && d == 0
                L[i, j] = 0.0
            elseif s == 0
                L[i, j] = 0.5 * L[d, j]
            elseif d == 0
                L[i, j] = 0.5 * L[s, j]
            else
                L[i, j] = 0.5 * (L[s, j] + L[d, j])
            end
        end

        # Compute diagonal element
        if s == 0 && d == 0
            L[i, i] = 1.0
        elseif s == 0 || d == 0
            # Mendelian sampling variance with one unknown parent
            L[i, i] = sqrt(0.75 - 0.25 * (s == 0 ? F[d] : F[s]))
        else
            L[i, i] = sqrt(0.5 - 0.25 * (F[s] + F[d]))
        end
    end

    return LowerTriangular(L)
end

"""
    D_matrix(ped::Pedigree)

Compute the diagonal matrix D of Mendelian sampling variances.

D_ii = Var(Mendelian sampling term for animal i)

For animal i with sire s and dam d:
- Both parents unknown: D_ii = 1
- One parent unknown: D_ii = 3/4 - (1/4)*F_known
- Both known: D_ii = 1/2 - (1/4)*(F_s + F_d)

# Returns
- `Diagonal{Float64}`: Diagonal matrix of Mendelian sampling variances

# Reference
Mrode & Pocrnic (2024), Chapter 2
Henderson (1976)
"""
function D_matrix(ped::Pedigree)
    n = ped.n

    # Ensure inbreeding is computed
    if any(isnan, ped.inbreeding)
        compute_inbreeding_meuwissen_luo!(ped)
    end

    F = ped.inbreeding
    d = zeros(n)

    for i in 1:n
        s = ped.sires[i]
        dm = ped.dams[i]

        if s == 0 && dm == 0
            d[i] = 1.0
        elseif s == 0
            d[i] = 0.75 - 0.25 * F[dm]
        elseif dm == 0
            d[i] = 0.75 - 0.25 * F[s]
        else
            d[i] = 0.5 - 0.25 * (F[s] + F[dm])
        end
    end

    return Diagonal(d)
end
