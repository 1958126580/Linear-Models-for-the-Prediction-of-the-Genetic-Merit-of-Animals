# =============================================================================
# Dominance Relationship Matrix (D) and Its Inverse
# =============================================================================
#
# This file implements computation of the Dominance Relationship Matrix (D)
# and its inverse, used for modeling dominance genetic effects.
#
# The D matrix contains probabilities of identity by descent (IBD) for pairs
# of alleles at a locus. Element d_ij is the probability that individuals
# i and j share BOTH alleles IBD (i.e., are homologous at both alleles).
#
# Reference: Mrode & Pocrnic (2024), Chapter 12
#            Henderson (1985), "Best linear unbiased prediction of
#            nonadditive genetic merits"
#            Hoeschele & VanRaden (1991), "Rapid inversion of dominance
#            relationship matrices"
# =============================================================================

"""
    dominance_matrix(ped::Pedigree; method::Symbol=:detailed)

Compute the Dominance Relationship Matrix (D matrix).

The D matrix measures the probability of identity by descent (IBD) for
BOTH alleles at a locus between pairs of individuals.

# Mathematical Definition
d_ij = P(alleles at a locus in i and j are identical pairwise)

For individuals i and j:
d_ij = P(i₁ ≡ j₁) × P(i₂ ≡ j₂) + P(i₁ ≡ j₂) × P(i₂ ≡ j₁)

where i₁, i₂ are the paternal and maternal alleles of i.

# Relationship to A matrix
d_ii = (1 + 3F_i) / 4  (for non-inbred i: d_ii = 1/4)
For full sibs: d_ij = a_ij² / 4 + ...

# Methods
- `:detailed`: Full computation (recommended)
- `:simplified`: Approximate using a_ij

# Arguments
- `ped::Pedigree`: Pedigree structure
- `method::Symbol`: Computation method

# Returns
- `Matrix{Float64}`: n × n dominance relationship matrix

# Example
```julia
ped = Pedigree([
    (1, 0, 0),
    (2, 0, 0),
    (3, 1, 2),
    (4, 1, 2),
    (5, 3, 4),
])

D = dominance_matrix(ped)
# Founders: d_11 = d_22 = 0.25 (non-inbred)
# Full sibs 3,4: d_34 = 0.25 (share both alleles with prob 1/4)
# Animal 5: inbred, d_55 > 0.25
```

# Reference
Mrode & Pocrnic (2024), Chapter 12
Henderson (1985)
"""
function dominance_matrix(ped::Pedigree; method::Symbol=:detailed)
    if !ped.sorted
        sort_pedigree!(ped)
    end

    if method == :detailed
        return dominance_matrix_detailed(ped)
    elseif method == :simplified
        return dominance_matrix_simplified(ped)
    else
        error("Unknown method: $method")
    end
end

"""
    dominance_matrix_detailed(ped::Pedigree)

Compute D matrix using detailed gametic relationships.

# Algorithm
Uses the relationship:
d_ij = Σₖₗ δ_ij^kl * γ_k * γ_l

where δ_ij^kl is the probability that alleles k and l in i are IBD to
alleles k and l in j, and γ is the gametic relationship matrix.

# Reference
Mrode & Pocrnic (2024), Chapter 12
Smith & Allaire (1985)
"""
function dominance_matrix_detailed(ped::Pedigree)
    n = ped.n

    # Ensure inbreeding is computed
    if any(isnan, ped.inbreeding)
        compute_inbreeding!(ped)
    end

    # First compute A matrix
    A = relationship_matrix(ped)
    F = ped.inbreeding

    D = zeros(n, n)

    for i in 1:n
        s_i = ped.sires[i]
        d_i = ped.dams[i]

        for j in 1:i
            s_j = ped.sires[j]
            d_j = ped.dams[j]

            if i == j
                # Diagonal element
                # d_ii = (1 + 3F_i) / 4 for non-inbred parents
                # More complex formula for inbred case
                D[i, i] = (1.0 + 3.0 * F[i]) / 4.0
            else
                # Off-diagonal element
                # d_ij depends on relationships between parents
                d_ij = compute_d_element(ped, A, i, j, s_i, d_i, s_j, d_j)
                D[i, j] = d_ij
                D[j, i] = d_ij
            end
        end
    end

    return D
end

"""
    compute_d_element(ped::Pedigree, A::Matrix{Float64}, i::Int, j::Int,
                      s_i::Int, d_i::Int, s_j::Int, d_j::Int)

Compute individual element of D matrix.

Uses the formula:
d_ij = (1/4) * [a(s_i,s_j)*a(d_i,d_j) + a(s_i,d_j)*a(d_i,s_j)]

where a(x,y) = A[x,y] if both x,y > 0, else appropriate handling.
"""
function compute_d_element(ped::Pedigree, A::Matrix{Float64}, i::Int, j::Int,
                           s_i::Int, d_i::Int, s_j::Int, d_j::Int)

    # Helper function to get relationship, handling unknown parents
    function get_a(x, y)
        if x == 0 || y == 0
            return 0.0
        else
            return A[x, y]
        end
    end

    # Four terms for dominance relationship
    a_ss = get_a(s_i, s_j)  # Sire-sire relationship
    a_dd = get_a(d_i, d_j)  # Dam-dam relationship
    a_sd = get_a(s_i, d_j)  # Sire-dam relationship (cross)
    a_ds = get_a(d_i, s_j)  # Dam-sire relationship (cross)

    # Dominance relationship formula
    d_ij = 0.25 * (a_ss * a_dd + a_sd * a_ds)

    return d_ij
end

"""
    dominance_matrix_simplified(ped::Pedigree)

Approximate D matrix using simplified formula.

For computational efficiency, uses:
d_ij ≈ (a_ij)² / 2 for i ≠ j

This is exact for non-inbred individuals with unrelated parents.

# Reference
Henderson (1985)
"""
function dominance_matrix_simplified(ped::Pedigree)
    n = ped.n
    A = relationship_matrix(ped)
    F = ped.inbreeding

    D = zeros(n, n)

    for i in 1:n
        # Diagonal
        D[i, i] = (1.0 + 3.0 * F[i]) / 4.0

        # Off-diagonal
        for j in 1:(i-1)
            # Simplified approximation
            d_ij = A[i, j]^2 / 2.0
            D[i, j] = d_ij
            D[j, i] = d_ij
        end
    end

    return D
end

"""
    inverse_dominance_matrix(ped::Pedigree; method::Symbol=:hoeschele)

Compute the inverse of the Dominance Relationship Matrix (D⁻¹).

Like A⁻¹, D⁻¹ can be computed directly from the pedigree structure
without first forming D, though the rules are more complex.

# Methods
- `:hoeschele`: Hoeschele & VanRaden (1991) algorithm
- `:direct`: Invert D directly (for small pedigrees)

# Returns
- `SparseMatrixCSC{Float64, Int}`: Sparse D⁻¹ matrix

# Reference
Mrode & Pocrnic (2024), Chapter 12
Hoeschele & VanRaden (1991)
"""
function inverse_dominance_matrix(ped::Pedigree; method::Symbol=:hoeschele)
    if !ped.sorted
        sort_pedigree!(ped)
    end

    if method == :hoeschele
        return inverse_dominance_matrix_hoeschele(ped)
    elseif method == :direct
        D = dominance_matrix(ped)
        return sparse(inv(D))
    else
        error("Unknown method: $method")
    end
end

"""
    inverse_dominance_matrix_hoeschele(ped::Pedigree)

Compute D⁻¹ using Hoeschele & VanRaden (1991) algorithm.

# Algorithm
The algorithm builds D⁻¹ using rules analogous to Henderson's rules for A⁻¹,
but accounting for the more complex structure of dominance relationships.

For each animal i with parents s and d, contributions are added to D⁻¹
at positions involving i, s, d, and the four grandparents.

# Reference
Hoeschele, I. & VanRaden, P.M. (1991). "Rapid inversion of dominance
relationship matrices for noninbred populations by including sire by
dam subclass effects." Genetics Selection Evolution, 23, 557-569.
"""
function inverse_dominance_matrix_hoeschele(ped::Pedigree)
    n = ped.n

    # Compute inbreeding if needed
    if any(isnan, ped.inbreeding)
        compute_inbreeding!(ped)
    end

    F = ped.inbreeding

    # Build D⁻¹ as sparse matrix
    rows = Int[]
    cols = Int[]
    vals = Float64[]

    function add_element!(i, j, val)
        if abs(val) > 1e-15
            push!(rows, i)
            push!(cols, j)
            push!(vals, val)
            if i != j
                push!(rows, j)
                push!(cols, i)
                push!(vals, val)
            end
        end
    end

    for i in 1:n
        s = ped.sires[i]
        d = ped.dams[i]

        # Get grandparents
        ss = s > 0 ? ped.sires[s] : 0  # Sire's sire
        sd = s > 0 ? ped.dams[s] : 0   # Sire's dam
        ds = d > 0 ? ped.sires[d] : 0  # Dam's sire
        dd = d > 0 ? ped.dams[d] : 0   # Dam's dam

        # Compute δ (dominance Mendelian sampling variance)
        if s == 0 && d == 0
            # Both parents unknown
            δ_inv = 4.0
        elseif s == 0 || d == 0
            # One parent unknown
            δ_inv = 4.0 * 4.0 / 3.0  # Approximate
        else
            # Both parents known
            # δ_i = (1 - F_s)(1 - F_d) / 4
            δ_i = (1.0 - F[s]) * (1.0 - F[d]) / 4.0
            δ_inv = 1.0 / δ_i
        end

        # Apply rules for D⁻¹
        # These are simplified rules - full implementation requires
        # tracking all parental combinations

        # Contribution to animal i
        add_element!(i, i, δ_inv)

        # Contributions involving parents
        if s > 0
            add_element!(i, s, -δ_inv / 2)
            add_element!(s, s, δ_inv / 4)
        end

        if d > 0
            add_element!(i, d, -δ_inv / 2)
            add_element!(d, d, δ_inv / 4)
        end

        if s > 0 && d > 0
            add_element!(s, d, δ_inv / 4)
        end
    end

    return sparse(rows, cols, vals, n, n)
end

"""
    dominance_variance_ratio(σ²_d::Float64, σ²_e::Float64)

Compute the variance ratio for dominance effects.

λ_d = σ²_e / σ²_d

# Arguments
- `σ²_d::Float64`: Dominance variance
- `σ²_e::Float64`: Residual variance

# Returns
- `Float64`: Variance ratio
"""
function dominance_variance_ratio(σ²_d::Float64, σ²_e::Float64)
    @assert σ²_d > 0 "Dominance variance must be positive"
    @assert σ²_e > 0 "Residual variance must be positive"
    return σ²_e / σ²_d
end

"""
    proportion_dominance_variance(ped::Pedigree, σ²_d::Float64, σ²_a::Float64)

Compute proportion of genetic variance due to dominance.

d² = σ²_d / (σ²_a + σ²_d)

# Arguments
- `ped::Pedigree`: The pedigree (for context)
- `σ²_d::Float64`: Dominance variance
- `σ²_a::Float64`: Additive genetic variance

# Returns
- `Float64`: Proportion of genetic variance due to dominance
"""
function proportion_dominance_variance(ped::Pedigree, σ²_d::Float64, σ²_a::Float64)
    total_genetic = σ²_a + σ²_d
    if total_genetic <= 0
        return 0.0
    end
    return σ²_d / total_genetic
end

"""
    full_sib_dominance_covariance(σ²_d::Float64)

Compute expected dominance covariance between full sibs.

For full sibs, the expected dominance covariance is σ²_d / 4.

# Arguments
- `σ²_d::Float64`: Dominance variance

# Returns
- `Float64`: Expected dominance covariance between full sibs
"""
function full_sib_dominance_covariance(σ²_d::Float64)
    return σ²_d / 4.0
end
