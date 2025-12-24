# =============================================================================
# Genomic Relationship Matrix (G) and Its Inverse
# =============================================================================
#
# This file implements computation of the Genomic Relationship Matrix (G)
# which replaces the pedigree-based A matrix when genomic information is
# available. The G matrix measures realized genetic relationships based
# on actual allele sharing.
#
# Key methods:
# - VanRaden (2008) Method 1 and Method 2
# - Yang et al. (2010) method
# - GCTA method
#
# Reference: Mrode & Pocrnic (2024), Chapter 10
#            VanRaden (2008), "Efficient methods to compute genomic predictions"
#            Yang et al. (2010), "Common SNPs explain a large proportion of
#            the heritability for human height"
# =============================================================================

"""
    genomic_relationship_matrix(geno::GenotypeMatrix; method::Symbol=:vanraden1)

Compute the Genomic Relationship Matrix (G matrix).

The G matrix contains realized genetic relationships based on SNP data,
capturing actual allele sharing rather than expected sharing from pedigree.

# Methods
- `:vanraden1`: VanRaden (2008) Method 1 (default)
- `:vanraden2`: VanRaden (2008) Method 2
- `:yang`: Yang et al. (2010) / GCTA method
- `:gower`: Gower's similarity coefficient

# VanRaden Method 1
    G = ZZ' / (2 Σⱼ pⱼ(1-pⱼ))

where Z is the centered genotype matrix: Z_ij = M_ij - 2pⱼ

# VanRaden Method 2
    G = ZDZ' / n

where D = diag(1/(2pⱼ(1-pⱼ)))

# Yang/GCTA Method
    G_ij = (1/m) Σₖ (x_ik - 2pₖ)(x_jk - 2pₖ) / (2pₖ(1-pₖ))

# Arguments
- `geno::GenotypeMatrix`: Genotype data
- `method::Symbol`: Computation method

# Returns
- `Matrix{Float64}`: n × n genomic relationship matrix

# Example
```julia
geno = GenotypeMatrix(M, animals, snps)
G = genomic_relationship_matrix(geno)
```

# Reference
VanRaden (2008)
Mrode & Pocrnic (2024), Chapter 10, Equations 10.1-10.5
"""
function genomic_relationship_matrix(geno::GenotypeMatrix; method::Symbol=:vanraden1)
    if method == :vanraden1
        return grm_vanraden1(geno)
    elseif method == :vanraden2
        return grm_vanraden2(geno)
    elseif method == :yang
        return grm_yang(geno)
    elseif method == :gower
        return grm_gower(geno)
    else
        error("Unknown method: $method. Use :vanraden1, :vanraden2, :yang, or :gower")
    end
end

"""
    grm_vanraden1(geno::GenotypeMatrix)

Compute G using VanRaden (2008) Method 1.

# Algorithm
1. Center genotypes: Z = M - 2p
2. Compute scaling factor: k = 2 Σⱼ pⱼ(1-pⱼ)
3. Compute G = ZZ' / k

# Reference
VanRaden (2008), Equation 2
"""
function grm_vanraden1(geno::GenotypeMatrix)
    M = geno.M
    p = geno.allele_frequencies
    n, m = size(M)

    # Center genotypes
    Z = copy(M)
    for j in 1:m
        Z[:, j] .-= 2 * p[j]
    end

    # Handle missing values (replace with 0 after centering)
    Z[isnan.(Z)] .= 0.0

    # Scaling factor
    k = 2 * sum(p .* (1 .- p))

    if k < 1e-10
        @warn "Scaling factor near zero. Check allele frequencies."
        k = 1.0
    end

    # Compute G
    G = (Z * Z') / k

    return G
end

"""
    grm_vanraden2(geno::GenotypeMatrix)

Compute G using VanRaden (2008) Method 2.

# Algorithm
1. Center genotypes: Z = M - 2p
2. Scale each column: Zⱼ = Zⱼ / √(2pⱼ(1-pⱼ))
3. Compute G = ZZ' / m

# Reference
VanRaden (2008), Equation 3
"""
function grm_vanraden2(geno::GenotypeMatrix)
    M = geno.M
    p = geno.allele_frequencies
    n, m = size(M)

    # Center and scale genotypes
    Z = copy(M)
    for j in 1:m
        Z[:, j] .-= 2 * p[j]
        scale = sqrt(2 * p[j] * (1 - p[j]))
        if scale > 0.001
            Z[:, j] ./= scale
        end
    end

    # Handle missing values
    Z[isnan.(Z)] .= 0.0

    # Compute G
    G = (Z * Z') / m

    return G
end

"""
    grm_yang(geno::GenotypeMatrix)

Compute G using Yang et al. (2010) / GCTA method.

# Algorithm
G_ij = (1/m) Σₖ (x_ik - 2pₖ)(x_jk - 2pₖ) / (2pₖ(1-pₖ))

This method gives more weight to rare variants.

# Reference
Yang et al. (2010)
"""
function grm_yang(geno::GenotypeMatrix)
    M = geno.M
    p = geno.allele_frequencies
    n, m = size(M)

    G = zeros(n, n)

    for j in 1:m
        pj = p[j]
        variance = 2 * pj * (1 - pj)

        if variance < 0.001
            continue
        end

        for i in 1:n
            if isnan(M[i, j])
                continue
            end
            zi = (M[i, j] - 2 * pj) / sqrt(variance)

            for k in i:n
                if isnan(M[k, j])
                    continue
                end
                zk = (M[k, j] - 2 * pj) / sqrt(variance)

                G[i, k] += zi * zk
                if i != k
                    G[k, i] += zi * zk
                end
            end
        end
    end

    G ./= m

    return G
end

"""
    grm_gower(geno::GenotypeMatrix)

Compute G using Gower's similarity coefficient.

Measures proportion of shared alleles rather than genetic covariance.
"""
function grm_gower(geno::GenotypeMatrix)
    M = geno.M
    n, m = size(M)

    G = zeros(n, n)

    for i in 1:n
        for k in i:n
            shared = 0.0
            total = 0.0

            for j in 1:m
                if !isnan(M[i, j]) && !isnan(M[k, j])
                    shared += 2 - abs(M[i, j] - M[k, j])
                    total += 2.0
                end
            end

            if total > 0
                G[i, k] = shared / total
                G[k, i] = G[i, k]
            end
        end
    end

    return G
end

"""
    inverse_genomic_matrix(G::Matrix{Float64}; regularization::Float64=0.0)

Compute the inverse of the genomic relationship matrix.

# Arguments
- `G::Matrix{Float64}`: Genomic relationship matrix
- `regularization::Float64`: Regularization parameter for numerical stability

# Notes
G may be singular or near-singular when n > m (more animals than SNPs).
Regularization adds λI to G before inversion.

# Reference
Mrode & Pocrnic (2024), Chapter 10
"""
function inverse_genomic_matrix(G::Matrix{Float64}; regularization::Float64=0.0)
    n = size(G, 1)

    # Check condition number
    G_work = regularization > 0 ? G + regularization * I(n) : G

    cond_num = cond(G_work)
    if cond_num > 1e10
        @warn "G matrix is ill-conditioned (κ = $cond_num). Consider regularization."
    end

    return inv(G_work)
end

"""
    blend_matrices(G::Matrix{Float64}, A::Matrix{Float64};
                  α::Float64=0.95, β::Float64=0.05)

Blend genomic and pedigree-based relationship matrices.

G_blend = α*G + β*A

Blending with A helps ensure G is positive definite and accounts for
pedigree information not captured by SNPs.

# Arguments
- `G::Matrix{Float64}`: Genomic relationship matrix
- `A::Matrix{Float64}`: Pedigree-based relationship matrix
- `α::Float64`: Weight for G (default 0.95)
- `β::Float64`: Weight for A (default 0.05)

# Reference
VanRaden (2008)
Aguilar et al. (2010)
"""
function blend_matrices(G::Matrix{Float64}, A::Matrix{Float64};
                       α::Float64=0.95, β::Float64=0.05)
    @assert size(G) == size(A) "G and A must have same dimensions"
    @assert α + β ≈ 1.0 "Weights should sum to 1"

    return α * G + β * A
end

"""
    scale_G_to_A(G::Matrix{Float64}, A22::Matrix{Float64})

Scale G to be compatible with pedigree-based A matrix.

This transformation ensures G and A have the same scale and base,
which is important for single-step GBLUP.

# Algorithm
G* = a + b*G

where a and b are chosen so that:
- mean(G*) = mean(A22)
- var(G*) = var(A22)

# Reference
Mrode & Pocrnic (2024), Chapter 10
Vitezica et al. (2011)
"""
function scale_G_to_A(G::Matrix{Float64}, A22::Matrix{Float64})
    @assert size(G) == size(A22) "G and A22 must have same dimensions"

    # Off-diagonal elements only
    n = size(G, 1)
    g_offdiag = Float64[]
    a_offdiag = Float64[]

    for i in 1:n
        for j in (i+1):n
            push!(g_offdiag, G[i, j])
            push!(a_offdiag, A22[i, j])
        end
    end

    # Compute regression coefficients
    mean_g = mean(g_offdiag)
    mean_a = mean(a_offdiag)
    var_g = var(g_offdiag)
    var_a = var(a_offdiag)

    if var_g < 1e-10
        @warn "G has very low variance. Cannot scale."
        return G
    end

    b = sqrt(var_a / var_g)
    a = mean_a - b * mean_g

    # Scale G
    G_scaled = a .+ b .* G

    return G_scaled
end

"""
    genomic_inbreeding(G::Matrix{Float64})

Extract genomic inbreeding coefficients from G matrix diagonal.

F_g = diag(G) - 1

# Arguments
- `G::Matrix{Float64}`: Genomic relationship matrix

# Returns
- `Vector{Float64}`: Genomic inbreeding coefficients
"""
function genomic_inbreeding(G::Matrix{Float64})
    return diag(G) .- 1.0
end

"""
    grm_summary(G::Matrix{Float64})

Generate summary statistics for genomic relationship matrix.
"""
function grm_summary(G::Matrix{Float64})
    n = size(G, 1)

    # Diagonal elements (1 + F)
    diag_elements = diag(G)

    # Off-diagonal elements
    offdiag = Float64[]
    for i in 1:n
        for j in (i+1):n
            push!(offdiag, G[i, j])
        end
    end

    return (
        n_animals = n,
        mean_diagonal = round(mean(diag_elements), digits=4),
        mean_offdiagonal = round(mean(offdiag), digits=4),
        min_offdiagonal = round(minimum(offdiag), digits=4),
        max_offdiagonal = round(maximum(offdiag), digits=4),
        mean_inbreeding = round(mean(diag_elements) - 1, digits=4)
    )
end
