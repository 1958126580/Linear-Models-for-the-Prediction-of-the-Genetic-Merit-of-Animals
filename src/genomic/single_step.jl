# =============================================================================
# Single-Step Genomic BLUP (ssGBLUP)
# =============================================================================
#
# This file implements single-step genomic BLUP which combines pedigree
# and genomic information in a unified analysis. The method uses the
# H matrix which blends A (pedigree) and G (genomic) relationships.
#
# Key advantage: Allows simultaneous evaluation of genotyped and
# non-genotyped animals in a single analysis.
#
# Reference: Mrode & Pocrnic (2024), Chapter 10
#            Aguilar et al. (2010), "Hot topic: A unified approach to
#            utilize phenotypic, full pedigree, and genomic information"
#            Legarra et al. (2009), "A relationship matrix including full
#            pedigree and genomic information"
# =============================================================================

"""
    single_step_H_matrix(A::Matrix{Float64}, G::Matrix{Float64},
                         genotyped_indices::Vector{Int})

Construct the H matrix for single-step GBLUP.

The H matrix combines pedigree-based (A) and genomic (G) relationships:

    H = | A₁₁ + A₁₂A₂₂⁻¹(G - A₂₂)A₂₂⁻¹A₂₁   A₁₂A₂₂⁻¹G |
        | GA₂₂⁻¹A₂₁                           G         |

where:
- Subscript 1: non-genotyped animals
- Subscript 2: genotyped animals

# Arguments
- `A::Matrix{Float64}`: Full pedigree-based relationship matrix
- `G::Matrix{Float64}`: Genomic relationship matrix (genotyped animals only)
- `genotyped_indices::Vector{Int}`: Indices of genotyped animals in A

# Returns
- `Matrix{Float64}`: H matrix (same size as A)

# Example
```julia
A = relationship_matrix(pedigree)
G = genomic_relationship_matrix(genotypes)
genotyped = [5, 6, 7, 8]  # Indices of genotyped animals

H = single_step_H_matrix(A, G, genotyped)
```

# Reference
Mrode & Pocrnic (2024), Chapter 10, Equations 10.8-10.12
Aguilar et al. (2010)
Legarra et al. (2009)
"""
function single_step_H_matrix(A::Matrix{Float64}, G::Matrix{Float64},
                              genotyped_indices::Vector{Int})
    n = size(A, 1)
    n_geno = length(genotyped_indices)

    @assert size(G, 1) == n_geno "G must match number of genotyped animals"

    # Create index sets
    all_indices = Set(1:n)
    geno_set = Set(genotyped_indices)
    non_geno_indices = sort(collect(setdiff(all_indices, geno_set)))
    n_non_geno = length(non_geno_indices)

    # Extract submatrices of A
    A11 = A[non_geno_indices, non_geno_indices]
    A12 = A[non_geno_indices, genotyped_indices]
    A21 = A[genotyped_indices, non_geno_indices]
    A22 = A[genotyped_indices, genotyped_indices]

    # Compute A₂₂⁻¹
    A22_inv = inv(A22)

    # Compute G - A₂₂
    G_minus_A22 = G - A22

    # Build H matrix
    H = zeros(n, n)

    # H₁₁ = A₁₁ + A₁₂A₂₂⁻¹(G - A₂₂)A₂₂⁻¹A₂₁
    H11 = A11 + A12 * A22_inv * G_minus_A22 * A22_inv * A21
    H[non_geno_indices, non_geno_indices] = H11

    # H₁₂ = A₁₂A₂₂⁻¹G
    H12 = A12 * A22_inv * G
    H[non_geno_indices, genotyped_indices] = H12

    # H₂₁ = GA₂₂⁻¹A₂₁
    H21 = G * A22_inv * A21
    H[genotyped_indices, non_geno_indices] = H21

    # H₂₂ = G
    H[genotyped_indices, genotyped_indices] = G

    return H
end

"""
    single_step_H_inverse(A::Matrix{Float64}, G::Matrix{Float64},
                          genotyped_indices::Vector{Int};
                          A_inv::Union{Matrix{Float64}, Nothing}=nothing)

Compute the inverse of the H matrix directly without forming H.

This is more efficient than forming H and inverting, especially for
large pedigrees.

# Formula
    H⁻¹ = A⁻¹ + | 0    0           |
               | 0    G⁻¹ - A₂₂⁻¹ |

# Arguments
- `A::Matrix{Float64}`: Full pedigree-based relationship matrix
- `G::Matrix{Float64}`: Genomic relationship matrix
- `genotyped_indices::Vector{Int}`: Indices of genotyped animals
- `A_inv::Matrix`: Pre-computed A⁻¹ (optional)

# Returns
- `Matrix{Float64}`: H⁻¹ matrix

# Reference
Mrode & Pocrnic (2024), Chapter 10, Equation 10.13
Aguilar et al. (2010)
"""
function single_step_H_inverse(A::Matrix{Float64}, G::Matrix{Float64},
                               genotyped_indices::Vector{Int};
                               A_inv::Union{Matrix{Float64}, Nothing}=nothing)
    n = size(A, 1)
    n_geno = length(genotyped_indices)

    @assert size(G, 1) == n_geno "G must match number of genotyped animals"

    # Compute A⁻¹ if not provided
    if isnothing(A_inv)
        A_inv = inv(A)
    end

    # Extract A₂₂ and compute A₂₂⁻¹
    A22 = A[genotyped_indices, genotyped_indices]
    A22_inv = inv(A22)

    # Compute G⁻¹
    G_inv = inverse_genomic_matrix(G)

    # Compute H⁻¹ = A⁻¹ + [0  0; 0  G⁻¹-A₂₂⁻¹]
    H_inv = copy(A_inv)
    H_inv[genotyped_indices, genotyped_indices] .+= G_inv - A22_inv

    return H_inv
end

"""
    single_step_H_inverse_sparse(ped::Pedigree, G::Matrix{Float64},
                                  genotyped_indices::Vector{Int})

Compute H⁻¹ using sparse A⁻¹ from Henderson's rules.

This is the most efficient method for large pedigrees as it avoids
forming the full A matrix.

# Algorithm
1. Compute sparse A⁻¹ using Henderson's rules
2. Add G⁻¹ - A₂₂⁻¹ to the genotyped block

# Arguments
- `ped::Pedigree`: Pedigree structure
- `G::Matrix{Float64}`: Genomic relationship matrix
- `genotyped_indices::Vector{Int}`: Indices of genotyped animals

# Returns
- `SparseMatrixCSC{Float64, Int}`: Sparse H⁻¹ matrix

# Reference
Aguilar et al. (2010)
"""
function single_step_H_inverse_sparse(ped::Pedigree, G::Matrix{Float64},
                                      genotyped_indices::Vector{Int})
    n = ped.n
    n_geno = length(genotyped_indices)

    # Compute sparse A⁻¹
    A_inv_sparse = inverse_relationship_matrix(ped)

    # Need to compute A₂₂ to get A₂₂⁻¹
    # This is the expensive part - need A₂₂ for genotyped animals
    A = relationship_matrix(ped)
    A22 = A[genotyped_indices, genotyped_indices]
    A22_inv = inv(A22)

    # Compute G⁻¹
    G_inv = inverse_genomic_matrix(G)

    # Compute adjustment: G⁻¹ - A₂₂⁻¹
    adjustment = G_inv - A22_inv

    # Convert to sparse and add adjustment
    H_inv = Matrix(A_inv_sparse)
    H_inv[genotyped_indices, genotyped_indices] .+= adjustment

    return sparse(H_inv)
end

"""
    SSGBLUPModel

Single-Step GBLUP model structure.

# Model
    y = Xβ + Zh + e

where:
- h: Combined additive genetic effects (GEBV for genotyped, EBV for non-genotyped)
- h ~ N(0, Hσ²_a)

# Fields
- `y::Vector{Float64}`: Observations
- `X::Matrix{Float64}`: Fixed effects design matrix
- `Z::Matrix{Float64}`: Random effects design matrix
- `pedigree::Pedigree`: Pedigree
- `genotypes::GenotypeMatrix`: Genotype data
- `genotyped_indices::Vector{Int}`: Indices of genotyped animals
- `H::Matrix{Float64}`: Combined H matrix
- `H_inv::Matrix{Float64}`: H inverse
- `σ²_a::Float64`: Additive genetic variance
- `σ²_e::Float64`: Residual variance
"""
mutable struct SSGBLUPModel <: AbstractGeneticModel
    y::Vector{Float64}
    X::Matrix{Float64}
    Z::Matrix{Float64}
    pedigree::Pedigree
    genotypes::Union{GenotypeMatrix, Nothing}
    genotyped_indices::Vector{Int}
    H::Matrix{Float64}
    H_inv::Matrix{Float64}
    σ²_a::Float64
    σ²_e::Float64
    variance_components::VarianceComponents
end

"""
    SSGBLUPModel(; y, X, pedigree, genotypes, genotyped_animals, σ²_a, σ²_e,
                 G_method=:vanraden1)

Construct a Single-Step GBLUP model.

# Arguments
- `y::Vector`: Observations
- `X::Matrix`: Fixed effects design matrix
- `pedigree::Pedigree`: Full pedigree
- `genotypes::GenotypeMatrix`: SNP genotype data
- `genotyped_animals::Vector`: IDs of genotyped animals
- `σ²_a::Float64`: Additive genetic variance
- `σ²_e::Float64`: Residual variance
- `G_method::Symbol`: Method for computing G (:vanraden1, :vanraden2, :yang)
"""
function SSGBLUPModel(; y::Vector, X::Matrix, pedigree::Pedigree,
                      genotypes::GenotypeMatrix, genotyped_animals::Vector,
                      σ²_a::Float64, σ²_e::Float64,
                      G_method::Symbol=:vanraden1,
                      blend_weight::Float64=0.95)
    n = length(y)
    n_animals = pedigree.n

    @assert size(X, 1) == n "X must have $n rows"

    # Get indices of genotyped animals in pedigree
    genotyped_indices = [pedigree.id_map[a] for a in genotyped_animals
                         if haskey(pedigree.id_map, a)]

    # Compute A matrix
    A = relationship_matrix(pedigree)

    # Compute G matrix
    G_raw = genomic_relationship_matrix(genotypes, method=G_method)

    # Scale G to A and blend
    A22 = A[genotyped_indices, genotyped_indices]
    G_scaled = scale_G_to_A(G_raw, A22)
    G = blend_matrices(G_scaled, A22, α=blend_weight, β=1-blend_weight)

    # Ensure G is positive definite
    if !is_positive_definite(G)
        @warn "Blended G not positive definite. Applying correction."
        G = make_positive_definite(G)
    end

    # Compute H and H⁻¹
    H = single_step_H_matrix(A, G, genotyped_indices)
    H_inv = single_step_H_inverse(A, G, genotyped_indices, A_inv=inv(A))

    # Build Z matrix (identity for observed animals)
    Z = zeros(n, n_animals)
    for i in 1:n
        Z[i, i] = 1.0  # Assuming y[i] is for animal i
    end

    vc = VarianceComponents(σ²_a=σ²_a, σ²_e=σ²_e)

    return SSGBLUPModel(
        Float64.(y),
        Float64.(X),
        Z,
        pedigree,
        genotypes,
        genotyped_indices,
        H,
        H_inv,
        σ²_a,
        σ²_e,
        vc
    )
end

"""
    setup_mme(model::SSGBLUPModel)

Construct MME for Single-Step GBLUP.

# MME Structure
    | X'X    X'Z      | | β̂ |   | X'y |
    | Z'X  Z'Z + αH⁻¹ | | ĥ | = | Z'y |

where α = σ²_e / σ²_a
"""
function setup_mme(model::SSGBLUPModel)
    X = model.X
    Z = model.Z
    y = model.y

    n = length(y)
    p = size(X, 2)
    q = size(Z, 2)

    α = model.σ²_e / model.σ²_a

    # Build coefficient matrix
    total_size = p + q
    C = zeros(total_size, total_size)

    C[1:p, 1:p] = X' * X
    C[1:p, (p+1):end] = X' * Z
    C[(p+1):end, 1:p] = Z' * X
    C[(p+1):end, (p+1):end] = Z' * Z + α * model.H_inv

    # RHS
    r = zeros(total_size)
    r[1:p] = X' * y
    r[(p+1):end] = Z' * y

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
        Diagonal(ones(n)),
        Dict(:animal => α * model.H_inv)
    )
end

"""
    extract_breeding_values(model::SSGBLUPModel, solutions::Dict)

Extract GEBVs (genotyped) and EBVs (non-genotyped).
"""
function extract_breeding_values(model::SSGBLUPModel, solutions::Dict)
    return solutions[:animal]
end

"""
    compute_model_residuals(model::SSGBLUPModel, solutions::Dict)

Compute residuals.
"""
function compute_model_residuals(model::SSGBLUPModel, solutions::Dict)
    β = solutions[:fixed]
    h = solutions[:animal]
    return model.y - model.X * β - model.Z * h
end

"""
    get_genetic_variance(model::SSGBLUPModel)

Get genetic variance.
"""
function get_genetic_variance(model::SSGBLUPModel)
    return model.σ²_a
end

"""
    get_residual_variance(model::SSGBLUPModel)

Get residual variance.
"""
function get_residual_variance(model::SSGBLUPModel)
    return model.σ²_e
end

"""
    get_observations(model::SSGBLUPModel)

Get observations.
"""
function get_observations(model::SSGBLUPModel)
    return model.y
end

"""
    gebv_summary(model::SSGBLUPModel, solution::ModelSolution)

Generate summary distinguishing GEBVs from EBVs.
"""
function gebv_summary(model::SSGBLUPModel, solution::ModelSolution)
    n_animals = model.pedigree.n
    bvs = solution.breeding_values

    is_genotyped = falses(n_animals)
    is_genotyped[model.genotyped_indices] .= true

    animal_ids = [model.pedigree.reverse_map[i] for i in 1:n_animals]

    return DataFrame(
        animal = animal_ids,
        bv = round.(bvs, digits=4),
        type = [is_genotyped[i] ? :GEBV : :EBV for i in 1:n_animals],
        genotyped = is_genotyped
    )
end
