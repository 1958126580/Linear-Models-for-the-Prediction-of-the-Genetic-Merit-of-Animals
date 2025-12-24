# =============================================================================
# SNP-BLUP and Ridge Regression BLUP
# =============================================================================
#
# This file implements SNP-BLUP (also known as RR-BLUP or Ridge Regression
# BLUP) which estimates individual SNP effects rather than genomic breeding
# values directly.
#
# Key features:
# - Estimates effects for each SNP marker
# - Can predict GEBVs for new animals with genotypes
# - Equivalent to GBLUP for prediction (under certain conditions)
# - Useful for understanding genetic architecture
#
# Reference: Mrode & Pocrnic (2024), Chapter 10
#            Meuwissen et al. (2001), "Prediction of total genetic value"
#            Habier et al. (2011), "Extension of the Bayesian alphabet"
# =============================================================================

"""
    SNPEffect

Container for estimated SNP effects.

# Fields
- `snp_id`: SNP identifier
- `effect::Float64`: Estimated effect size
- `se::Float64`: Standard error (if computed)
- `pvalue::Float64`: P-value (if computed)
"""
struct SNPEffect
    snp_id::Any
    effect::Float64
    se::Float64
    pvalue::Float64
end

"""
    SNPBLUPModel

SNP-BLUP (Ridge Regression BLUP) model.

# Model
    y = Xβ + Mg + e

where:
- y: Phenotypes (n × 1)
- X: Fixed effects design matrix (n × p)
- β: Fixed effects (p × 1)
- M: Centered genotype matrix (n × m)
- g: SNP effects (m × 1)
- e: Residuals (n × 1)

# Distributional Assumptions
    g ~ N(0, Iσ²_g)   where σ²_g = σ²_a / m
    e ~ N(0, Iσ²_e)

# Relationship to GBLUP
SNP-BLUP and GBLUP are equivalent in that:
    GEBV = Mg

The SNP-BLUP approach has computational advantages when n > m
(more animals than markers).

# Fields
- `y::Vector{Float64}`: Phenotypes
- `X::Matrix{Float64}`: Fixed effects design matrix
- `M::Matrix{Float64}`: Centered genotype matrix
- `genotypes::GenotypeMatrix`: Original genotype data
- `σ²_a::Float64`: Total additive genetic variance
- `σ²_e::Float64`: Residual variance
- `σ²_g::Float64`: Per-SNP variance (= σ²_a / m)

# Example
```julia
geno = GenotypeMatrix(genotype_data, animals, snps)
geno_centered = center_genotypes(geno)

model = SNPBLUPModel(
    y = phenotypes,
    X = fixed_effects_matrix,
    genotypes = geno_centered,
    σ²_a = 20.0,
    σ²_e = 80.0
)

solution = solve(model)
snp_effects = solution.random_effects[:snp]
```

# Reference
Mrode & Pocrnic (2024), Chapter 10
Meuwissen et al. (2001)
"""
mutable struct SNPBLUPModel <: AbstractGeneticModel
    y::Vector{Float64}
    X::Matrix{Float64}
    M::Matrix{Float64}
    genotypes::GenotypeMatrix
    σ²_a::Float64
    σ²_e::Float64
    σ²_g::Float64
    variance_components::VarianceComponents
end

"""
    SNPBLUPModel(; y, X, genotypes, σ²_a, σ²_e)

Construct a SNP-BLUP model.

# Arguments
- `y::Vector`: Phenotypes
- `X::Matrix`: Fixed effects design matrix
- `genotypes::GenotypeMatrix`: Genotype data (should be centered)
- `σ²_a::Float64`: Total additive genetic variance
- `σ²_e::Float64`: Residual variance
"""
function SNPBLUPModel(; y::Vector, X::Matrix, genotypes::GenotypeMatrix,
                      σ²_a::Float64, σ²_e::Float64)
    n = length(y)
    m = size(genotypes.M, 2)

    @assert size(X, 1) == n "X must have $n rows"
    @assert size(genotypes.M, 1) == n "Genotype matrix must have $n rows"

    # Center genotypes if not already
    if !genotypes.centered
        genotypes = center_genotypes(genotypes)
    end

    # Per-SNP variance
    σ²_g = σ²_a / m

    vc = VarianceComponents(σ²_a=σ²_a, σ²_e=σ²_e)

    return SNPBLUPModel(
        Float64.(y),
        Float64.(X),
        genotypes.M,
        genotypes,
        σ²_a,
        σ²_e,
        σ²_g,
        vc
    )
end

"""
    setup_mme(model::SNPBLUPModel)

Construct MME for SNP-BLUP.

# MME Structure
    | X'X    X'M      | | β̂ |   | X'y |
    | M'X  M'M + λI   | | ĝ | = | M'y |

where λ = σ²_e / σ²_g = mσ²_e / σ²_a
"""
function setup_mme(model::SNPBLUPModel)
    X = model.X
    M = model.M
    y = model.y

    n = length(y)
    p = size(X, 2)
    m = size(M, 2)

    # Shrinkage parameter
    λ = model.σ²_e / model.σ²_g

    # Build coefficient matrix
    total_size = p + m
    C = zeros(total_size, total_size)

    C[1:p, 1:p] = X' * X
    C[1:p, (p+1):end] = X' * M
    C[(p+1):end, 1:p] = M' * X
    C[(p+1):end, (p+1):end] = M' * M + λ * I(m)

    # RHS
    r = zeros(total_size)
    r[1:p] = X' * y
    r[(p+1):end] = M' * y

    effect_ranges = Dict(
        :fixed => 1:p,
        :snp => (p+1):(p+m)
    )

    return MMESystem(
        sparse(C),
        r,
        p,
        Dict(:snp => m),
        [:fixed, :snp],
        effect_ranges,
        Diagonal(ones(n)),
        Dict(:snp => λ * I(m))
    )
end

"""
    extract_breeding_values(model::SNPBLUPModel, solutions::Dict)

Compute GEBVs from SNP effects: GEBV = Mg
"""
function extract_breeding_values(model::SNPBLUPModel, solutions::Dict)
    g = solutions[:snp]
    return model.M * g
end

"""
    compute_model_residuals(model::SNPBLUPModel, solutions::Dict)

Compute residuals: e = y - Xβ̂ - Mĝ
"""
function compute_model_residuals(model::SNPBLUPModel, solutions::Dict)
    β = solutions[:fixed]
    g = solutions[:snp]
    return model.y - model.X * β - model.M * g
end

"""
    get_genetic_variance(model::SNPBLUPModel)

Get total genetic variance.
"""
function get_genetic_variance(model::SNPBLUPModel)
    return model.σ²_a
end

"""
    get_residual_variance(model::SNPBLUPModel)

Get residual variance.
"""
function get_residual_variance(model::SNPBLUPModel)
    return model.σ²_e
end

"""
    get_observations(model::SNPBLUPModel)

Get observations.
"""
function get_observations(model::SNPBLUPModel)
    return model.y
end

# =============================================================================
# SNP-BLUP Specific Functions
# =============================================================================

"""
    snp_blup(y::Vector, M::Matrix; λ::Float64=1.0)

Simple SNP-BLUP estimation without fixed effects.

Solves: (M'M + λI)ĝ = M'y

# Arguments
- `y::Vector`: Phenotypes
- `M::Matrix`: Centered genotype matrix
- `λ::Float64`: Ridge parameter

# Returns
- `Vector{Float64}`: Estimated SNP effects
"""
function snp_blup(y::Vector, M::Matrix; λ::Float64=1.0)
    m = size(M, 2)
    C = M' * M + λ * I(m)
    r = M' * y
    return C \ r
end

"""
    estimate_snp_effects(model::SNPBLUPModel, solution::ModelSolution)

Extract SNP effects with summary statistics.

# Returns
- `Vector{SNPEffect}`: SNP effects with IDs and statistics
"""
function estimate_snp_effects(model::SNPBLUPModel, solution::ModelSolution)
    g = solution.random_effects[:snp]
    snp_ids = model.genotypes.snp_ids
    m = length(g)

    effects = SNPEffect[]
    for i in 1:m
        push!(effects, SNPEffect(
            snp_ids[i],
            g[i],
            NaN,  # SE not computed by default
            NaN   # P-value not computed by default
        ))
    end

    return effects
end

"""
    predict_gebv(model::SNPBLUPModel, solution::ModelSolution, new_genotypes::Matrix)

Predict GEBVs for new animals using estimated SNP effects.

# Arguments
- `model::SNPBLUPModel`: Fitted model
- `solution::ModelSolution`: Model solution with SNP effects
- `new_genotypes::Matrix`: Centered genotype matrix for new animals

# Returns
- `Vector{Float64}`: Predicted GEBVs
"""
function predict_gebv(model::SNPBLUPModel, solution::ModelSolution, new_genotypes::Matrix)
    g = solution.random_effects[:snp]

    @assert size(new_genotypes, 2) == length(g) "New genotypes must have same number of SNPs"

    return new_genotypes * g
end

"""
    snp_variance_explained(model::SNPBLUPModel, solution::ModelSolution)

Compute variance explained by each SNP.

# Formula
For SNP j:
    Var_j = 2pⱼ(1-pⱼ)ĝⱼ²

# Returns
- `Vector{Float64}`: Variance explained by each SNP
"""
function snp_variance_explained(model::SNPBLUPModel, solution::ModelSolution)
    g = solution.random_effects[:snp]
    p = model.genotypes.allele_frequencies

    # Variance explained by each SNP
    var_explained = 2 .* p .* (1 .- p) .* g.^2

    return var_explained
end

"""
    top_snps(model::SNPBLUPModel, solution::ModelSolution, n::Int=10)

Get top n SNPs by absolute effect size.

# Returns
- `DataFrame`: SNP ID, effect, variance explained, rank
"""
function top_snps(model::SNPBLUPModel, solution::ModelSolution, n::Int=10)
    g = solution.random_effects[:snp]
    snp_ids = model.genotypes.snp_ids
    var_exp = snp_variance_explained(model, solution)

    m = length(g)

    # Sort by absolute effect
    order = sortperm(abs.(g), rev=true)

    df = DataFrame(
        snp_id = snp_ids[order[1:min(n, m)]],
        effect = round.(g[order[1:min(n, m)]], digits=6),
        var_explained = round.(var_exp[order[1:min(n, m)]], digits=6),
        rank = 1:min(n, m)
    )

    return df
end

"""
    genomic_prediction_accuracy(model::SNPBLUPModel, solution::ModelSolution,
                                validation_y::Vector, validation_geno::Matrix)

Compute prediction accuracy on validation set.

# Returns
- `NamedTuple`: correlation, MSE, MAE
"""
function genomic_prediction_accuracy(model::SNPBLUPModel, solution::ModelSolution,
                                     validation_y::Vector, validation_geno::Matrix)
    # Predict GEBVs for validation animals
    pred_gebv = predict_gebv(model, solution, validation_geno)

    # Compute accuracy metrics
    corr = cor(pred_gebv, validation_y)
    mse = mean((pred_gebv .- validation_y).^2)
    mae = mean(abs.(pred_gebv .- validation_y))

    return (
        correlation = round(corr, digits=4),
        mse = round(mse, digits=4),
        mae = round(mae, digits=4)
    )
end

"""
    snp_effect_summary(model::SNPBLUPModel, solution::ModelSolution)

Generate comprehensive summary of SNP effects.
"""
function snp_effect_summary(model::SNPBLUPModel, solution::ModelSolution)
    g = solution.random_effects[:snp]
    var_exp = snp_variance_explained(model, solution)
    total_var = sum(var_exp)

    return (
        n_snps = length(g),
        mean_effect = round(mean(g), digits=6),
        std_effect = round(std(g), digits=6),
        min_effect = round(minimum(g), digits=6),
        max_effect = round(maximum(g), digits=6),
        total_var_explained = round(total_var, digits=4),
        max_snp_var = round(maximum(var_exp), digits=4)
    )
end
