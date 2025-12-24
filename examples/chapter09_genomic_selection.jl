# =============================================================================
# Chapter 9: Genomic Selection and GBLUP
# =============================================================================
#
# This example demonstrates genomic prediction using marker data,
# including GBLUP, ssGBLUP, and SNP-BLUP.
#
# Reference: Mrode & Pocrnic (2024), Chapter 9
# =============================================================================

using GeneticMeritModels
using LinearAlgebra
using Printf
using Statistics

println("=" ^ 70)
println("Chapter 9: Genomic Selection")
println("=" ^ 70)

# -----------------------------------------------------------------------------
# Example 9.1: Computing the Genomic Relationship Matrix (G)
# -----------------------------------------------------------------------------

println("\n--- Example 9.1: Genomic Relationship Matrix (VanRaden Method) ---\n")

# Simulated genotype data: 8 animals, 10 SNPs
# Genotypes coded as 0, 1, 2 (count of reference allele)
M = [
    2 1 0 1 2 0 1 1 2 1;  # Animal 1
    1 2 1 0 1 1 2 0 1 2;  # Animal 2
    0 1 2 1 0 2 1 1 0 1;  # Animal 3
    1 1 1 1 1 1 1 1 1 1;  # Animal 4
    2 0 1 2 1 0 0 2 1 0;  # Animal 5
    1 1 0 1 2 1 1 0 2 1;  # Animal 6
    0 2 1 0 1 1 2 1 0 2;  # Animal 7
    1 1 1 1 1 1 1 1 1 1;  # Animal 8
]
M = Float64.(M)  # Convert to Float64

n_animals, n_snps = size(M)
println("Genotype data: $n_animals animals × $n_snps SNPs")

# Compute allele frequencies
p = vec(mean(M, dims=1)) / 2
println("\nAllele frequencies:")
for i in 1:n_snps
    @printf("  SNP %2d: p = %.3f\n", i, p[i])
end

# VanRaden Method 1: G = ZZ' / (2Σp(1-p))
println("\n--- VanRaden Method 1 ---")
G1 = grm_vanraden1(M)

println("\nGenomic Relationship Matrix (G):")
println("Animal │ ", join(["   $i   " for i in 1:n_animals]))
println("───────┼" * "─" ^ (8 * n_animals))
for i in 1:n_animals
    row_str = join([" $(lpad(round(G1[i,j], digits=3), 6)) " for j in 1:n_animals])
    println("   $i   │$row_str")
end

println("\nG matrix properties:")
println("  Mean diagonal: $(round(mean(diag(G1)), digits=4))")
println("  Range diagonal: $(round(minimum(diag(G1)), digits=4)) to $(round(maximum(diag(G1)), digits=4))")
println("  Mean off-diagonal: $(round(mean(G1 - Diagonal(diag(G1))), digits=4))")

# VanRaden Method 2
println("\n--- VanRaden Method 2 ---")
G2 = grm_vanraden2(M)
println("Max difference from Method 1: $(round(maximum(abs.(G1 - G2)), digits=6))")

# -----------------------------------------------------------------------------
# Example 9.2: GBLUP
# -----------------------------------------------------------------------------

println("\n--- Example 9.2: GBLUP (Genomic BLUP) ---\n")

# Phenotype data (some animals have records)
# Animals with records: 1, 2, 3, 4, 5 (first 5)
y = [105.0, 98.0, 112.0, 100.0, 95.0]

# Simple fixed effect (overall mean)
X = ones(5, 1)

# Incidence matrix (links records to animals)
Z = zeros(5, n_animals)
for i in 1:5
    Z[i, i] = 1.0
end

# Variance components
σ²_g = 30.0   # Genomic variance
σ²_e = 70.0   # Residual variance
λ = σ²_e / σ²_g

println("Model: y = Xμ + Zu + e")
println("  var(u) = Gσ²_g")
println("  σ²_g = $σ²_g, σ²_e = $σ²_e")
println("  Heritability h² = $(round(σ²_g/(σ²_g+σ²_e), digits=3))")

# Solve GBLUP
model = GBLUPModel(y, X, Z, G1, σ²_g=σ²_g, σ²_e=σ²_e)
solution = solve(model)

println("\nResults:")
@printf("  Mean (μ): %.4f\n", solution.fixed_effects[1])

println("\nGenomic Estimated Breeding Values (GEBVs):")
println("Animal │  GEBV   │ Has Record")
println("───────┼─────────┼───────────")
for i in 1:n_animals
    has_rec = i <= 5 ? "Yes" : "No"
    @printf("   %d   │ %7.4f │    %s\n", i, solution.breeding_values[i], has_rec)
end

# Rank by GEBV
ranks = sortperm(solution.breeding_values, rev=true)
println("\nRanking by GEBV:")
for (r, animal) in enumerate(ranks)
    @printf("  Rank %d: Animal %d (GEBV = %.4f)\n", r, animal, solution.breeding_values[animal])
end

# -----------------------------------------------------------------------------
# Example 9.3: Single-Step GBLUP (ssGBLUP)
# -----------------------------------------------------------------------------

println("\n--- Example 9.3: Single-Step GBLUP (ssGBLUP) ---\n")

# Create pedigree for non-genotyped animals
# Assume animals 1-4 are founders, 5-8 are progeny
animals = [1, 2, 3, 4, 5, 6, 7, 8]
sires   = [0, 0, 0, 0, 1, 2, 3, 4]
dams    = [0, 0, 0, 0, 2, 3, 4, 1]
ped = Pedigree(animals, sires, dams)

# Only animals 5-8 are genotyped
genotyped_ids = [5, 6, 7, 8]
M_geno = M[5:8, :]  # Genotypes for genotyped animals only

println("Pedigree: $(length(ped)) animals")
println("Genotyped animals: $genotyped_ids")

# Extended phenotypes (include all animals with records)
y_ss = [105.0, 98.0, 112.0, 100.0, 95.0, 108.0]  # Animals 1,2,3,4,5,6
X_ss = ones(6, 1)
Z_ss = zeros(6, n_animals)
for i in 1:6
    Z_ss[i, i] = 1.0
end

# Build H matrix for ssGBLUP
println("\nComputing H matrix...")

# A matrix for all animals
A = relationship_matrix(ped)
A_inv = inverse_relationship_matrix(ped)

# G matrix for genotyped animals
G_geno = grm_vanraden1(M_geno)

# H inverse construction:
# H⁻¹ = A⁻¹ + [0  0; 0  G⁻¹ - A₂₂⁻¹]
n1 = length(ped) - length(genotyped_ids)  # Non-genotyped
n2 = length(genotyped_ids)                 # Genotyped

# Extract A22 (genotyped animals)
idx2 = genotyped_ids
A22 = A[idx2, idx2]

# Blend G with A22 for positive definiteness
ω = 0.05  # Blending weight
G_blend = (1 - ω) * G_geno + ω * A22

println("A₂₂ (for genotyped animals):")
for i in 1:n2
    println("  ", round.(A22[i, :], digits=3))
end

println("\nG (blended):")
for i in 1:n2
    println("  ", round.(G_blend[i, :], digits=3))
end

# Solve ssGBLUP
println("\nSolving ssGBLUP...")
model_ss = SSGBLUPModel(y_ss, X_ss, Z_ss, ped, M_geno, genotyped_ids,
                         σ²_a=σ²_g, σ²_e=σ²_e)
sol_ss = solve(model_ss)

println("\nssGBLUP Results:")
@printf("  Mean (μ): %.4f\n", sol_ss.fixed_effects[1])

println("\nBreeding Values (combining pedigree and genomic info):")
println("Animal │  EBV    │ Genotyped │ Has Record")
println("───────┼─────────┼───────────┼───────────")
for i in 1:n_animals
    geno = i in genotyped_ids ? "Yes" : "No"
    has_rec = i <= 6 ? "Yes" : "No"
    @printf("   %d   │ %7.4f │    %s    │    %s\n",
            i, sol_ss.breeding_values[i], geno, has_rec)
end

# -----------------------------------------------------------------------------
# Example 9.4: SNP-BLUP
# -----------------------------------------------------------------------------

println("\n--- Example 9.4: SNP-BLUP ---\n")

# SNP-BLUP model: y = 1μ + Mg + e
# var(g) = Iσ²_g where σ²_g ≈ σ²_a / m

# Use all genotyped animals with records
y_snp = [95.0, 108.0, 102.0, 99.0]  # Animals 5,6,7,8
M_snp = M[5:8, :]
X_snp = ones(4, 1)

# SNP variance
σ²_snp = σ²_g / n_snps

println("Model: y = 1μ + Mg + e")
println("  Number of SNPs: $n_snps")
println("  σ²_snp per SNP: $(round(σ²_snp, digits=4))")

# Solve SNP-BLUP
model_snp = SNPBLUPModel(y_snp, X_snp, M_snp, σ²_a=σ²_g, σ²_e=σ²_e)
sol_snp = solve(model_snp)

@printf("\nMean (μ): %.4f\n", sol_snp.fixed_effects[1])

println("\nSNP Effects:")
println("SNP │ Effect   │ |Effect|")
println("────┼──────────┼─────────")
for j in 1:n_snps
    @printf(" %2d │ %8.5f │ %.5f\n", j, sol_snp.snp_effects[j], abs(sol_snp.snp_effects[j]))
end

# Rank SNPs by absolute effect
snp_ranks = sortperm(abs.(sol_snp.snp_effects), rev=true)
println("\nTop 5 SNPs by absolute effect:")
for r in 1:5
    j = snp_ranks[r]
    @printf("  SNP %2d: effect = %8.5f\n", j, sol_snp.snp_effects[j])
end

# Compute GEBV from SNP effects
gebv_snp = M_snp * sol_snp.snp_effects

println("\nGEBV from SNP effects (M × g):")
for i in 1:4
    @printf("  Animal %d: GEBV = %.4f\n", i + 4, gebv_snp[i])
end

# -----------------------------------------------------------------------------
# Example 9.5: Cross-validation for Genomic Prediction
# -----------------------------------------------------------------------------

println("\n--- Example 9.5: Prediction Accuracy ---\n")

# Leave-one-out cross-validation
n_cv = length(y_snp)
predictions = zeros(n_cv)
actuals = copy(y_snp)

for i in 1:n_cv
    # Training set (all except i)
    train_idx = setdiff(1:n_cv, i)

    y_train = y_snp[train_idx]
    M_train = M_snp[train_idx, :]
    X_train = ones(length(train_idx), 1)

    # Fit model
    model_cv = SNPBLUPModel(y_train, X_train, M_train, σ²_a=σ²_g, σ²_e=σ²_e)
    sol_cv = solve(model_cv)

    # Predict for validation animal
    predictions[i] = sol_cv.fixed_effects[1] + dot(M_snp[i, :], sol_cv.snp_effects)
end

# Compute accuracy metrics
cor_pred = cor(predictions, actuals)
mse = mean((predictions .- actuals).^2)
bias = mean(predictions .- actuals)

println("Leave-one-out cross-validation results:")
println("Animal │ Actual │ Predicted │ Residual")
println("───────┼────────┼───────────┼─────────")
for i in 1:n_cv
    @printf("   %d   │ %6.2f │   %6.2f  │  %6.2f\n",
            i + 4, actuals[i], predictions[i], actuals[i] - predictions[i])
end

@printf("\nPrediction accuracy (correlation): %.4f\n", cor_pred)
@printf("Mean squared error: %.4f\n", mse)
@printf("Bias: %.4f\n", bias)

println("\n" * "=" ^ 70)
println("End of Chapter 9 Examples")
println("=" ^ 70)
