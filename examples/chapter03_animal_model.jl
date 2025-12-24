# =============================================================================
# Chapter 3: Best Linear Unbiased Prediction - Animal Model
# =============================================================================
#
# This example demonstrates the Animal Model BLUP for predicting breeding
# values from phenotypic records and pedigree information.
#
# Reference: Mrode & Pocrnic (2024), Chapter 3
# =============================================================================

using GeneticMeritModels
using LinearAlgebra
using Printf

println("=" ^ 70)
println("Chapter 3: BLUP - The Animal Model")
println("=" ^ 70)

# -----------------------------------------------------------------------------
# Example 3.1: Univariate Animal Model
# -----------------------------------------------------------------------------

println("\n--- Example 3.1: Univariate Animal Model for Weaning Weight ---\n")

# Pedigree from Example 3.1
# Animal  Sire  Dam
#   1      -     -    (sire, no record)
#   2      -     -    (dam, no record)
#   3      -     -    (sire, no record)
#   4      1     2    (has record)
#   5      3     2    (has record)
#   6      1     2    (has record)
#   7      4     5    (has record)
#   8      3     6    (has record)

animals = [1, 2, 3, 4, 5, 6, 7, 8]
sires   = [0, 0, 0, 1, 3, 1, 4, 3]
dams    = [0, 0, 0, 2, 2, 2, 5, 6]

ped = Pedigree(animals, sires, dams)

# Pre-weaning gain (kg)
# Animals with records: 4, 5, 6, 7, 8
y = [4.5, 2.9, 3.9, 3.5, 5.0]

# Fixed effects: Sex (1 = male, 2 = female)
# Animal 4: sex 1, Animal 5: sex 2, Animal 6: sex 2, Animal 7: sex 1, Animal 8: sex 2
X = [1 0;   # Animal 4 - Male
     0 1;   # Animal 5 - Female
     0 1;   # Animal 6 - Female
     1 0;   # Animal 7 - Male
     0 1]   # Animal 8 - Female

# Incidence matrix Z linking records to animals
Z = zeros(5, 8)
Z[1, 4] = 1.0
Z[2, 5] = 1.0
Z[3, 6] = 1.0
Z[4, 7] = 1.0
Z[5, 8] = 1.0

# Variance components (from prior analysis or literature)
σ²_a = 20.0   # Additive genetic variance
σ²_e = 40.0   # Residual variance

println("Data summary:")
println("  Number of animals in pedigree: $(length(ped))")
println("  Number of records: $(length(y))")
println("  Heritability h² = σ²_a/(σ²_a+σ²_e) = $(σ²_a/(σ²_a+σ²_e))")
println("  Variance ratio α = σ²_e/σ²_a = $(σ²_e/σ²_a)")

# Create and solve model
println("\nSolving Mixed Model Equations...")
model = AnimalModel(y, X, Z, ped, σ²_a=σ²_a, σ²_e=σ²_e)
solution = solve(model)

# Display results
println("\n--- Results ---\n")
println("Fixed Effects (Sex):")
@printf("  Sex 1 (Male):   %.4f\n", solution.fixed_effects[1])
@printf("  Sex 2 (Female): %.4f\n", solution.fixed_effects[2])

println("\nBreeding Values:")
println("Animal │  Sire │   Dam │   EBV   │ Status")
println("───────┼───────┼───────┼─────────┼────────")
for i in 1:8
    sire_str = animals[i] <= 3 ? "   -" : " $(lpad(sires[i], 3))"
    dam_str = animals[i] <= 3 ? "   -" : " $(lpad(dams[i], 3))"
    status = i >= 4 ? "has record" : "no record"
    @printf("   %d   │%s  │%s  │ %7.4f │ %s\n",
            i, sire_str, dam_str, solution.breeding_values[i], status)
end

# Demonstrate parent average calculation for animals without records
println("\nParent Average Verification:")
println("For animals without records, EBV ≈ 0.5 × (EBV_sire + EBV_dam)")
for i in 1:3
    @printf("  Animal %d (founder): EBV = %.4f (no parent info)\n",
            i, solution.breeding_values[i])
end

# -----------------------------------------------------------------------------
# Example 3.2: Reliability of EBVs
# -----------------------------------------------------------------------------

println("\n--- Example 3.2: Computing Reliability ---\n")

# Reliability = 1 - PEV/σ²_a
# PEV = diagonal elements of (C⁻¹)_uu

# Get the MME system
mme = setup_mme(model)

# Solve for C inverse (for small systems)
C = Matrix(mme.C)
C_inv = inv(C)

# Extract PEV (prediction error variance) for random effects
p = mme.n_fixed
n = length(ped)
PEV = diag(C_inv)[(p+1):(p+n)] .* σ²_e

# Reliability
reliability = 1.0 .- PEV ./ σ²_a

println("Animal │   EBV   │   PEV   │ Reliability")
println("───────┼─────────┼─────────┼────────────")
for i in 1:8
    @printf("   %d   │ %7.4f │ %7.4f │   %.4f\n",
            i, solution.breeding_values[i], PEV[i], reliability[i])
end

println("\nNote: Animals with own records have higher reliability.")
println("Founders have lower reliability (rely on offspring info).")

# -----------------------------------------------------------------------------
# Example 3.3: Ranking Animals
# -----------------------------------------------------------------------------

println("\n--- Example 3.3: Ranking Animals for Selection ---\n")

# Rank animals by EBV
ranks = sortperm(solution.breeding_values, rev=true)

println("Animals ranked by EBV (highest to lowest):")
println("Rank │ Animal │   EBV   │ Reliability")
println("─────┼────────┼─────────┼────────────")
for (rank, animal) in enumerate(ranks)
    @printf("  %d  │   %d    │ %7.4f │   %.4f\n",
            rank, animal, solution.breeding_values[animal], reliability[animal])
end

# Selection differential
top_n = 3
selected = ranks[1:top_n]
selection_mean = mean(solution.breeding_values[selected])
population_mean = mean(solution.breeding_values)

println("\nSelection scenario: Select top $top_n animals")
println("  Selected animals: $(selected)")
println("  Mean EBV of selected: $(round(selection_mean, digits=4))")
println("  Population mean EBV: $(round(population_mean, digits=4))")
println("  Selection differential: $(round(selection_mean - population_mean, digits=4))")

# -----------------------------------------------------------------------------
# Example 3.4: Genetic Trend
# -----------------------------------------------------------------------------

println("\n--- Example 3.4: Genetic Trend Across Generations ---\n")

# Assign animals to generations
generations = [1, 1, 1, 2, 2, 2, 3, 3]

println("Generation │ Animals │ Mean EBV")
println("───────────┼─────────┼─────────")
for gen in 1:3
    gen_animals = findall(generations .== gen)
    mean_ebv = mean(solution.breeding_values[gen_animals])
    @printf("    %d      │  %s  │  %.4f\n",
            gen, join(gen_animals, ","), mean_ebv)
end

println("\n" * "=" ^ 70)
println("End of Chapter 3 Examples")
println("=" ^ 70)
