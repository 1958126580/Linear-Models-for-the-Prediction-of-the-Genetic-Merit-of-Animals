# =============================================================================
# Chapter 2: Genetic Covariance Between Relatives
# =============================================================================
#
# This example demonstrates the computation of relationship matrices and
# inbreeding coefficients from pedigree data.
#
# Reference: Mrode & Pocrnic (2024), Chapter 2
# =============================================================================

using GeneticMeritModels

println("=" ^ 70)
println("Chapter 2: Genetic Covariance Between Relatives")
println("=" ^ 70)

# -----------------------------------------------------------------------------
# Example 2.1: Computing the Numerator Relationship Matrix (A)
# -----------------------------------------------------------------------------

println("\n--- Example 2.1: Numerator Relationship Matrix ---\n")

# Pedigree from Example 2.1 in textbook
# Animal  Sire  Dam
#   1      -     -
#   2      -     -
#   3      1     2
#   4      1     -
#   5      4     3
#   6      5     2

animals = [1, 2, 3, 4, 5, 6]
sires   = [0, 0, 1, 1, 4, 5]
dams    = [0, 0, 2, 0, 3, 2]

ped = Pedigree(animals, sires, dams)

# Compute the A matrix using tabular method
println("Computing A matrix using tabular method...")
A = relationship_matrix(ped)

println("\nNumerator Relationship Matrix (A):")
println("Animal │ ", join(["   $i   " for i in 1:6]))
println("───────┼" * "─" ^ 50)
for i in 1:6
    row_str = join([" $(lpad(round(A[i,j], digits=4), 7)) " for j in 1:6])
    println("   $i   │$row_str")
end

# Key relationships to verify:
println("\nKey relationships:")
println("  a₁₁ = $(A[1,1]) (should be 1.0, self-relationship)")
println("  a₃₃ = $(round(A[3,3], digits=4)) (should be 1.0 for non-inbred)")
println("  a₅₅ = $(round(A[5,5], digits=4)) (> 1.0 indicates inbreeding)")
println("  a₁₃ = $(round(A[1,3], digits=4)) (should be 0.5, parent-offspring)")
println("  a₃₅ = $(round(A[3,5], digits=4)) (dam-offspring)")

# -----------------------------------------------------------------------------
# Example 2.2: Inbreeding Coefficients
# -----------------------------------------------------------------------------

println("\n--- Example 2.2: Inbreeding Coefficients ---\n")

# Inbreeding coefficient = (a_ii - 1) / 2 or directly from algorithm
F = inbreeding_coefficients(ped)

println("Inbreeding coefficients (Meuwissen & Luo algorithm):")
for i in 1:6
    println("  Animal $i: F = $(round(F[i], digits=4))")
end

# Verify: F_i = (a_ii - 1), where a_ii is diagonal of A
println("\nVerification from A matrix diagonals:")
for i in 1:6
    F_from_A = (A[i,i] - 1.0)
    println("  Animal $i: F = $(round(F_from_A, digits=4)) (from A diagonal)")
end

# -----------------------------------------------------------------------------
# Example 2.3: Computing A-inverse using Henderson's Rules
# -----------------------------------------------------------------------------

println("\n--- Example 2.3: A-inverse (Henderson's Rules) ---\n")

# Henderson's rules for computing A⁻¹ directly from pedigree
# Much more efficient than inverting A for large pedigrees
A_inv = inverse_relationship_matrix(ped)

println("A-inverse (Henderson's rules):")
A_inv_dense = Matrix(A_inv)  # Convert from sparse for display
println("Animal │ ", join(["   $i   " for i in 1:6]))
println("───────┼" * "─" ^ 50)
for i in 1:6
    row_str = join([" $(lpad(round(A_inv_dense[i,j], digits=3), 7)) " for j in 1:6])
    println("   $i   │$row_str")
end

# Verify A × A⁻¹ = I
println("\nVerification: A × A⁻¹ should equal I:")
I_approx = A * A_inv_dense
max_off_diag = maximum(abs.(I_approx - I))
println("  Maximum deviation from identity: $(round(max_off_diag, digits=10))")

# -----------------------------------------------------------------------------
# Example 2.4: Larger Pedigree with Multiple Generations
# -----------------------------------------------------------------------------

println("\n--- Example 2.4: Multi-generation Pedigree ---\n")

# Simulate a larger pedigree
println("Simulating pedigree with 4 founders, 3 generations, 5 offspring per gen...")
ped_large = simulate_pedigree(4, 3, 5)

println("Pedigree summary:")
println("  Total animals: $(length(ped_large))")
println("  Founders: $(sum([p.sire == 0 && p.dam == 0 for p in ped_large]))")

# Compute inbreeding
F_large = inbreeding_coefficients(ped_large)
println("\nInbreeding statistics:")
println("  Mean F: $(round(mean(F_large), digits=4))")
println("  Max F: $(round(maximum(F_large), digits=4))")
println("  Inbred animals: $(sum(F_large .> 0.0))")

# Demonstrate efficiency of A⁻¹ computation
println("\nComputing A⁻¹ for $(length(ped_large)) animals...")
@time A_inv_large = inverse_relationship_matrix(ped_large)
println("  Non-zeros in A⁻¹: $(nnz(A_inv_large))")
println("  Sparsity: $(round(100 * (1 - nnz(A_inv_large)/length(ped_large)^2), digits=1))%")

# -----------------------------------------------------------------------------
# Example 2.5: Dominance Relationship Matrix
# -----------------------------------------------------------------------------

println("\n--- Example 2.5: Dominance Relationship Matrix ---\n")

# Use the original pedigree for D matrix
D = dominance_relationship_matrix(ped)

println("Dominance Relationship Matrix (D):")
println("Animal │ ", join(["   $i   " for i in 1:6]))
println("───────┼" * "─" ^ 50)
for i in 1:6
    row_str = join([" $(lpad(round(D[i,j], digits=4), 7)) " for j in 1:6])
    println("   $i   │$row_str")
end

println("\nNote: D_ij represents the probability that two individuals")
println("share both alleles identical by descent at a locus.")

println("\n" * "=" ^ 70)
println("End of Chapter 2 Examples")
println("=" ^ 70)
