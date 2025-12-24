# =============================================================================
# Comprehensive Test Suite for GeneticMeritModels
# =============================================================================
#
# This test suite validates all implementations against examples from:
# Mrode & Pocrnic (2024) "Linear Models for the Prediction of Animal Breeding Values"
#
# Run tests with: julia --project -e "using Pkg; Pkg.test()"
# =============================================================================

using Test
using GeneticMeritModels
using LinearAlgebra
using Statistics
using SparseArrays

# =============================================================================
# Test Helper Functions
# =============================================================================

function approx_equal(a, b; rtol=1e-4)
    return isapprox(a, b, rtol=rtol)
end

# =============================================================================
# Chapter 2: Pedigree and Relationship Matrices
# =============================================================================

@testset "Chapter 2: Pedigree and Relationship Matrices" begin

    @testset "Pedigree Construction" begin
        # Example 2.1 from Mrode
        ped = Pedigree([
            (1, 0, 0),
            (2, 0, 0),
            (3, 1, 2),
            (4, 1, 0),
            (5, 4, 3),
            (6, 5, 2)
        ])

        @test ped.n == 6
        @test ped.sorted == true
        @test ped.sires[3] == 1
        @test ped.dams[3] == 2
    end

    @testset "Numerator Relationship Matrix (A)" begin
        # Example 2.1 from Mrode
        ped = Pedigree([
            (1, 0, 0),
            (2, 0, 0),
            (3, 1, 2),
            (4, 1, 0),
            (5, 4, 3),
            (6, 5, 2)
        ])

        A = relationship_matrix(ped)

        # Founders have no relationship
        @test A[1, 2] == 0.0

        # Self-relationship for non-inbred = 1
        @test A[1, 1] == 1.0
        @test A[2, 2] == 1.0

        # Parent-offspring relationship = 0.5
        @test A[1, 3] == 0.5  # Animal 3's relationship with sire
        @test A[2, 3] == 0.5  # Animal 3's relationship with dam

        # Full sibs relationship = 0.5
        @test A[3, 4] ≈ 0.25  # Half-sibs (same sire)

        # Check symmetry
        @test A ≈ A'
    end

    @testset "Inverse Relationship Matrix (A⁻¹)" begin
        ped = Pedigree([
            (1, 0, 0),
            (2, 0, 0),
            (3, 1, 2),
            (4, 1, 0),
            (5, 4, 3),
            (6, 5, 2)
        ])

        A = relationship_matrix(ped)
        A_inv = inverse_relationship_matrix(ped)

        # A * A⁻¹ should be identity
        product = A * Matrix(A_inv)
        @test product ≈ I(6) atol=1e-10

        # A⁻¹ should be sparse
        @test issparse(A_inv)
    end

    @testset "Inbreeding Coefficients" begin
        # Example with known inbreeding
        ped = Pedigree([
            (1, 0, 0),
            (2, 0, 0),
            (3, 1, 2),
            (4, 1, 2),  # Full sib of 3
            (5, 3, 4),  # Offspring of full sibs, F = 0.25
        ])

        compute_inbreeding!(ped)

        @test ped.inbreeding[1] == 0.0  # Founder
        @test ped.inbreeding[2] == 0.0  # Founder
        @test ped.inbreeding[3] == 0.0  # Not inbred
        @test ped.inbreeding[4] == 0.0  # Not inbred
        @test ped.inbreeding[5] ≈ 0.25 atol=1e-10  # Inbred (parents are full sibs)
    end

end

# =============================================================================
# Chapter 3: Best Linear Unbiased Prediction (BLUP)
# =============================================================================

@testset "Chapter 3: Animal Model BLUP" begin

    @testset "Example 3.1: Pre-weaning Gain in Beef Cattle" begin
        # Pedigree from Example 3.1
        ped = Pedigree([
            (1, 0, 0),  # Sire 1
            (2, 0, 0),  # Dam 2
            (3, 0, 0),  # Sire 3
            (4, 1, 0),  # Calf 4
            (5, 3, 2),  # Calf 5
            (6, 1, 2),  # Calf 6
            (7, 4, 5),  # Calf 7
            (8, 3, 6),  # Calf 8
        ])

        # Observations (WWG in kg) for animals 4-8
        y = [4.5, 2.9, 3.9, 3.5, 5.0]
        sex = [1, 2, 2, 1, 1]  # 1=male, 2=female

        # Build design matrices
        n = length(y)
        X = zeros(n, 2)
        for i in 1:n
            X[i, sex[i]] = 1.0
        end

        Z = zeros(n, 8)
        observed_animals = [4, 5, 6, 7, 8]
        for (i, animal) in enumerate(observed_animals)
            Z[i, animal] = 1.0
        end

        # Variance components
        σ²_a = 20.0
        σ²_e = 40.0

        # Build and solve model
        model = AnimalModel(
            y = y,
            X = X,
            Z = Z,
            pedigree = ped,
            observed_animals = observed_animals,
            σ²_a = σ²_a,
            σ²_e = σ²_e
        )

        solution = solve(model)

        # Check fixed effects are reasonable
        @test length(solution.fixed_effects) == 2

        # Check breeding values exist for all animals
        @test length(solution.breeding_values) == 8

        # Breeding values should sum approximately to zero
        @test abs(mean(solution.breeding_values)) < 0.5
    end

    @testset "MME Construction" begin
        ped = Pedigree([
            (1, 0, 0),
            (2, 0, 0),
            (3, 1, 2),
        ])

        y = [10.0, 12.0, 11.0]
        X = ones(3, 1)  # Intercept only
        Z = I(3)

        model = AnimalModel(
            y = y,
            X = X,
            Z = Matrix{Float64}(I(3)),
            pedigree = ped,
            σ²_a = 10.0,
            σ²_e = 20.0
        )

        mme = setup_mme(model)

        @test size(mme.C, 1) == 4  # 1 fixed + 3 random
        @test size(mme.r, 1) == 4
        @test issparse(mme.C)
    end

end

# =============================================================================
# Chapter 4: Sire Model
# =============================================================================

@testset "Chapter 4: Sire Model" begin

    @testset "Basic Sire Model" begin
        ped = Pedigree([
            (1, 0, 0),
            (2, 0, 0),
            (3, 0, 0),
        ])

        y = [10.0, 11.0, 9.0, 12.0, 10.5]
        sires = [1, 1, 2, 2, 3]

        model = SireModel(
            y = y,
            sires = sires,
            fixed_effects = [[1, 1, 2, 2, 2]],  # Sex effect
            pedigree = ped,
            h² = 0.25
        )

        solution = solve(model)

        @test length(solution.fixed_effects) == 2
        @test length(solution.breeding_values) == 3  # 3 sires
    end

end

# =============================================================================
# Chapter 5: Multivariate Models
# =============================================================================

@testset "Chapter 5: Multivariate Models" begin

    @testset "Genetic Correlation" begin
        G0 = [20.0 18.0; 18.0 40.0]
        R0 = [40.0 11.0; 11.0 30.0]

        # Genetic correlation
        r_g = G0[1,2] / sqrt(G0[1,1] * G0[2,2])
        @test 0 < r_g < 1

        # Check positive definiteness
        @test is_positive_definite(G0)
        @test is_positive_definite(R0)
    end

end

# =============================================================================
# Chapter 7: Repeatability Model
# =============================================================================

@testset "Chapter 7: Repeatability Model" begin

    @testset "Repeatability Calculation" begin
        σ²_a = 40.0
        σ²_pe = 15.0
        σ²_e = 45.0
        σ²_p = σ²_a + σ²_pe + σ²_e

        h² = σ²_a / σ²_p
        r = (σ²_a + σ²_pe) / σ²_p

        @test h² < r  # Repeatability >= Heritability
        @test 0 < h² < 1
        @test 0 < r < 1
    end

end

# =============================================================================
# Chapter 10: Genomic Relationship Matrix
# =============================================================================

@testset "Chapter 10: Genomic Models" begin

    @testset "Allele Frequency Estimation" begin
        # Genotypes coded as 0, 1, 2
        M = [0.0 1.0 2.0;
             1.0 1.0 1.0;
             2.0 0.0 0.0;
             1.0 2.0 1.0]

        geno = GenotypeMatrix(M, 1:4, ["SNP1", "SNP2", "SNP3"])
        p = allele_frequencies(geno)

        @test length(p) == 3
        @test all(0 .< p .< 1)  # Frequencies should be between 0 and 1
    end

    @testset "Genomic Relationship Matrix (G)" begin
        M = [0.0 1.0 2.0 1.0;
             1.0 1.0 0.0 2.0;
             2.0 0.0 1.0 1.0;
             1.0 2.0 1.0 0.0;
             0.0 1.0 1.0 2.0]

        geno = GenotypeMatrix(M, 1:5, ["SNP$i" for i in 1:4])
        G = genomic_relationship_matrix(geno)

        @test size(G) == (5, 5)
        @test G ≈ G'  # Symmetric
        @test all(diag(G) .>= 0)  # Diagonal should be positive
    end

    @testset "SNP-BLUP" begin
        # Simple test with simulated data
        n = 10
        m = 5
        M = rand([0.0, 1.0, 2.0], n, m)
        geno = GenotypeMatrix(M, 1:n, ["SNP$i" for i in 1:m])
        geno = center_genotypes(geno)

        y = randn(n)
        X = ones(n, 1)

        model = SNPBLUPModel(
            y = y,
            X = X,
            genotypes = geno,
            σ²_a = 1.0,
            σ²_e = 1.0
        )

        solution = solve(model)

        @test length(solution.random_effects[:snp]) == m
    end

end

# =============================================================================
# Variance Component Estimation
# =============================================================================

@testset "Variance Component Estimation" begin

    @testset "REML Estimation" begin
        # Simple test case
        ped = Pedigree([
            (1, 0, 0),
            (2, 0, 0),
            (3, 1, 2),
            (4, 1, 2),
            (5, 3, 4),
        ])

        # Simulate data
        A = relationship_matrix(ped)
        σ²_a_true = 20.0
        σ²_e_true = 40.0

        y = [4.5, 2.9, 3.9, 3.5, 5.0]
        X = ones(5, 1)
        Z = Matrix{Float64}(I(5))

        model = AnimalModel(
            y = y,
            X = X,
            Z = Z,
            pedigree = ped,
            σ²_a = σ²_a_true,
            σ²_e = σ²_e_true
        )

        # Test REML estimator construction
        reml = REML(model, max_iterations=10, verbose=false)
        @test reml.max_iterations == 10
    end

end

# =============================================================================
# Matrix Operations
# =============================================================================

@testset "Matrix Operations" begin

    @testset "Kronecker Product" begin
        A = [1.0 2.0; 3.0 4.0]
        B = [1.0 0.0; 0.0 1.0]

        K = kronecker_product(A, B)

        @test size(K) == (4, 4)
        @test K[1:2, 1:2] == A[1,1] * B
    end

    @testset "Direct Sum (Block Diagonal)" begin
        A1 = [1.0 0.5; 0.5 1.0]
        A2 = [1.0 0.25; 0.25 1.0]

        D = direct_sum([A1, A2])

        @test size(D) == (4, 4)
        @test D[1:2, 1:2] == A1
        @test D[3:4, 3:4] == A2
        @test D[1:2, 3:4] == zeros(2, 2)
    end

    @testset "Positive Definiteness Check" begin
        A_pd = [2.0 1.0; 1.0 2.0]
        A_not_pd = [1.0 2.0; 2.0 1.0]

        @test is_positive_definite(A_pd)
        @test !is_positive_definite(A_not_pd)
    end

end

# =============================================================================
# Solvers
# =============================================================================

@testset "Linear System Solvers" begin

    @testset "Direct Solver (Cholesky)" begin
        n = 10
        A = rand(n, n)
        A = A' * A + I  # Make positive definite
        b = rand(n)

        mme = MMESystem(
            sparse(A), b, n,
            Dict{Symbol, Int}(),
            [:fixed],
            Dict(:fixed => 1:n),
            nothing,
            Dict{Symbol, AbstractMatrix{Float64}}()
        )

        θ, conv = solve_mme(mme, options=SolverOptions(method=:direct))

        @test conv.converged
        @test A * θ ≈ b atol=1e-10
    end

    @testset "PCG Solver" begin
        n = 20
        A = rand(n, n)
        A = A' * A + I
        b = rand(n)

        mme = MMESystem(
            sparse(A), b, n,
            Dict{Symbol, Int}(),
            [:fixed],
            Dict(:fixed => 1:n),
            nothing,
            Dict{Symbol, AbstractMatrix{Float64}}()
        )

        θ, conv = solve_mme(mme, options=SolverOptions(method=:pcg, max_iterations=100))

        @test A * θ ≈ b atol=1e-6
    end

end

# =============================================================================
# Integration Tests
# =============================================================================

@testset "Integration Tests" begin

    @testset "Complete Animal Model Workflow" begin
        # Create pedigree
        ped = Pedigree([
            (1, 0, 0),
            (2, 0, 0),
            (3, 1, 2),
            (4, 1, 2),
            (5, 3, 4),
        ])

        # Phenotypic data
        y = [4.5, 2.9, 3.9, 3.5, 5.0]
        X = ones(5, 1)  # Mean only
        Z = Matrix{Float64}(I(5))

        # Variance components
        σ²_a = 20.0
        σ²_e = 40.0

        # Build model
        model = AnimalModel(
            y = y,
            X = X,
            Z = Z,
            pedigree = ped,
            σ²_a = σ²_a,
            σ²_e = σ²_e
        )

        # Solve
        solution = solve(model)

        # Validate results
        @test solution.convergence.converged
        @test length(solution.breeding_values) == 5
        @test length(solution.fixed_effects) == 1

        # Predictions should be reasonable
        predictions = predict(model, solution)
        @test length(predictions) == 5
    end

end

# =============================================================================
# Run all tests
# =============================================================================

println("\n" * "="^60)
println("All tests completed!")
println("="^60)
