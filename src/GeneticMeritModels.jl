"""
    GeneticMeritModels

A comprehensive Julia package implementing all methods from Mrode & Pocrnic's
"Linear Models for the Prediction of the Genetic Merit of Animals" (4th Edition).

This package provides production-ready implementations for:
- Pedigree-based relationship matrices (A, A⁻¹, D, D⁻¹)
- BLUP models (Animal Model, Sire Model, Sire-Dam Model, Repeatability Model)
- Maternal effects and multivariate models
- Genomic relationship matrices (G, G⁻¹) and GBLUP
- Single-step GBLUP (ssGBLUP) with H matrix
- SNP-BLUP and Bayesian alphabet methods
- Fixed and random regression models for longitudinal data
- Social interaction and competition models
- Survival analysis and threshold models for categorical traits
- Variance component estimation (REML, EM-REML, AI-REML, Gibbs sampling)
- Selection index theory and genetic parameter estimation

# Quick Start

```julia
using GeneticMeritModels

# Create pedigree and compute relationship matrix
ped = Pedigree([
    (1, 0, 0),  # Animal 1: unknown parents
    (2, 0, 0),  # Animal 2: unknown parents
    (3, 1, 2),  # Animal 3: parents 1 and 2
    (4, 1, 2),  # Animal 4: parents 1 and 2
    (5, 3, 4),  # Animal 5: parents 3 and 4
])

A = relationship_matrix(ped)
A_inv = inverse_relationship_matrix(ped)

# Solve mixed model equations
model = AnimalModel(
    y = observations,
    X = fixed_effects_design,
    Z = random_effects_design,
    pedigree = ped,
    σ²_e = 40.0,
    σ²_a = 20.0
)

solutions = solve(model)
```

# Documentation

For detailed documentation, see:
- Architecture Guide: `docs/ARCHITECTURE.md`
- User Manual: `docs/USER_MANUAL.md`
- API Reference: `docs/api/`
- Tutorials: `docs/tutorials/`

# Citation

If you use this package in your research, please cite both:

1. This software package
2. Mrode, R.A. & Pocrnic, I. (2024). Linear Models for the Prediction of Animal
   Breeding Values (4th ed.). CABI Publishing.

# License

MIT License - see LICENSE file for details.
"""
module GeneticMeritModels

# =============================================================================
# Standard Library Imports
# =============================================================================
using LinearAlgebra
using SparseArrays
using Statistics
using Random
using Printf
using Dates

# =============================================================================
# External Package Imports
# =============================================================================
using Distributions
using StatsBase
using SpecialFunctions
using Optim
using ForwardDiff
using QuadGK
using ProgressMeter
using PrettyTables
using DataFrames
using CSV

# =============================================================================
# Core Module Includes
# =============================================================================

# Core mathematical foundations and utilities
include("core/types.jl")
include("core/matrix_operations.jl")
include("core/mixed_model_equations.jl")
include("core/solvers.jl")
include("core/model_base.jl")

# Pedigree and relationship matrices
include("pedigree/pedigree.jl")
include("pedigree/numerator_relationship.jl")
include("pedigree/dominance_relationship.jl")
include("pedigree/inbreeding.jl")

# Genomic relationship matrices
include("genomic/allele_frequencies.jl")
include("genomic/genomic_relationship.jl")
include("genomic/single_step.jl")
include("genomic/snp_blup.jl")
include("genomic/bayesian_methods.jl")

# Linear models for genetic evaluation
include("models/fixed_effects.jl")
include("models/animal_model.jl")
include("models/sire_model.jl")
include("models/sire_dam_model.jl")
include("models/repeatability_model.jl")
include("models/maternal_effects.jl")
include("models/multivariate_model.jl")
include("models/random_regression.jl")
include("models/social_interaction.jl")
include("models/competition_model.jl")
include("models/threshold_model.jl")
include("models/survival_model.jl")

# Variance component estimation
include("variance/reml.jl")
include("variance/em_reml.jl")
include("variance/ai_reml.jl")
include("variance/gibbs_sampling.jl")
include("variance/bayesian_inference.jl")

# Selection index and genetic parameters
include("models/selection_index.jl")
include("models/genetic_parameters.jl")

# Input/Output utilities
include("io/data_readers.jl")
include("io/data_writers.jl")
include("io/output_formatting.jl")

# Utility functions
include("utils/validation.jl")
include("utils/diagnostics.jl")
include("utils/simulation.jl")

# =============================================================================
# Public API Exports
# =============================================================================

# Core types
export AbstractGeneticModel, ModelSolution, VarianceComponents
export MMESystem, SolverOptions, ConvergenceInfo

# Pedigree functionality
export Pedigree, add_animal!, validate_pedigree, renumber_pedigree
export relationship_matrix, inverse_relationship_matrix
export dominance_matrix, inverse_dominance_matrix
export inbreeding_coefficient, inbreeding_coefficients, average_relationship

# Genomic functionality
export GenotypeMatrix, allele_frequencies, center_genotypes, scale_genotypes
export grm_vanraden1, grm_vanraden2, grm_yang
export genomic_relationship_matrix, inverse_genomic_matrix
export blend_matrices, single_step_H_matrix, single_step_H_inverse
export SNPBLUPModel, GBLUPModel, SSGBLUPModel
export snp_blup, estimate_snp_effects, predict_gebv

# Bayesian genomic methods
export AbstractBayesianMethod, BayesMCMCOptions, BayesMCMCResult
export BayesA, BayesB, BayesC, BayesCπ, BayesR
export fit_bayes, summarize_mcmc
export credible_interval, effective_sample_size, geweke_diagnostic

# Linear models
export FixedEffectsModel, AnimalModel, SireModel, SireDamModel
export RepeatabilityModel, MaternalEffectsModel, MultivariateModel
export RandomRegressionModel, SocialInteractionModel, CompetitionModel
export ThresholdModel
export SelectionIndex, GeneticParameters

# Survival analysis
export SurvivalRecord, SurvivalData, WeibullHazard
export CoxModel, SireSurvivalModel, SurvivalMCMCOptions, SurvivalMCMCResult
export fit_survival_model, kaplan_meier, relative_risk
export survival_heritability, predict_survival, summarize_survival

# Model operations
export setup_mme, solve, solve!, predict, residuals
export breeding_values, reliabilities, prediction_error_variance
export genetic_trend, generation_interval

# Variance component estimation
export REML, EM_REML, AI_REML, GibbsSampler
export estimate_variance_components, variance_component_se
export heritability, genetic_correlation, phenotypic_correlation
export log_likelihood, aic, bic

# Diagnostics and validation
export validate_model, model_diagnostics, residual_diagnostics
export check_convergence, condition_number, numerical_stability

# Simulation utilities
export simulate_pedigree, simulate_phenotypes, simulate_genotypes
export simulate_qtl_effects, simulate_polygenic_effects

# I/O functions
export read_pedigree, write_pedigree
export read_phenotypes, write_phenotypes
export read_genotypes, write_genotypes
export read_model_specification, write_solutions
export format_results, print_summary

# =============================================================================
# Package Initialization
# =============================================================================

function __init__()
    # Set default random seed for reproducibility in examples
    # Users should set their own seed for production use

    # Display welcome message in interactive sessions
    if isinteractive()
        @info """
        GeneticMeritModels v1.0.0 loaded successfully.

        Based on: Mrode & Pocrnic (2024) "Linear Models for the
        Prediction of Animal Breeding Values" (4th Edition)

        Type ?GeneticMeritModels for documentation.
        """
    end
end

end # module GeneticMeritModels
