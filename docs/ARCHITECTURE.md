# GeneticMeritModels Architecture Document

## Overview

GeneticMeritModels is a comprehensive Julia package implementing the methods from
Mrode & Pocrnic's "Linear Models for the Prediction of Animal Breeding Values" (4th Edition).

## Package Structure

```
GeneticMeritModels/
├── src/
│   ├── GeneticMeritModels.jl    # Main module
│   ├── core/
│   │   ├── types.jl             # Type definitions
│   │   ├── matrix_operations.jl # Matrix utilities
│   │   ├── mixed_model_equations.jl  # MME construction
│   │   ├── solvers.jl           # Linear system solvers
│   │   └── model_base.jl        # Base model infrastructure
│   ├── pedigree/
│   │   ├── pedigree.jl          # Pedigree data structure
│   │   ├── numerator_relationship.jl  # A matrix
│   │   ├── dominance_relationship.jl  # D matrix
│   │   └── inbreeding.jl        # Inbreeding coefficients
│   ├── genomic/
│   │   ├── allele_frequencies.jl # Genotype processing
│   │   ├── genomic_relationship.jl  # G matrix
│   │   ├── single_step.jl       # ssGBLUP
│   │   ├── snp_blup.jl          # SNP-BLUP
│   │   └── bayesian_methods.jl  # BayesA, BayesB, etc.
│   ├── models/
│   │   ├── animal_model.jl      # Basic animal model
│   │   ├── sire_model.jl        # Sire model
│   │   ├── repeatability_model.jl  # Repeated records
│   │   ├── maternal_effects.jl  # Maternal effects
│   │   ├── multivariate_model.jl  # Multi-trait
│   │   ├── random_regression.jl # Longitudinal data
│   │   ├── threshold_model.jl   # Categorical traits
│   │   └── social_interaction.jl  # IGE models
│   ├── variance/
│   │   ├── reml.jl              # REML estimation
│   │   └── gibbs_sampling.jl    # Bayesian MCMC
│   ├── utils/
│   │   ├── validation.jl        # Data validation
│   │   ├── diagnostics.jl       # Model diagnostics
│   │   └── simulation.jl        # Data simulation
│   └── io/
│       ├── data_readers.jl      # File reading
│       └── data_writers.jl      # File writing
├── test/
│   └── runtests.jl              # Test suite
├── docs/
│   ├── ARCHITECTURE.md          # This document
│   └── USER_MANUAL.md           # User guide
└── examples/
    └── ...                      # Example scripts
```

## Core Components

### 1. Type System

The package uses a hierarchical type system:

```julia
AbstractGeneticModel              # Base for all models
├── AnimalModel                   # Standard BLUP
├── SireModel                     # Sire model
├── SireDamModel                  # Sire-dam model
├── RepeatabilityModel            # Repeated records
├── MaternalEffectsModel          # Direct + maternal
├── MultivariateModel             # Multi-trait
├── RandomRegressionModel         # Longitudinal
├── ThresholdModel                # Categorical
├── SocialInteractionModel        # IGE
└── SSGBLUPModel                  # Single-step genomic
```

### 2. Mixed Model Equations (MME)

The `MMESystem` struct represents Henderson's mixed model equations:

```julia
| X'R⁻¹X    X'R⁻¹Z  | | β̂ |   | X'R⁻¹y |
| Z'R⁻¹X  Z'R⁻¹Z+G⁻¹| | û | = | Z'R⁻¹y |
```

Key methods:
- `setup_mme(model)`: Construct MME from model
- `solve_mme(mme)`: Solve the linear system
- `extract_solutions(θ, mme)`: Parse solution vector

### 3. Solver Infrastructure

Multiple solver backends:
- **Direct**: Cholesky decomposition (small systems)
- **PCG**: Preconditioned Conjugate Gradient (large sparse systems)
- **Gauss-Seidel**: Iterative (memory efficient)
- **SOR**: Successive Over-Relaxation

### 4. Relationship Matrices

Efficient algorithms for:
- **A matrix**: Tabular method O(n²)
- **A⁻¹**: Henderson's rules O(n)
- **G matrix**: VanRaden methods
- **H matrix**: Single-step H = f(A, G)

## Design Principles

### 1. Type Stability
All core computations use concrete types to enable Julia's compiler optimizations.

### 2. Memory Efficiency
- Sparse matrix storage for large systems
- In-place operations where possible
- Lazy evaluation for relationship matrices

### 3. Extensibility
New models can be added by:
1. Define struct inheriting from `AbstractGeneticModel`
2. Implement `setup_mme(model)`
3. Optionally override `solve()`, `predict()`, etc.

### 4. Numerical Robustness
- Condition number monitoring
- Regularization options
- Positive definiteness checks

## Computational Complexity

| Operation | Complexity | Notes |
|-----------|------------|-------|
| A matrix | O(n²) | Tabular method |
| A⁻¹ | O(n) | Henderson's rules |
| G matrix | O(nm²) | n animals, m SNPs |
| MME solve (direct) | O(q³) | q = total equations |
| MME solve (PCG) | O(nnz × iters) | nnz = non-zeros |

## Thread Safety

The package is designed for single-threaded execution. For parallel applications:
- Use separate instances of models
- Parallelize at the data partition level

## Memory Requirements

Approximate memory usage:
- Dense A: 8n² bytes
- Sparse A⁻¹: ~40n bytes
- G matrix: 8n² bytes
- MME system: 8(p+q)² bytes

## Dependencies

Core dependencies:
- LinearAlgebra (stdlib)
- SparseArrays (stdlib)
- Statistics (stdlib)
- Distributions.jl
- DataFrames.jl
- CSV.jl

## Performance Optimization

For best performance:
1. Use sparse matrices for large pedigrees
2. Choose appropriate solver (direct vs. iterative)
3. Pre-compute relationship matrices when reusing
4. Use Float64 throughout (avoid type conversions)

## Error Handling

The package uses Julia's exception system:
- `ArgumentError`: Invalid input data
- `DimensionMismatch`: Matrix size errors
- `PosDefException`: Non-positive-definite matrices
- Custom warnings for numerical issues

## Versioning

Follows semantic versioning (SemVer):
- Major: Breaking API changes
- Minor: New features, backward compatible
- Patch: Bug fixes
