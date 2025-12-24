# GeneticMeritModels.jl

A comprehensive Julia implementation of methods from Mrode & Pocrnic's "Linear Models for the Prediction of the Genetic Merit of Animals" (4th Edition, 2024).

## Overview

This package provides production-ready implementations of statistical methods for:

- **Pedigree Analysis**: Relationship matrices (A, A-inverse, D), inbreeding coefficients
- **BLUP Models**: Animal model, sire model, sire-dam model, repeatability model
- **Advanced Models**: Maternal effects, multivariate, random regression, threshold
- **Genomic Models**: GBLUP, ssGBLUP, SNP-BLUP, Bayesian alphabet (BayesA/B/C/R)
- **Variance Estimation**: REML (EM, AI), Gibbs sampling
- **Specialized Models**: Social interaction (IGE), survival analysis

## Installation

```julia
using Pkg
Pkg.add(url="https://github.com/username/GeneticMeritModels.jl")
```

Or for local development:
```julia
using Pkg
Pkg.activate("path/to/GeneticMeritModels")
Pkg.instantiate()
```

## Quick Start

```julia
using GeneticMeritModels

# Create pedigree
ped = Pedigree(
    [1, 2, 3, 4, 5],      # Animal IDs
    [0, 0, 1, 1, 3],      # Sire IDs (0 = unknown)
    [0, 0, 2, 2, 4]       # Dam IDs (0 = unknown)
)

# Compute relationship matrix
A = relationship_matrix(ped)
A_inv = inverse_relationship_matrix(ped)

# Define phenotypes and design matrices
y = [4.5, 2.9, 3.9]          # Observations
X = ones(3, 1)                # Fixed effects (intercept)
Z = [0 0 1 0 0;               # Random effects incidence
     0 0 0 1 0;
     0 0 0 0 1]

# Solve Animal Model BLUP
model = AnimalModel(y, X, Z, ped, sigma2_a=20.0, sigma2_e=40.0)
solution = solve(model)

println("Breeding values: ", solution.breeding_values)
```

## Features

### Pedigree Analysis (Chapter 2)
- Numerator relationship matrix (A) via tabular method
- A-inverse using Henderson's rules (O(n) complexity)
- Inbreeding coefficients (Meuwissen & Luo algorithm)
- Dominance relationship matrix (D)

### Animal Model BLUP (Chapter 3)
- Standard animal model
- Multiple fixed effects
- Genetic groups for unknown parent origins
- Reliability computation

### Repeatability Model (Chapter 4)
- Repeated records per animal
- Permanent environmental effects
- Estimation of repeatability

### Maternal Effects (Chapter 5)
- Direct and maternal genetic effects
- Direct-maternal covariance
- Maternal permanent environment

### Multivariate Models (Chapter 6)
- Multiple trait analysis
- Genetic and residual covariances
- Correlated response to selection

### Random Regression (Chapter 7)
- Legendre polynomial basis
- Covariance functions
- Test-day models

### Threshold Models (Chapter 8)
- Categorical trait analysis
- Probit/logit link functions
- Gibbs sampling estimation

### Genomic Selection (Chapters 9-10)
- Genomic relationship matrix (G) via VanRaden methods
- GBLUP
- Single-step GBLUP (ssGBLUP)
- SNP-BLUP
- Bayesian alphabet: BayesA, BayesB, BayesC, BayesCpi, BayesR

### Variance Component Estimation (Chapter 11)
- EM-REML
- AI-REML
- Gibbs sampling with posterior inference

### Social Interaction Models (Chapter 12)
- Indirect genetic effects (IGE)
- Competition models
- Group-based genetic evaluation

### Survival Analysis (Chapter 13)
- Cox proportional hazards
- Weibull baseline hazard
- Kaplan-Meier estimation

## Solvers

Multiple solver backends for mixed model equations:

| Solver | Best For | Complexity |
|--------|----------|------------|
| Direct (Cholesky) | Small systems (<10k) | O(n^3) |
| PCG | Large sparse systems | O(nnz * iter) |
| Gauss-Seidel | Memory-constrained | O(n^2 * iter) |
| SOR | Faster iteration | O(n^2 * iter) |

## Documentation

- [Architecture Guide](docs/ARCHITECTURE.md) - Package structure and design
- [User Manual](docs/USER_MANUAL.md) - Comprehensive usage guide
- [Examples](examples/) - Worked examples for each chapter

## Examples

Run example scripts:

```julia
include("examples/chapter02_genetic_covariance.jl")
include("examples/chapter03_animal_model.jl")
include("examples/chapter09_genomic_selection.jl")
include("examples/chapter10_bayesian_methods.jl")
include("examples/chapter11_variance_estimation.jl")
```

## Requirements

- Julia 1.10+
- Dependencies: LinearAlgebra, SparseArrays, Statistics (stdlib)
- External: Distributions.jl, DataFrames.jl, CSV.jl

## Citation

If you use this package, please cite:

```bibtex
@book{mrode2024linear,
  title={Linear Models for the Prediction of Animal Breeding Values},
  author={Mrode, Raphael A. and Pocrnic, Ivan},
  edition={4th},
  year={2024},
  publisher={CABI Publishing}
}
```

## License

MIT License - see LICENSE for details.

## Contributing

Contributions welcome! Please read the contributing guidelines before submitting PRs.

## Acknowledgments

This implementation faithfully follows the methods described in Mrode & Pocrnic (2024) and related foundational papers in quantitative genetics and animal breeding.
