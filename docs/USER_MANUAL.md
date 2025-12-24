# GeneticMeritModels User Manual

## Table of Contents

1. [Introduction](#1-introduction)
2. [Installation](#2-installation)
3. [Quick Start](#3-quick-start)
4. [Core Concepts](#4-core-concepts)
5. [Pedigree Analysis](#5-pedigree-analysis)
6. [Animal Model BLUP](#6-animal-model-blup)
7. [Sire and Sire-Dam Models](#7-sire-and-sire-dam-models)
8. [Repeatability Model](#8-repeatability-model)
9. [Maternal Effects Model](#9-maternal-effects-model)
10. [Multivariate Models](#10-multivariate-models)
11. [Random Regression Models](#11-random-regression-models)
12. [Genomic Models](#12-genomic-models)
13. [Threshold Models](#13-threshold-models)
14. [Social Interaction Models](#14-social-interaction-models)
15. [Survival Analysis](#15-survival-analysis)
16. [Variance Component Estimation](#16-variance-component-estimation)
17. [Bayesian Methods](#17-bayesian-methods)
18. [Data I/O](#18-data-io)
19. [Troubleshooting](#19-troubleshooting)
20. [References](#20-references)

---

## 1. Introduction

GeneticMeritModels.jl is a comprehensive Julia package implementing the statistical
methods from Mrode & Pocrnic's "Linear Models for the Prediction of the Genetic Merit
of Animals, 4th Edition." The package provides production-ready implementations of
BLUP, GBLUP, ssGBLUP, and various specialized models for animal breeding and
quantitative genetics research.

### 1.1 Features

- **Pedigree Analysis**: Relationship matrices (A, A⁻¹, D), inbreeding coefficients
- **BLUP Models**: Animal model, sire model, sire-dam model, repeatability model
- **Advanced Models**: Maternal effects, multivariate, random regression, threshold
- **Genomic Models**: GBLUP, ssGBLUP, SNP-BLUP, Bayesian alphabet methods
- **Variance Estimation**: REML (EM, AI), Gibbs sampling
- **Efficient Solvers**: Direct, PCG, Gauss-Seidel, SOR

### 1.2 Requirements

- Julia 1.10 or later
- Core dependencies: LinearAlgebra, SparseArrays, Statistics (stdlib)
- External packages: Distributions.jl, DataFrames.jl, CSV.jl

---

## 2. Installation

```julia
using Pkg
Pkg.add("GeneticMeritModels")
```

Or from a local clone:

```julia
using Pkg
Pkg.activate("path/to/GeneticMeritModels")
Pkg.instantiate()
```

### 2.1 Verify Installation

```julia
using GeneticMeritModels

# Run a simple test
ped = Pedigree([1, 2, 3, 4, 5], [0, 0, 1, 1, 3], [0, 0, 2, 2, 4])
A = relationship_matrix(ped)
println("A matrix computed successfully!")
```

---

## 3. Quick Start

### 3.1 Basic Animal Model Example

This example demonstrates the core workflow for computing breeding values:

```julia
using GeneticMeritModels

# Define pedigree: animal, sire, dam
animals = [1, 2, 3, 4, 5, 6, 7, 8]
sires   = [0, 0, 1, 1, 3, 3, 5, 5]
dams    = [0, 0, 2, 2, 4, 4, 6, 6]
ped = Pedigree(animals, sires, dams)

# Define phenotypes (only some animals have records)
y = [4.5, 2.9, 3.9, 3.5, 5.0]  # Observations for animals 4-8

# Design matrices
X = ones(5, 1)  # Overall mean (intercept)
Z = zeros(5, 8)  # Incidence matrix linking observations to animals
Z[1, 4] = 1.0; Z[2, 5] = 1.0; Z[3, 6] = 1.0; Z[4, 7] = 1.0; Z[5, 8] = 1.0

# Variance components
σ²_a = 0.4  # Additive genetic variance
σ²_e = 0.6  # Residual variance

# Create and solve model
model = AnimalModel(y, X, Z, ped, σ²_a=σ²_a, σ²_e=σ²_e)
solution = solve(model)

# Print results
println("Fixed effects (μ): ", solution.fixed_effects)
println("Breeding values:")
for (i, ebv) in enumerate(solution.breeding_values)
    println("  Animal $i: EBV = $(round(ebv, digits=4))")
end
```

---

## 4. Core Concepts

### 4.1 The Mixed Model Equations

All linear models in this package are based on Henderson's Mixed Model Equations (MME):

```
| X'R⁻¹X    X'R⁻¹Z  | | β̂ |   | X'R⁻¹y |
| Z'R⁻¹X  Z'R⁻¹Z+G⁻¹| | û | = | Z'R⁻¹y |
```

Where:
- `β̂`: Estimated fixed effects (BLUE)
- `û`: Predicted random effects (BLUP)
- `X`: Design matrix for fixed effects
- `Z`: Design matrix for random effects
- `R`: Residual variance-covariance matrix
- `G`: Variance-covariance matrix of random effects

### 4.2 Model Types

```julia
# Abstract type hierarchy
AbstractGeneticModel
├── AnimalModel           # Standard BLUP
├── SireModel             # Sire model (σ²_s = σ²_a/4)
├── SireDamModel          # Sire-dam model
├── RepeatabilityModel    # Repeated records
├── MaternalEffectsModel  # Direct + maternal
├── MultivariateModel     # Multi-trait
├── RandomRegressionModel # Longitudinal data
├── ThresholdModel        # Categorical traits
├── SocialInteractionModel# Indirect genetic effects
└── SSGBLUPModel          # Single-step genomic
```

### 4.3 Solver Options

```julia
# Available solvers
solver_opts = SolverOptions(
    method = :pcg,           # :direct, :pcg, :gauss_seidel, :sor
    tolerance = 1e-8,        # Convergence tolerance
    max_iterations = 1000,   # Maximum iterations
    verbose = true           # Print progress
)

solution = solve(model, solver_opts)
```

- **:direct**: Cholesky decomposition. Best for small systems (< 10,000 equations)
- **:pcg**: Preconditioned Conjugate Gradient. Best for large sparse systems
- **:gauss_seidel**: Iterative. Memory efficient for very large systems
- **:sor**: Successive Over-Relaxation. Faster convergence than Gauss-Seidel

---

## 5. Pedigree Analysis

### 5.1 Creating a Pedigree

```julia
# From vectors
animals = [1, 2, 3, 4, 5]
sires   = [0, 0, 1, 1, 3]  # 0 indicates unknown parent
dams    = [0, 0, 2, 2, 4]
ped = Pedigree(animals, sires, dams)

# From CSV file
ped = read_pedigree("pedigree.csv", animal_col=1, sire_col=2, dam_col=3)

# Check pedigree properties
println("Number of animals: ", length(ped))
println("Number of founders: ", count(p -> p.sire == 0 && p.dam == 0, ped))
```

### 5.2 Relationship Matrix (A)

The numerator relationship matrix (NRM) contains additive genetic relationships:

```julia
# Full relationship matrix (dense)
A = relationship_matrix(ped)

# A⁻¹ using Henderson's rules (efficient for large pedigrees)
A_inv = inverse_relationship_matrix(ped)  # Returns sparse matrix

# Example: A for simple pedigree
ped = Pedigree([1, 2, 3], [0, 0, 1], [0, 0, 2])
A = relationship_matrix(ped)
# A = [1.0  0.0  0.5]
#     [0.0  1.0  0.5]
#     [0.5  0.5  1.0]
```

### 5.3 Inbreeding Coefficients

```julia
# Compute inbreeding using Meuwissen & Luo algorithm
F = inbreeding_coefficients(ped)

# F[i] = probability that two alleles at a locus are IBD
println("Inbreeding coefficients:")
for (i, f) in enumerate(F)
    println("  Animal $i: F = $(round(f, digits=4))")
end
```

### 5.4 Dominance Relationship Matrix

```julia
# Dominance relationship matrix (D)
D = dominance_relationship_matrix(ped)

# For animal model with dominance:
# var(d) = Dσ²_d
```

---

## 6. Animal Model BLUP

### 6.1 Basic Animal Model

Reference: Mrode & Pocrnic (2024), Chapter 3

```julia
using GeneticMeritModels

# Example 3.1 from textbook
# Pedigree
animals = [1, 2, 3, 4, 5, 6, 7, 8]
sires   = [0, 0, 0, 1, 3, 1, 4, 3]
dams    = [0, 0, 0, 0, 2, 2, 5, 6]
ped = Pedigree(animals, sires, dams)

# Observations: WWG (weaning weight gain)
y = [4.5, 2.9, 3.9, 3.5, 5.0]

# Design matrix for fixed effect (sex)
# Sex 1: animals 4, 7; Sex 2: animals 5, 6, 8
X = [1 0;   # Animal 4 - Sex 1
     0 1;   # Animal 5 - Sex 2
     0 1;   # Animal 6 - Sex 2
     1 0;   # Animal 7 - Sex 1
     0 1]   # Animal 8 - Sex 2

# Incidence matrix
Z = zeros(5, 8)
Z[1, 4] = 1; Z[2, 5] = 1; Z[3, 6] = 1; Z[4, 7] = 1; Z[5, 8] = 1

# Variance components
σ²_a = 20.0
σ²_e = 40.0
# h² = σ²_a / (σ²_a + σ²_e) = 20/60 = 0.33

# Solve
model = AnimalModel(y, X, Z, ped, σ²_a=σ²_a, σ²_e=σ²_e)
sol = solve(model)

println("Sex effects:")
println("  Sex 1: $(round(sol.fixed_effects[1], digits=3))")
println("  Sex 2: $(round(sol.fixed_effects[2], digits=3))")
```

### 6.2 Reliability of EBVs

```julia
# Compute reliabilities
rel = compute_reliability(sol, model)

for (i, r) in enumerate(rel)
    println("Animal $i: EBV = $(round(sol.breeding_values[i], digits=3)), " *
            "Reliability = $(round(r, digits=2))")
end
```

### 6.3 Genetic Groups

```julia
# Unknown parent groups for genetic trend modeling
# Create model with genetic groups
groups = assign_genetic_groups(ped, method=:birth_year)
model = AnimalModel(y, X, Z, ped, σ²_a=σ²_a, σ²_e=σ²_e,
                    genetic_groups=groups)
```

---

## 7. Sire and Sire-Dam Models

Reference: Mrode & Pocrnic (2024), Chapter 2

### 7.1 Sire Model

When only sires are known or for progeny testing:

```julia
# Sire model: y = Xβ + Zs + e
# var(s) = Aσ²_s where σ²_s = σ²_a/4

# Example
y = [4.5, 2.9, 3.9, 3.5, 5.0, 4.0]
sires = [1, 1, 2, 2, 3, 3]  # Sire for each record
X = ones(6, 1)

# Sire pedigree
sire_ped = Pedigree([1, 2, 3], [0, 0, 1], [0, 0, 0])

model = SireModel(y, X, sires, sire_ped, σ²_s=5.0, σ²_e=35.0)
sol = solve(model)

# Convert sire EBVs to animal EBVs (multiply by 2)
animal_ebv = 2.0 .* sol.breeding_values
```

### 7.2 Sire-Dam Model

Includes both sire and dam effects:

```julia
# Sire-Dam model: y = Xβ + Z_s*s + Z_d*d + e
# var(s) = A_s*σ²_s, var(d) = σ²_d*I

sires = [1, 1, 2, 2, 3, 3]
dams = [1, 2, 1, 2, 3, 4]
sire_ped = Pedigree([1, 2, 3], [0, 0, 1], [0, 0, 0])

model = SireDamModel(y, X, sires, dams, sire_ped,
                      σ²_s=5.0, σ²_d=2.5, σ²_e=32.5)
sol = solve(model)
```

---

## 8. Repeatability Model

Reference: Mrode & Pocrnic (2024), Chapter 4

For traits with repeated measurements on the same animal:

```julia
# y = Xβ + Za + Wp + e
# var(a) = Aσ²_a, var(p) = Iσ²_pe

# Multiple records per animal
y = [3.0, 3.2, 2.8, 3.5, 3.3, 4.0, 3.8, 4.2]
animal_id = [1, 1, 2, 2, 3, 3, 3, 4]  # Animal for each record

# Design matrices
n_records = length(y)
n_animals = 4
X = ones(n_records, 1)
Z = zeros(n_records, n_animals)
for i in 1:n_records
    Z[i, animal_id[i]] = 1.0
end

ped = Pedigree([1, 2, 3, 4], [0, 0, 1, 1], [0, 0, 2, 2])

# Variance components
σ²_a = 0.3   # Additive genetic
σ²_pe = 0.1  # Permanent environmental
σ²_e = 0.4   # Residual
# Repeatability = (σ²_a + σ²_pe) / (σ²_a + σ²_pe + σ²_e) = 0.5

model = RepeatabilityModel(y, X, Z, ped, animal_id,
                           σ²_a=σ²_a, σ²_pe=σ²_pe, σ²_e=σ²_e)
sol = solve(model)

println("Breeding values: ", sol.breeding_values)
println("Permanent environment: ", sol.permanent_environment)
```

---

## 9. Maternal Effects Model

Reference: Mrode & Pocrnic (2024), Chapter 5

For traits influenced by both direct and maternal genetic effects:

```julia
# y = Xβ + Z_a*a + Z_m*m + W*c + e
# Cov(a, m) = A*σ_am

# Example: birth weight with maternal effects
y = [32.0, 30.0, 35.0, 33.0, 28.0]
animals = [4, 5, 6, 7, 8]
dams = [2, 2, 3, 3, 4]

ped = Pedigree([1, 2, 3, 4, 5, 6, 7, 8],
               [0, 0, 0, 1, 1, 1, 4, 4],
               [0, 0, 0, 0, 2, 3, 5, 6])

# Variance components
σ²_a = 150.0    # Direct genetic variance
σ²_m = 90.0     # Maternal genetic variance
σ_am = -40.0    # Direct-maternal covariance
σ²_c = 40.0     # Maternal permanent environment
σ²_e = 350.0    # Residual

# Genetic correlation between direct and maternal
r_am = σ_am / sqrt(σ²_a * σ²_m)

model = MaternalEffectsModel(y, X, animals, dams, ped,
                              σ²_a=σ²_a, σ²_m=σ²_m, σ_am=σ_am,
                              σ²_c=σ²_c, σ²_e=σ²_e)
sol = solve(model)

println("Direct breeding values: ", sol.direct_bv)
println("Maternal breeding values: ", sol.maternal_bv)
println("Total maternal ability: ", sol.maternal_bv .+ sol.maternal_pe)
```

---

## 10. Multivariate Models

Reference: Mrode & Pocrnic (2024), Chapter 6

### 10.1 Two-Trait Analysis

```julia
# Multivariate model: analyze traits jointly
# Accounts for genetic and residual correlations

# Trait 1: weaning weight; Trait 2: yearling weight
y1 = [205.0, 215.0, 198.0, 220.0]
y2 = [350.0, 360.0, 340.0, 380.0]

# Stack observations (trait within animal ordering)
y = vcat(y1, y2)

# Design matrices (block diagonal)
X1 = ones(4, 1)
X2 = ones(4, 1)
X = [X1 zeros(4, 1); zeros(4, 1) X2]

ped = Pedigree([1, 2, 3, 4], [0, 0, 1, 1], [0, 0, 2, 2])

# Variance-covariance matrices
G = [200.0  180.0;   # Genetic variances/covariances
     180.0  400.0]

R = [100.0   50.0;   # Residual variances/covariances
      50.0  200.0]

model = MultivariateModel(y, X, ped, n_traits=2, G=G, R=R)
sol = solve(model)

# Extract trait-specific EBVs
ebv_t1 = sol.breeding_values[1:4]
ebv_t2 = sol.breeding_values[5:8]
```

### 10.2 Genetic Correlations

```julia
# Compute genetic correlation from G matrix
r_g = G[1,2] / sqrt(G[1,1] * G[2,2])
println("Genetic correlation: ", round(r_g, digits=3))

# Correlated response to selection
# For selecting on trait 1, response in trait 2:
i = 1.4  # Selection intensity
h1 = sqrt(G[1,1] / (G[1,1] + R[1,1]))  # Heritability trait 1
R_corr = i * r_g * h1 * sqrt(G[2,2])
```

---

## 11. Random Regression Models

Reference: Mrode & Pocrnic (2024), Chapter 7

For longitudinal data (test-day records, growth curves):

```julia
# Random regression: model genetic effects as functions of time
# a(t) = Σ α_k * φ_k(t)  where φ_k are Legendre polynomials

# Test-day milk yields
times = [5, 30, 60, 90, 120, 150, 180, 210, 240, 270, 305]  # DIM
y = [25.0, 32.0, 35.0, 34.0, 33.0, 31.0, 29.0, 27.0, 25.0, 23.0, 20.0]

# Standardize time to [-1, 1]
t_std = standardize_time(times, min_t=5, max_t=305)

# Legendre polynomials of order 2
order = 2
Φ = legendre_matrix(t_std, order)

# Covariance matrix for random regression coefficients
K = [10.0  2.0   0.5;   # Intercept variance
      2.0  3.0   0.2;   # Linear variance
      0.5  0.2   1.0]   # Quadratic variance

model = RandomRegressionModel(y, X, times, ped,
                               order=order, K=K, σ²_e=15.0)
sol = solve(model)

# Get breeding value at specific time point
t = 150  # DIM
ebv_150 = breeding_value_at_time(sol, animal_id=1, t=t)

# Breeding value curve
curve = breeding_value_curve(sol, animal_id=1, times=5:305)
```

---

## 12. Genomic Models

Reference: Mrode & Pocrnic (2024), Chapters 9-10

### 12.1 Genomic Relationship Matrix (G)

```julia
# Load genotype data (n animals × m SNPs, coded 0/1/2)
M = read_genotypes("genotypes.csv")

# Compute G matrix (VanRaden Method 1)
G = grm_vanraden1(M)

# Alternative methods
G_v2 = grm_vanraden2(M)  # VanRaden Method 2
G_yang = grm_yang(M)      # Yang et al. method

# G matrix properties
println("Mean diagonal: ", mean(diag(G)))
println("Range diagonal: ", extrema(diag(G)))
```

### 12.2 GBLUP

```julia
# GBLUP: replace A with G in mixed model equations
y = [4.5, 2.9, 3.9, 3.5, 5.0]
X = ones(5, 1)

model = GBLUPModel(y, X, G, σ²_g=0.4, σ²_e=0.6)
sol = solve(model)

println("GEBVs: ", sol.breeding_values)
```

### 12.3 Single-Step GBLUP (ssGBLUP)

Combines pedigree and genomic information:

```julia
# H matrix: combines A and G
# H⁻¹ = A⁻¹ + [0  0; 0  G⁻¹ - A₂₂⁻¹]

# Specify which animals are genotyped
genotyped_ids = [6, 7, 8, 9, 10]

model = SSGBLUPModel(y, X, Z, ped, M, genotyped_ids,
                      σ²_a=0.4, σ²_e=0.6)
sol = solve(model)

# GEBVs for all animals (genotyped and non-genotyped)
println("GEBVs: ", sol.breeding_values)
```

### 12.4 SNP-BLUP

Estimate individual SNP effects:

```julia
# SNP-BLUP model: y = 1μ + Mg + e
# var(g) = Iσ²_g where σ²_g = σ²_a / m

model = SNPBLUPModel(y, X, M, σ²_a=0.4, σ²_e=0.6)
sol = solve(model)

# SNP effects
g = sol.snp_effects

# GEBV = M * g
gebv = M * g

# Find top SNPs
top_snps = sortperm(abs.(g), rev=true)[1:10]
```

---

## 13. Threshold Models

Reference: Mrode & Pocrnic (2024), Chapter 8

For categorical traits (e.g., calving ease, disease resistance):

```julia
# Probit threshold model
# y* = Xβ + Zu + e, e ~ N(0, 1)
# y = k if t_{k-1} < y* ≤ t_k

# Categorical observations (1=easy, 2=moderate, 3=difficult)
y_cat = [1, 2, 1, 3, 2, 1, 2, 2, 3, 1]
n_categories = 3

# Fixed thresholds: t_0=-∞, t_1=0, t_{K}=∞
# Estimate t_2, ..., t_{K-1}

model = ThresholdModel(y_cat, X, Z, ped,
                        n_categories=n_categories,
                        σ²_a=0.3)  # On liability scale

# Fit using Gibbs sampling
options = GibbsOptions(n_iterations=10000, burnin=2000)
result = fit_threshold_gibbs(model, options)

# EBVs on liability scale
ebv = result.breeding_values

# Probability of category for animal with EBV = u
p = category_probabilities(result, u, thresholds=result.thresholds)
```

---

## 14. Social Interaction Models

Reference: Mrode & Pocrnic (2024), Chapter 12

For traits affected by group mates (indirect genetic effects):

```julia
# Model: y_i = μ + a_D,i + Σ_{j≠i} a_S,j + e_i
# a_D: direct genetic effect
# a_S: social (indirect) genetic effect

# Group composition
group_members = [
    [1, 2, 3],      # Group 1
    [4, 5, 6],      # Group 2
    [7, 8, 9, 10]   # Group 3
]

# Variance components
σ²_AD = 100.0   # Direct genetic variance
σ²_AS = 20.0    # Social genetic variance
σ_ADS = -10.0   # Direct-social covariance
σ²_e = 150.0    # Residual

model = SocialInteractionModel(y, X, group_members, ped,
                                σ²_AD=σ²_AD, σ²_AS=σ²_AS,
                                σ_ADS=σ_ADS, σ²_e=σ²_e)
sol = solve(model)

# Total breeding value = direct + (n-1) × social
# where n is typical group size
n = 4
tbv = sol.direct_bv + (n - 1) * sol.social_bv
```

---

## 15. Survival Analysis

Reference: Mrode & Pocrnic (2024), Chapter 13

For longevity and time-to-event data:

```julia
# Proportional hazards model
# h(t|x,u) = h_0(t) × exp(x'β + u)

# Survival data
times = [365.0, 730.0, 500.0, 1000.0, 800.0]  # Days
status = [true, true, false, true, true]       # true=event, false=censored
covariates = [1.0 0.0; 0.0 1.0; 1.0 0.0; 0.0 1.0; 1.0 0.0]

data = SurvivalData(1:5, times, status, covariates)
model = CoxModel(data, ped, σ²_u=0.1)

# Fit using MCMC
result = fit_survival_model(model)

# EBVs as relative risk
for i in 1:length(result.u)
    rr = exp(result.u[i])
    println("Animal $i: RR = $(round(rr, digits=3))")
end

# Kaplan-Meier survival curve
km = kaplan_meier(times, status)
```

---

## 16. Variance Component Estimation

Reference: Mrode & Pocrnic (2024), Chapter 11

### 16.1 REML Estimation

```julia
# EM-REML
reml = REML(model, method=:em, max_iterations=100, tolerance=1e-6)
vc, conv = estimate_variance_components(reml)

println("Estimated σ²_a: ", vc.σ²_a)
println("Estimated σ²_e: ", vc.σ²_e)
println("Converged: ", conv.converged)

# AI-REML (faster convergence)
reml_ai = REML(model, method=:ai)
vc_ai, _ = estimate_variance_components(reml_ai)
```

### 16.2 Gibbs Sampling

```julia
# Bayesian estimation via Gibbs sampling
options = GibbsOptions(
    n_iterations = 50000,
    burnin = 10000,
    thin = 10
)

result = gibbs_sampler(model, options)

# Posterior summaries
σ²_a_mean = mean(result.σ²_a_samples)
σ²_a_sd = std(result.σ²_a_samples)

# Credible intervals
ci_95 = quantile(result.σ²_a_samples, [0.025, 0.975])

# Heritability posterior
h2_samples = result.σ²_a_samples ./ (result.σ²_a_samples .+ result.σ²_e_samples)
h2_mean = mean(h2_samples)
```

---

## 17. Bayesian Methods

Reference: Mrode & Pocrnic (2024), Chapter 10

### 17.1 Bayesian Alphabet for Genomic Prediction

```julia
# BayesA: SNP-specific variances
bayes_a = BayesA(ν=4.0, prior_var=0.01)
result_a = fit_bayes(bayes_a, y, M)

# BayesB: Mixture with point mass at zero
bayes_b = BayesB(π=0.95)
result_b = fit_bayes(bayes_b, y, M)

# BayesC: Common variance, mixture prior
bayes_c = BayesC(π=0.95)
result_c = fit_bayes(bayes_c, y, M)

# BayesCπ: Estimates π from data
bayes_cpi = BayesCπ()
result_cpi = fit_bayes(bayes_cpi, y, M)

# BayesR: Mixture of normals
bayes_r = BayesR(γ=[0.0, 0.0001, 0.001, 0.01])
result_r = fit_bayes(bayes_r, y, M)

# Posterior inclusion probabilities
pip = result_b.pip
significant_snps = findall(pip .> 0.5)
```

### 17.2 MCMC Diagnostics

```julia
# Geweke convergence diagnostic
z = geweke_diagnostic(result.samples[:σ²_a])
println("Geweke z-score: ", z)  # |z| > 2 suggests non-convergence

# Effective sample size
ess = effective_sample_size(result.samples[:σ²_a])
println("Effective sample size: ", ess)

# Trace plots (requires Plots.jl)
# using Plots
# plot(result.samples[:σ²_a], label="σ²_a")
```

---

## 18. Data I/O

### 18.1 Reading Data

```julia
# Read pedigree
ped = read_pedigree("pedigree.csv",
                    animal_col=1, sire_col=2, dam_col=3,
                    delimiter=',', header=true)

# Read phenotypes
pheno = read_phenotypes("phenotypes.csv")

# Read genotypes
geno = read_genotypes("genotypes.csv", format=:matrix)
M = geno.genotypes
animals = geno.animals
snps = geno.snp_names
```

### 18.2 Writing Results

```julia
# Write breeding values
write_solutions(sol, "ebv_output.csv")

# Write pedigree with EBVs
df = DataFrame(
    animal = 1:n,
    sire = [p.sire for p in ped],
    dam = [p.dam for p in ped],
    ebv = sol.breeding_values,
    reliability = rel
)
CSV.write("results.csv", df)
```

---

## 19. Troubleshooting

### 19.1 Common Issues

**Issue: Matrix is not positive definite**
```julia
# Check condition number
κ = cond(Matrix(mme.C))
println("Condition number: ", κ)  # > 1e12 indicates problems

# Add regularization
model = AnimalModel(..., regularization=1e-4)
```

**Issue: Solver not converging**
```julia
# Try different solver
sol = solve(model, SolverOptions(method=:gauss_seidel, max_iterations=5000))

# Check residual norms
println("Final residual: ", conv.final_residual)
```

**Issue: Memory errors with large datasets**
```julia
# Use sparse matrices
A_inv = inverse_relationship_matrix(ped)  # Already sparse

# Use iterative solver instead of direct
sol = solve(model, SolverOptions(method=:pcg))
```

### 19.2 Performance Tips

1. Use sparse matrices for large pedigrees (>10,000 animals)
2. Choose PCG solver for large systems
3. Pre-compute A⁻¹ if reusing with same pedigree
4. Use Float64 throughout (avoid type conversions)

---

## 20. References

### Primary Reference
Mrode, R.A. & Pocrnic, I. (2024). *Linear Models for the Prediction of the
Genetic Merit of Animals*, 4th Edition. CABI Publishing.

### Key Papers

1. Henderson, C.R. (1984). *Applications of Linear Models in Animal Breeding*.
   University of Guelph.

2. VanRaden, P.M. (2008). Efficient methods to compute genomic predictions.
   *Journal of Dairy Science*, 91(11), 4414-4423.

3. Aguilar, I., et al. (2010). Hot topic: A unified approach to utilize phenotypic,
   full pedigree, and genomic information for genetic evaluation of Holstein
   final score. *Journal of Dairy Science*, 93(2), 743-752.

4. Meuwissen, T.H., Hayes, B.J., & Goddard, M.E. (2001). Prediction of total
   genetic value using genome-wide dense marker maps. *Genetics*, 157(4), 1819-1829.

5. Legarra, A., Aguilar, I., & Misztal, I. (2009). A relationship matrix including
   full pedigree and genomic information. *Journal of Dairy Science*, 92(9), 4656-4663.

---

## Appendix A: Mathematical Notation

| Symbol | Description |
|--------|-------------|
| y | Vector of observations |
| X | Design matrix for fixed effects |
| Z | Design matrix for random effects |
| β | Fixed effects |
| u | Random effects (breeding values) |
| A | Numerator relationship matrix |
| G | Genomic relationship matrix |
| H | Combined pedigree-genomic relationship matrix |
| σ²_a | Additive genetic variance |
| σ²_e | Residual variance |
| h² | Heritability = σ²_a / (σ²_a + σ²_e) |

---

## Appendix B: Chapter-to-Module Mapping

| Textbook Chapter | Package Module |
|-----------------|----------------|
| Chapter 2: Genetic Covariance | `pedigree/` |
| Chapter 3: BLUP Animal Model | `models/animal_model.jl` |
| Chapter 4: Repeatability Model | `models/repeatability_model.jl` |
| Chapter 5: Maternal Effects | `models/maternal_effects.jl` |
| Chapter 6: Multivariate Models | `models/multivariate_model.jl` |
| Chapter 7: Random Regression | `models/random_regression.jl` |
| Chapter 8: Threshold Models | `models/threshold_model.jl` |
| Chapter 9: Genomic Selection | `genomic/` |
| Chapter 10: Bayesian Methods | `genomic/bayesian_methods.jl` |
| Chapter 11: Variance Estimation | `variance/` |
| Chapter 12: Social Effects | `models/social_interaction.jl` |
| Chapter 13: Survival Analysis | `models/survival_model.jl` |
