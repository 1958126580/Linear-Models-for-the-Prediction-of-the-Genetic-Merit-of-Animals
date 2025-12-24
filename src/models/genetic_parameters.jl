# Genetic Parameters Estimation
# Utilities for computing genetic parameters from variance components

"""
    GeneticParameters

Container for genetic parameters.
"""
struct GeneticParameters
    h2::Float64           # Heritability
    r::Float64            # Repeatability (if applicable)
    genetic_correlation::Matrix{Float64}
    phenotypic_correlation::Matrix{Float64}
end
