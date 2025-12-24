# Selection Index Theory
# Reference: Mrode & Pocrnic (2024), Chapter 14

"""
    SelectionIndex

Selection index for multi-trait selection.

# Model
I = Σᵢ bᵢ × Pᵢ

where b are index weights and P are phenotypic values.
"""
struct SelectionIndex
    economic_weights::Vector{Float64}
    G::Matrix{Float64}  # Genetic covariance matrix
    P::Matrix{Float64}  # Phenotypic covariance matrix
    b::Vector{Float64}  # Index weights
end

function SelectionIndex(economic_weights::Vector{Float64}, G::Matrix{Float64}, P::Matrix{Float64})
    b = P \ G * economic_weights
    return SelectionIndex(economic_weights, G, P, b)
end
