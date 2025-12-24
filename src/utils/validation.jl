# Data Validation Utilities
# Functions for validating input data and model specifications

"""
    validate_pedigree_data(animals, sires, dams)

Validate pedigree input data.
"""
function validate_pedigree_data(animals, sires, dams)
    n = length(animals)
    @assert length(sires) == n "Sires must match animals length"
    @assert length(dams) == n "Dams must match animals length"
    @assert length(unique(animals)) == n "Duplicate animal IDs found"
    return true
end

"""
    validate_observations(y, X)

Validate observation and design matrix compatibility.
"""
function validate_observations(y, X)
    n = length(y)
    @assert size(X, 1) == n "X rows must match y length"
    @assert !any(isnan, y) "y contains NaN values"
    @assert !any(isinf, y) "y contains Inf values"
    return true
end

"""
    validate_variance_components(σ²_a, σ²_e; σ²_pe=nothing)

Validate variance components are positive.
"""
function validate_variance_components(σ²_a, σ²_e; σ²_pe=nothing)
    @assert σ²_a > 0 "Genetic variance must be positive"
    @assert σ²_e > 0 "Residual variance must be positive"
    !isnothing(σ²_pe) && @assert σ²_pe >= 0 "PE variance must be non-negative"
    return true
end
