# =============================================================================
# Inbreeding Coefficient Computation
# =============================================================================
#
# This file implements efficient algorithms for computing inbreeding
# coefficients from pedigree data.
#
# Inbreeding coefficient F_i is defined as:
# - The probability that two alleles at any locus in individual i are
#   identical by descent (IBD)
# - Equivalently: F_i = a_ii - 1, where a_ii is the diagonal of A matrix
#
# Algorithms implemented:
# 1. Meuwissen & Luo (1992) - O(n) for sorted pedigrees
# 2. Tabular method - O(n²) but computes full A
# 3. Quaas & Pollak (1980) - Path-based recursive
#
# Reference: Mrode & Pocrnic (2024), Chapter 2, Section 2.3
#            Meuwissen & Luo (1992), "Computing inbreeding coefficients
#            in large populations"
# =============================================================================

"""
    compute_inbreeding!(ped::Pedigree; method::Symbol=:meuwissen_luo)

Compute inbreeding coefficients for all animals in the pedigree.

Updates the `ped.inbreeding` field in place.

# Methods
- `:meuwissen_luo`: Meuwissen & Luo (1992) algorithm - O(n)
- `:tabular`: Compute from A matrix diagonal - O(n²)
- `:path`: Path-based recursive method

# Arguments
- `ped::Pedigree`: Pedigree structure
- `method::Symbol`: Algorithm to use

# Example
```julia
ped = Pedigree([
    (1, 0, 0),
    (2, 0, 0),
    (3, 1, 2),
    (4, 1, 2),
    (5, 3, 4),  # Inbred: parents are full sibs
])

compute_inbreeding!(ped)
println(ped.inbreeding[5])  # F = 0.25 (parents share 50% genes)
```

# Reference
Mrode & Pocrnic (2024), Chapter 2
"""
function compute_inbreeding!(ped::Pedigree; method::Symbol=:meuwissen_luo)
    if !ped.sorted
        sort_pedigree!(ped)
    end

    if method == :meuwissen_luo
        compute_inbreeding_meuwissen_luo!(ped)
    elseif method == :tabular
        compute_inbreeding_tabular!(ped)
    elseif method == :path
        compute_inbreeding_path!(ped)
    else
        error("Unknown method: $method")
    end

    return ped.inbreeding
end

"""
    compute_inbreeding_meuwissen_luo!(ped::Pedigree)

Compute inbreeding using Meuwissen & Luo (1992) algorithm.

This is the most efficient algorithm for large pedigrees, with O(n)
time complexity for pedigrees sorted by birth date.

# Algorithm
The algorithm uses the relationship:
    F_i = 0.5 * a_sd - 0.5

where a_sd is the relationship between sire s and dam d of animal i.

It efficiently computes a_sd by tracing through the pedigree using
the decomposition A = TDT', where:
- T is a lower triangular matrix with 1s on diagonal
- D is diagonal matrix of Mendelian sampling variances

# Implementation Details
Uses a working vector to accumulate contributions from ancestors,
avoiding explicit storage of the full A or T matrices.

# Reference
Meuwissen, T.H.E. & Luo, Z. (1992). "Computing inbreeding coefficients
in large populations." Genetics Selection Evolution, 24, 305-313.
Mrode & Pocrnic (2024), Chapter 2, Section 2.3
"""
function compute_inbreeding_meuwissen_luo!(ped::Pedigree)
    n = ped.n
    F = zeros(n)  # Inbreeding coefficients

    # L is a working vector for computing contributions
    L = zeros(n)

    for i in 1:n
        s = ped.sires[i]
        d = ped.dams[i]

        # Compute Mendelian sampling variance
        if s == 0 && d == 0
            d_i = 1.0
            F_s = 0.0
            F_d = 0.0
        elseif s == 0
            d_i = 0.75 - 0.25 * F[d]
            F_s = 0.0
            F_d = F[d]
        elseif d == 0
            d_i = 0.75 - 0.25 * F[s]
            F_s = F[s]
            F_d = 0.0
        else
            d_i = 0.5 - 0.25 * (F[s] + F[d])
            F_s = F[s]
            F_d = F[d]
        end

        # Compute inbreeding coefficient
        # F_i = -0.5 + 0.5 * a_sd where a_sd = relationship between parents
        if s == 0 || d == 0
            F[i] = 0.0
        else
            # Compute relationship between sire and dam
            # Use the fact that a_sd = Σ_k L_sk * d_k * L_dk
            a_sd = compute_relationship_ml(ped, s, d, F, L)
            F[i] = 0.5 * a_sd
        end
    end

    ped.inbreeding = F
    return F
end

"""
    compute_relationship_ml(ped::Pedigree, i::Int, j::Int, F::Vector{Float64}, L::Vector{Float64})

Helper function to compute relationship between two animals for Meuwissen-Luo algorithm.

Uses efficient ancestor tracing without building full matrices.
"""
function compute_relationship_ml(ped::Pedigree, i::Int, j::Int, F::Vector{Float64}, L::Vector{Float64})
    if i == j
        return 1.0 + F[i]
    end

    # Ensure i < j (j is the younger animal)
    if i > j
        i, j = j, i
    end

    # Initialize working vector
    fill!(L, 0.0)
    L[j] = 1.0

    # Trace back through ancestors
    a = 0.0
    for k in j:-1:1
        if L[k] != 0.0
            s_k = ped.sires[k]
            d_k = ped.dams[k]

            if k == i
                a += L[k]
            end

            if s_k > 0
                L[s_k] += 0.5 * L[k]
                if s_k == i
                    a += 0.5 * L[k]
                end
            end

            if d_k > 0
                L[d_k] += 0.5 * L[k]
                if d_k == i
                    a += 0.5 * L[k]
                end
            end
        end
    end

    return a
end

"""
    compute_inbreeding_tabular!(ped::Pedigree)

Compute inbreeding from diagonal of A matrix.

This method computes the full relationship matrix, which is O(n²) but
provides all pairwise relationships as a byproduct.

F_i = A_ii - 1

# Reference
Henderson (1976)
Mrode & Pocrnic (2024), Chapter 2
"""
function compute_inbreeding_tabular!(ped::Pedigree)
    A = relationship_matrix_tabular(ped)
    ped.inbreeding = [A[i, i] - 1.0 for i in 1:ped.n]
    return ped.inbreeding
end

"""
    compute_inbreeding_path!(ped::Pedigree)

Compute inbreeding using path-based method.

This method traces all paths from parents to common ancestors.
Useful for understanding the genetic basis of inbreeding.

# Formula
F_i = Σ (0.5)^(n₁+n₂+1) * (1 + F_A)

where n₁ and n₂ are path lengths from each parent to common ancestor A.

# Reference
Wright (1922), "Coefficients of inbreeding and relationship"
Mrode & Pocrnic (2024), Chapter 2
"""
function compute_inbreeding_path!(ped::Pedigree)
    n = ped.n
    F = zeros(n)

    for i in 1:n
        s = ped.sires[i]
        d = ped.dams[i]

        if s != 0 && d != 0
            # Find common ancestors and compute path contributions
            F[i] = compute_inbreeding_paths(ped, s, d, F)
        end
    end

    ped.inbreeding = F
    return F
end

"""
    compute_inbreeding_paths(ped::Pedigree, s::Int, d::Int, F::Vector{Float64})

Compute inbreeding by tracing paths from sire and dam to common ancestors.
"""
function compute_inbreeding_paths(ped::Pedigree, s::Int, d::Int, F::Vector{Float64})
    # Get all ancestors of sire with path lengths
    sire_ancestors = Dict{Int, Vector{Int}}()  # ancestor => [path lengths]
    trace_ancestors_with_paths!(ped, s, 0, sire_ancestors)

    # Get all ancestors of dam with path lengths
    dam_ancestors = Dict{Int, Vector{Int}}()
    trace_ancestors_with_paths!(ped, d, 0, dam_ancestors)

    # Find common ancestors and sum contributions
    inbreeding = 0.0

    for (ancestor, sire_paths) in sire_ancestors
        if haskey(dam_ancestors, ancestor)
            dam_paths = dam_ancestors[ancestor]

            # Contribution from each pair of paths
            for sp in sire_paths
                for dp in dam_paths
                    inbreeding += 0.5^(sp + dp + 1) * (1.0 + F[ancestor])
                end
            end
        end
    end

    return inbreeding
end

"""
    trace_ancestors_with_paths!(ped::Pedigree, animal::Int, depth::Int, ancestors::Dict{Int, Vector{Int}})

Recursively trace ancestors and record path lengths.
"""
function trace_ancestors_with_paths!(ped::Pedigree, animal::Int, depth::Int, ancestors::Dict{Int, Vector{Int}})
    if animal == 0
        return
    end

    # Record this animal as an ancestor at current depth
    if haskey(ancestors, animal)
        push!(ancestors[animal], depth)
    else
        ancestors[animal] = [depth]
    end

    # Recurse to parents
    s = ped.sires[animal]
    d = ped.dams[animal]

    trace_ancestors_with_paths!(ped, s, depth + 1, ancestors)
    trace_ancestors_with_paths!(ped, d, depth + 1, ancestors)
end

"""
    inbreeding_coefficient(ped::Pedigree, animal)

Get inbreeding coefficient for a specific animal.

Computes inbreeding if not already done.

# Arguments
- `ped::Pedigree`: The pedigree
- `animal`: Animal identifier

# Returns
- `Float64`: Inbreeding coefficient F

# Example
```julia
F = inbreeding_coefficient(ped, 5)  # Get F for animal 5
```
"""
function inbreeding_coefficient(ped::Pedigree, animal)
    idx = haskey(ped.id_map, animal) ? ped.id_map[animal] : animal

    if any(isnan, ped.inbreeding)
        compute_inbreeding!(ped)
    end

    return ped.inbreeding[idx]
end

"""
    inbreeding_depression(ped::Pedigree, phenotypes::Vector{Float64};
                         trait_mean::Float64=0.0)

Estimate inbreeding depression from phenotypic data.

Fits linear regression: y = μ + b*F + e
where b is the inbreeding depression coefficient.

# Arguments
- `ped::Pedigree`: The pedigree
- `phenotypes::Vector{Float64}`: Phenotypic values
- `trait_mean::Float64`: Optional trait mean adjustment

# Returns
- `NamedTuple`: (coefficient, se, r_squared, p_value)

# Reference
Mrode & Pocrnic (2024), Chapter 2
"""
function inbreeding_depression(ped::Pedigree, phenotypes::Vector{Float64};
                              trait_mean::Float64=0.0)
    @assert length(phenotypes) == ped.n "Phenotype vector length must match pedigree size"

    if any(isnan, ped.inbreeding)
        compute_inbreeding!(ped)
    end

    F = ped.inbreeding
    y = phenotypes .- trait_mean

    # Fit linear regression: y = a + b*F
    n = length(y)
    F_mean = mean(F)
    y_mean = mean(y)

    # Coefficient
    numerator = sum((F .- F_mean) .* (y .- y_mean))
    denominator = sum((F .- F_mean).^2)
    b = numerator / denominator
    a = y_mean - b * F_mean

    # Predictions and residuals
    y_pred = a .+ b .* F
    residuals = y .- y_pred

    # R² and statistics
    SS_total = sum((y .- y_mean).^2)
    SS_residual = sum(residuals.^2)
    r_squared = 1.0 - SS_residual / SS_total

    # Standard error of b
    se_b = sqrt(SS_residual / (n - 2) / denominator)

    # t-statistic and p-value
    t_stat = b / se_b
    # Approximate p-value using normal distribution for large n
    p_value = 2 * (1 - cdf(Normal(0, 1), abs(t_stat)))

    return (
        coefficient = b,
        intercept = a,
        se = se_b,
        r_squared = r_squared,
        t_statistic = t_stat,
        p_value = p_value
    )
end

"""
    effective_population_size(ped::Pedigree; method::Symbol=:inbreeding)

Estimate effective population size (Ne) from pedigree.

# Methods
- `:inbreeding`: Ne = 1/(2ΔF) where ΔF is rate of inbreeding
- `:variance`: Based on variance in family sizes

# Reference
Falconer & Mackay (1996), "Introduction to Quantitative Genetics"
"""
function effective_population_size(ped::Pedigree; method::Symbol=:inbreeding)
    if any(isnan, ped.inbreeding)
        compute_inbreeding!(ped)
    end

    F = ped.inbreeding
    generations = ped.generation

    if method == :inbreeding
        # Compute rate of inbreeding per generation
        max_gen = maximum(generations)

        if max_gen < 2
            return Inf
        end

        # Average inbreeding by generation
        F_by_gen = Dict{Int, Vector{Float64}}()
        for i in 1:ped.n
            gen = generations[i]
            if haskey(F_by_gen, gen)
                push!(F_by_gen[gen], F[i])
            else
                F_by_gen[gen] = [F[i]]
            end
        end

        # Calculate ΔF between generations
        sorted_gens = sort(collect(keys(F_by_gen)))
        if length(sorted_gens) < 2
            return Inf
        end

        # Use regression of ln(1-F) on generation
        gens = Float64[]
        mean_F = Float64[]
        for g in sorted_gens
            if length(F_by_gen[g]) > 0
                push!(gens, Float64(g))
                push!(mean_F, mean(F_by_gen[g]))
            end
        end

        # ΔF = (F_t - F_{t-1}) / (1 - F_{t-1})
        if length(mean_F) >= 2
            delta_F_values = Float64[]
            for i in 2:length(mean_F)
                denom = 1.0 - mean_F[i-1]
                if denom > 0.01
                    push!(delta_F_values, (mean_F[i] - mean_F[i-1]) / denom)
                end
            end

            if !isempty(delta_F_values)
                ΔF = mean(delta_F_values)
                if ΔF > 0
                    return 1.0 / (2.0 * ΔF)
                end
            end
        end

        return Inf
    else
        error("Unknown method: $method")
    end
end

"""
    average_inbreeding(ped::Pedigree; generation::Union{Int, Nothing}=nothing)

Compute average inbreeding coefficient.

# Arguments
- `ped::Pedigree`: The pedigree
- `generation::Union{Int, Nothing}`: Specific generation or all generations

# Returns
- `Float64`: Average inbreeding coefficient
"""
function average_inbreeding(ped::Pedigree; generation::Union{Int, Nothing}=nothing)
    if any(isnan, ped.inbreeding)
        compute_inbreeding!(ped)
    end

    if isnothing(generation)
        return mean(ped.inbreeding)
    else
        indices = findall(g -> g == generation, ped.generation)
        return mean(ped.inbreeding[indices])
    end
end

"""
    inbreeding_by_generation(ped::Pedigree)

Compute average inbreeding coefficient for each generation.

# Returns
- `Dict{Int, Float64}`: Generation => average inbreeding
"""
function inbreeding_by_generation(ped::Pedigree)
    if any(isnan, ped.inbreeding)
        compute_inbreeding!(ped)
    end

    result = Dict{Int, Float64}()
    F_by_gen = Dict{Int, Vector{Float64}}()

    for i in 1:ped.n
        gen = ped.generation[i]
        if haskey(F_by_gen, gen)
            push!(F_by_gen[gen], ped.inbreeding[i])
        else
            F_by_gen[gen] = [ped.inbreeding[i]]
        end
    end

    for (gen, F_vals) in F_by_gen
        result[gen] = mean(F_vals)
    end

    return result
end
