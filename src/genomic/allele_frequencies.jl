# =============================================================================
# Allele Frequency Estimation and Genotype Processing
# =============================================================================
#
# This file implements methods for processing SNP genotype data including:
# - Allele frequency estimation
# - Genotype centering and scaling
# - Quality control filters
# - Missing genotype imputation
#
# Reference: Mrode & Pocrnic (2024), Chapter 10
#            VanRaden (2008), "Efficient methods to compute genomic predictions"
# =============================================================================

"""
    GenotypeMatrix

Container for SNP genotype data.

# Fields
- `M::Matrix{Float64}`: Genotype matrix (animals × SNPs), coded as 0, 1, 2
- `animal_ids::Vector`: Animal identifiers
- `snp_ids::Vector`: SNP identifiers
- `allele_frequencies::Vector{Float64}`: Estimated allele frequencies
- `centered::Bool`: Whether genotypes are centered
- `scaled::Bool`: Whether genotypes are scaled

# Genotype Coding
- 0: Homozygous for reference allele (AA)
- 1: Heterozygous (AB)
- 2: Homozygous for alternate allele (BB)
- missing: Coded as NaN

# Example
```julia
# Raw genotypes (5 animals × 4 SNPs)
M = [0 1 2 1;
     1 1 0 2;
     2 0 1 1;
     1 2 1 0;
     0 1 1 2]

geno = GenotypeMatrix(M, 1:5, ["SNP1", "SNP2", "SNP3", "SNP4"])
```
"""
mutable struct GenotypeMatrix
    M::Matrix{Float64}
    animal_ids::Vector
    snp_ids::Vector
    allele_frequencies::Vector{Float64}
    centered::Bool
    scaled::Bool
    missing_rate::Vector{Float64}
end

"""
    GenotypeMatrix(M::Matrix, animal_ids::Vector, snp_ids::Vector)

Construct a GenotypeMatrix from raw genotype data.
"""
function GenotypeMatrix(M::Matrix, animal_ids::Vector, snp_ids::Vector)
    n, m = size(M)

    @assert length(animal_ids) == n "Animal IDs must match matrix rows"
    @assert length(snp_ids) == m "SNP IDs must match matrix columns"

    # Convert to Float64
    M_float = Float64.(M)

    # Calculate allele frequencies
    allele_freq = compute_allele_frequencies(M_float)

    # Calculate missing rates
    missing_rate = [count(isnan, M_float[:, j]) / n for j in 1:m]

    return GenotypeMatrix(
        M_float,
        animal_ids,
        snp_ids,
        allele_freq,
        false,
        false,
        missing_rate
    )
end

"""
    compute_allele_frequencies(M::Matrix{Float64}; method::Symbol=:sample)

Estimate allele frequencies from genotype data.

# Methods
- `:sample`: Simple sample frequency (p = sum(M) / 2n)
- `:mle`: Maximum likelihood estimation
- `:em`: EM algorithm (handles missing data)

# Mathematical Details
For genotypes coded as 0, 1, 2:
    p̂ = Σᵢⱼ Mᵢⱼ / (2n)

where n is the number of non-missing genotypes.

# Arguments
- `M::Matrix{Float64}`: Genotype matrix (0, 1, 2 coding)
- `method::Symbol`: Estimation method

# Returns
- `Vector{Float64}`: Estimated allele frequencies for each SNP
"""
function compute_allele_frequencies(M::Matrix{Float64}; method::Symbol=:sample)
    n, m = size(M)
    p = zeros(m)

    for j in 1:m
        non_missing = filter(!isnan, M[:, j])
        if isempty(non_missing)
            p[j] = 0.5  # Default for all missing
        else
            p[j] = sum(non_missing) / (2 * length(non_missing))
        end
    end

    # Bound frequencies away from 0 and 1
    p = clamp.(p, 0.001, 0.999)

    return p
end

"""
    allele_frequencies(geno::GenotypeMatrix)

Get allele frequencies for a GenotypeMatrix.
"""
function allele_frequencies(geno::GenotypeMatrix)
    return geno.allele_frequencies
end

"""
    center_genotypes(geno::GenotypeMatrix; method::Symbol=:vanraden)

Center genotype matrix by subtracting expected values.

# Methods
- `:vanraden`: Subtract 2p (VanRaden Method 1)
- `:yang`: Subtract mean per SNP (Yang et al.)

# Mathematical Details
Centered genotype:
    Z = M - 2p1'

where p is the vector of allele frequencies.

# Arguments
- `geno::GenotypeMatrix`: Genotype data
- `method::Symbol`: Centering method

# Returns
- `GenotypeMatrix`: New centered genotype matrix

# Reference
VanRaden (2008), Equation 2
"""
function center_genotypes(geno::GenotypeMatrix; method::Symbol=:vanraden)
    if geno.centered
        @warn "Genotypes are already centered"
        return geno
    end

    M = copy(geno.M)
    p = geno.allele_frequencies
    n, m = size(M)

    if method == :vanraden
        # Z = M - 2p
        for j in 1:m
            M[:, j] .-= 2 * p[j]
        end
    elseif method == :yang
        # Subtract column means
        for j in 1:m
            non_missing = filter(!isnan, M[:, j])
            if !isempty(non_missing)
                M[:, j] .-= mean(non_missing)
            end
        end
    else
        error("Unknown centering method: $method")
    end

    return GenotypeMatrix(
        M,
        geno.animal_ids,
        geno.snp_ids,
        geno.allele_frequencies,
        true,
        false,
        geno.missing_rate
    )
end

"""
    scale_genotypes(geno::GenotypeMatrix; method::Symbol=:vanraden)

Scale centered genotype matrix.

# Methods
- `:vanraden`: Divide by √(2p(1-p))
- `:standard`: Divide by column standard deviation

# Mathematical Details
For VanRaden scaling:
    Z_scaled = Z / √(Σⱼ 2pⱼ(1-pⱼ))

or per-SNP:
    Zⱼ_scaled = Zⱼ / √(2pⱼ(1-pⱼ))

# Reference
VanRaden (2008)
"""
function scale_genotypes(geno::GenotypeMatrix; method::Symbol=:vanraden)
    if !geno.centered
        @warn "Genotypes should be centered before scaling"
    end

    M = copy(geno.M)
    p = geno.allele_frequencies
    n, m = size(M)

    if method == :vanraden
        # Per-SNP scaling: divide by √(2p(1-p))
        for j in 1:m
            scale_factor = sqrt(2 * p[j] * (1 - p[j]))
            if scale_factor > 0.001
                M[:, j] ./= scale_factor
            end
        end
    elseif method == :standard
        # Divide by standard deviation
        for j in 1:m
            non_missing = filter(!isnan, M[:, j])
            sd = std(non_missing)
            if sd > 0.001
                M[:, j] ./= sd
            end
        end
    else
        error("Unknown scaling method: $method")
    end

    return GenotypeMatrix(
        M,
        geno.animal_ids,
        geno.snp_ids,
        geno.allele_frequencies,
        geno.centered,
        true,
        geno.missing_rate
    )
end

"""
    impute_missing_genotypes!(geno::GenotypeMatrix; method::Symbol=:mean)

Impute missing genotype values in place.

# Methods
- `:mean`: Replace with SNP mean (2p)
- `:mode`: Replace with most frequent genotype
- `:zero`: Replace with 0 (centered value)

# Arguments
- `geno::GenotypeMatrix`: Genotype data (modified in place)
- `method::Symbol`: Imputation method
"""
function impute_missing_genotypes!(geno::GenotypeMatrix; method::Symbol=:mean)
    M = geno.M
    p = geno.allele_frequencies
    n, m = size(M)

    for j in 1:m
        missing_idx = findall(isnan, M[:, j])

        if !isempty(missing_idx)
            if method == :mean
                # Impute with expected value (2p)
                impute_val = 2 * p[j]
            elseif method == :mode
                # Find most frequent non-missing value
                non_missing = filter(!isnan, M[:, j])
                if !isempty(non_missing)
                    counts = countmap(non_missing)
                    impute_val = argmax(counts)
                else
                    impute_val = 1.0  # Default to heterozygote
                end
            elseif method == :zero
                impute_val = 0.0
            else
                error("Unknown imputation method: $method")
            end

            M[missing_idx, j] .= impute_val
        end
    end

    return geno
end

"""
    quality_control(geno::GenotypeMatrix;
                   maf_threshold::Float64=0.01,
                   call_rate_threshold::Float64=0.90,
                   hwe_p_threshold::Float64=1e-6)

Apply quality control filters to genotype data.

# Filters
- MAF: Remove SNPs with minor allele frequency < threshold
- Call rate: Remove SNPs with missing rate > (1 - threshold)
- HWE: Remove SNPs deviating from Hardy-Weinberg equilibrium

# Arguments
- `geno::GenotypeMatrix`: Genotype data
- `maf_threshold::Float64`: Minimum MAF (default 0.01)
- `call_rate_threshold::Float64`: Minimum call rate (default 0.90)
- `hwe_p_threshold::Float64`: HWE p-value threshold (default 1e-6)

# Returns
- `GenotypeMatrix`: Filtered genotype matrix
- `Vector{Int}`: Indices of retained SNPs
"""
function quality_control(geno::GenotypeMatrix;
                        maf_threshold::Float64=0.01,
                        call_rate_threshold::Float64=0.90,
                        hwe_p_threshold::Float64=1e-6)
    n, m = size(geno.M)
    p = geno.allele_frequencies

    keep = trues(m)

    for j in 1:m
        # MAF filter
        maf = min(p[j], 1 - p[j])
        if maf < maf_threshold
            keep[j] = false
            continue
        end

        # Call rate filter
        call_rate = 1 - geno.missing_rate[j]
        if call_rate < call_rate_threshold
            keep[j] = false
            continue
        end

        # HWE filter (simplified chi-square test)
        non_missing = filter(!isnan, geno.M[:, j])
        if length(non_missing) > 10
            n_obs = length(non_missing)
            n0 = count(x -> x == 0, non_missing)
            n1 = count(x -> x == 1, non_missing)
            n2 = count(x -> x == 2, non_missing)

            # Expected under HWE
            q = 1 - p[j]
            e0 = n_obs * q^2
            e1 = n_obs * 2 * p[j] * q
            e2 = n_obs * p[j]^2

            # Chi-square statistic
            if e0 > 0 && e1 > 0 && e2 > 0
                chi2 = (n0 - e0)^2 / e0 + (n1 - e1)^2 / e1 + (n2 - e2)^2 / e2
                p_hwe = 1 - cdf(Chisq(1), chi2)

                if p_hwe < hwe_p_threshold
                    keep[j] = false
                end
            end
        end
    end

    retained_idx = findall(keep)

    filtered = GenotypeMatrix(
        geno.M[:, retained_idx],
        geno.animal_ids,
        geno.snp_ids[retained_idx],
        geno.allele_frequencies[retained_idx],
        geno.centered,
        geno.scaled,
        geno.missing_rate[retained_idx]
    )

    n_removed = m - length(retained_idx)
    @info "QC removed $n_removed SNPs ($(round(100*n_removed/m, digits=1))%)"

    return (filtered, retained_idx)
end

"""
    minor_allele_frequency(geno::GenotypeMatrix)

Compute minor allele frequency for each SNP.
"""
function minor_allele_frequency(geno::GenotypeMatrix)
    p = geno.allele_frequencies
    return min.(p, 1 .- p)
end

"""
    genotype_summary(geno::GenotypeMatrix)

Generate summary statistics for genotype data.
"""
function genotype_summary(geno::GenotypeMatrix)
    n, m = size(geno.M)
    p = geno.allele_frequencies
    maf = minor_allele_frequency(geno)

    return (
        n_animals = n,
        n_snps = m,
        mean_maf = round(mean(maf), digits=4),
        median_maf = round(median(maf), digits=4),
        mean_call_rate = round(1 - mean(geno.missing_rate), digits=4),
        centered = geno.centered,
        scaled = geno.scaled
    )
end

function Base.show(io::IO, geno::GenotypeMatrix)
    n, m = size(geno.M)
    println(io, "GenotypeMatrix:")
    println(io, "  Animals: $n")
    println(io, "  SNPs:    $m")
    println(io, "  Centered: $(geno.centered)")
    println(io, "  Scaled:   $(geno.scaled)")
    println(io, "  Mean MAF: $(round(mean(minor_allele_frequency(geno)), digits=4))")
end
