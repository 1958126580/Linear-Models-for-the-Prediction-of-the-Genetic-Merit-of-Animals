# Simulation Utilities for Testing and Examples

"""
    simulate_pedigree(n_founders, n_generations, n_offspring)

Simulate a simple pedigree structure.
"""
function simulate_pedigree(n_founders::Int, n_generations::Int, n_offspring::Int)
    animals = Int[]
    sires = Int[]
    dams = Int[]
    
    # Add founders
    for i in 1:n_founders
        push!(animals, i)
        push!(sires, 0)
        push!(dams, 0)
    end
    
    # Generate offspring
    animal_id = n_founders
    for gen in 1:n_generations
        current_animals = copy(animals)
        n_parents = length(current_animals)
        
        for _ in 1:n_offspring
            animal_id += 1
            sire = rand(1:n_parents)
            dam = rand(1:n_parents)
            while dam == sire && n_parents > 1
                dam = rand(1:n_parents)
            end
            push!(animals, animal_id)
            push!(sires, current_animals[sire])
            push!(dams, current_animals[dam])
        end
    end
    
    return Pedigree(animals, sires, dams)
end

"""
    simulate_phenotypes(n, μ, σ²_a, σ²_e, A)

Simulate phenotypic observations.
"""
function simulate_phenotypes(n::Int, μ::Float64, σ²_a::Float64, σ²_e::Float64, A::Matrix)
    # Genetic effects: a ~ N(0, Aσ²_a)
    L = cholesky(Symmetric(A)).L
    a = sqrt(σ²_a) * L * randn(n)
    
    # Residuals: e ~ N(0, Iσ²_e)
    e = sqrt(σ²_e) * randn(n)
    
    # Phenotypes
    y = μ .+ a .+ e
    
    return (y=y, a=a, e=e)
end

"""
    simulate_genotypes(n_animals, n_snps; maf_min=0.05)

Simulate SNP genotype data.
"""
function simulate_genotypes(n_animals::Int, n_snps::Int; maf_min::Float64=0.05)
    M = zeros(n_animals, n_snps)
    
    for j in 1:n_snps
        p = rand() * (0.5 - maf_min) + maf_min
        for i in 1:n_animals
            M[i, j] = sum(rand(2) .< p)
        end
    end
    
    return M
end
