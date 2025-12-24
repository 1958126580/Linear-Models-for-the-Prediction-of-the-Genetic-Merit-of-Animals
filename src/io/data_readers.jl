# Data Reading Utilities
# Functions for reading pedigree, phenotype, and genotype data

"""
    read_pedigree(filename; delimiter=',', animal_col=1, sire_col=2, dam_col=3)

Read pedigree from CSV file.
"""
function read_pedigree(filename::String; delimiter::Char=',',
                       animal_col::Int=1, sire_col::Int=2, dam_col::Int=3,
                       header::Bool=true)
    df = CSV.read(filename, DataFrame, delim=delimiter, header=header)
    
    animals = df[:, animal_col]
    sires = coalesce.(df[:, sire_col], 0)
    dams = coalesce.(df[:, dam_col], 0)
    
    return Pedigree(animals, sires, dams)
end

"""
    read_phenotypes(filename; delimiter=',')

Read phenotype data from CSV file.
"""
function read_phenotypes(filename::String; delimiter::Char=',', header::Bool=true)
    return CSV.read(filename, DataFrame, delim=delimiter, header=header)
end

"""
    read_genotypes(filename; format=:plink)

Read genotype data from file.
"""
function read_genotypes(filename::String; format::Symbol=:matrix)
    if format == :matrix
        data = CSV.read(filename, DataFrame)
        M = Matrix{Float64}(data[:, 2:end])
        animals = data[:, 1]
        snps = names(data)[2:end]
        return GenotypeMatrix(M, animals, snps)
    else
        error("Format $format not yet supported")
    end
end
