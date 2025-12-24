# Data Writing Utilities

"""
    write_pedigree(ped::Pedigree, filename; delimiter=',')

Write pedigree to CSV file.
"""
function write_pedigree(ped::Pedigree, filename::String; delimiter::Char=',')
    df = to_dataframe(ped)
    CSV.write(filename, df, delim=delimiter)
end

"""
    write_solutions(solution::ModelSolution, filename; delimiter=',')

Write model solutions to CSV file.
"""
function write_solutions(solution::ModelSolution, filename::String; delimiter::Char=',')
    n = length(solution.breeding_values)
    df = DataFrame(
        animal = 1:n,
        ebv = solution.breeding_values,
        reliability = isempty(solution.reliabilities) ? fill(NaN, n) : solution.reliabilities
    )
    CSV.write(filename, df, delim=delimiter)
end
