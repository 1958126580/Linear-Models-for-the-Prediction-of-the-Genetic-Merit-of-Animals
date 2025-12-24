# Output Formatting Utilities

"""
    format_results(solution::ModelSolution; digits=4)

Format model results for display.
"""
function format_results(solution::ModelSolution; digits::Int=4)
    # Format fixed effects
    println("Fixed Effects:")
    for (i, β) in enumerate(solution.fixed_effects)
        println("  β[$i] = $(round(β, digits=digits))")
    end
    
    # Format breeding values summary
    if !isempty(solution.breeding_values)
        println("\nBreeding Values Summary:")
        println("  Mean: $(round(mean(solution.breeding_values), digits=digits))")
        println("  Std:  $(round(std(solution.breeding_values), digits=digits))")
        println("  Min:  $(round(minimum(solution.breeding_values), digits=digits))")
        println("  Max:  $(round(maximum(solution.breeding_values), digits=digits))")
    end
end

"""
    format_variance_components(vc::VarianceComponents; digits=4)

Format variance components for display.
"""
function format_variance_components(vc::VarianceComponents; digits::Int=4)
    println("Variance Components:")
    println("  σ²_a = $(round(vc.σ²_a isa Number ? vc.σ²_a : vc.σ²_a[1,1], digits=digits))")
    println("  σ²_e = $(round(vc.σ²_e isa Number ? vc.σ²_e : vc.σ²_e[1,1], digits=digits))")
    println("  h²   = $(round(heritability(vc), digits=digits))")
end
