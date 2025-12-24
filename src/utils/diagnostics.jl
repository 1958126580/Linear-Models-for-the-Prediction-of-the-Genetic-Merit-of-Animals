# Model Diagnostics Utilities

"""
    check_convergence(conv::ConvergenceInfo; strict=true)

Check if solver converged and provide diagnostics.
"""
function check_convergence(conv::ConvergenceInfo; strict::Bool=true)
    if !conv.converged && strict
        @warn "Solver did not converge. Final residual: $(conv.final_residual)"
    end
    return conv.converged
end

"""
    numerical_stability(mme::MMESystem)

Check numerical stability of MME system.
"""
function numerical_stability(mme::MMESystem)
    C = mme.C
    cond_num = isa(C, SparseMatrixCSC) ? NaN : cond(Matrix(C))
    return (
        condition_number = cond_num,
        is_stable = isnan(cond_num) || cond_num < 1e12
    )
end
