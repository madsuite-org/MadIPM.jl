# FIXME: threads/polyester version

struct LoopedBatchLinearSolver{T,VT,LS<:MadNLP.AbstractLinearSolver{T}} <:
       MadNLP.AbstractLinearSolver{T}
    solvers::Vector{LS}
    batch_size::Int
end

@kwdef mutable struct LoopedBatchLinearSolverOptions{OT<:MadNLP.AbstractOptions} <: MadNLP.AbstractOptions
    looped_linear_solver::Type = MadNLP.MumpsSolver
    # options of the solver of each instance, e.g. `mumps_pivtol`
    looped_linear_solver_options::OT = MadNLP.default_options(looped_linear_solver)
end

MadNLP.default_options(::Type{LoopedBatchLinearSolver}) = LoopedBatchLinearSolverOptions()

"""
    batch_linear_solver_options(linear_solver::Type, options)

Return the options of the batch linear solver `linear_solver` built from `options`, and the
options it does not use. Defaults to `default_options(linear_solver)` updated with
`MadNLP.set_options!`; a batch solver whose options are not filled in place (e.g.
`LoopedBatchLinearSolver`, whose options type depends on the solver of its instances) adds a
method.
"""
function batch_linear_solver_options(linear_solver::Type, options)
    opt = MadNLP.default_options(linear_solver)
    return opt, MadNLP.set_options!(opt, options)
end

# The options of the instances' solver (e.g. `mumps_pivtol`) go to each of them, as they would
# to the solver of `MPCSolver`. Their type depends on `looped_linear_solver`, so they are built
# (unless given) once it is set, and the options struct is built from both.
function batch_linear_solver_options(::Type{LoopedBatchLinearSolver}, options)
    remaining = Dict{Symbol,Any}(options)
    opt_instance = pop!(remaining, :looped_linear_solver_options, nothing)
    opt = MadNLP.default_options(LoopedBatchLinearSolver)
    remaining = MadNLP.set_options!(opt, remaining)
    if isnothing(opt_instance)
        opt_instance = MadNLP.default_options(opt.looped_linear_solver)
    end
    remaining = MadNLP.set_options!(opt_instance, remaining)
    return LoopedBatchLinearSolverOptions(opt.looped_linear_solver, opt_instance), remaining
end

function LoopedBatchLinearSolver(
    aug_com,
    nzvals_mat::AbstractMatrix{T},
    n::Int;
    opt::LoopedBatchLinearSolverOptions = LoopedBatchLinearSolverOptions(),
) where {T}
    linear_solver = opt.looped_linear_solver
    per_instance_opt = opt.looped_linear_solver_options
    batch_size = size(nzvals_mat, 2)
    nnz_csc = size(nzvals_mat, 1)
    VT = typeof(similar(nzvals_mat, T, 0))
    individual_solvers = map(1:batch_size) do i
        nzval_i = _madnlp_unsafe_column_wrap(nzvals_mat, nnz_csc, (i - 1) * nnz_csc + 1, VT)
        csc_i = _csc_with_nzval(aug_com, nzval_i, n)
        linear_solver(csc_i; opt = per_instance_opt)
    end
    LoopedBatchLinearSolver{T,VT,eltype(individual_solvers)}(individual_solvers, batch_size)
end

function is_factorized!(
    failed_local_buffer::Vector{Int32},
    batch_linear_solver::LoopedBatchLinearSolver,
    factor_view::BatchView,
)
    nfailed = 0
    @inbounds for j = 1:factor_view.n
        if !is_factorized(batch_linear_solver.solvers[factor_view.local_to_root[j]])
            nfailed += 1
            failed_local_buffer[nfailed] = j
        end
    end
    return nfailed
end

function factorize_active!(s::LoopedBatchLinearSolver, factor_view::BatchView)
    @inbounds for j = 1:factor_view.n
        MadNLP.factorize!(s.solvers[factor_view.local_to_root[j]])
    end
    return
end

function solve_active!(
    s::LoopedBatchLinearSolver{T,VT},
    rhs::AbstractMatrix{T},
    active::BatchView,
) where {T,VT}
    na = local_batch_size(active)
    na == 0 && return
    n = size(rhs, 1)
    # instances keep their columns: the active ones are not compacted
    @inbounds for j = 1:na
        r = Int(active.local_to_root[j])
        rhs_j = _madnlp_unsafe_column_wrap(rhs, n, (r - 1) * n + 1, VT)
        MadNLP.solve_linear_system!(s.solvers[r], rhs_j)
    end
    return
end
is_factorized!(::Vector{Int32}, ::MadNLP.AbstractLinearSolver, ::BatchView) = 0
