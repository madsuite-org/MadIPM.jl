# `_lazy.(ex)` is the broadcast of the dotted expression `ex` without
# materializing it, to hand to `_broadcast_group!`.
struct _LazyBroadcast{B}
    bc::B
end
_lazy(x) = x
Base.Broadcast.broadcasted(::typeof(_lazy), x) = _LazyBroadcast(x)
Base.Broadcast.materialize(x::_LazyBroadcast) = x.bc

# `dest .= src` for every pair `dest => src`, in order, where `src` is a value or
# a `_lazy` broadcast and every `dest` has the same number of columns. The CUDA
# extension runs the group in one kernel, so a pair may read a destination of an
# earlier pair only at the index it writes itself.
_broadcast_group!(pairs::Pair...) = foreach(p -> p.first .= p.second, pairs)

# `@broadcast_group begin ... end` runs a block of broadcast assignments
# (`dest .= ex`, `dest .+= ex`, ...) as one `_broadcast_group!`, with the same
# restriction on reading earlier destinations. With a 1 x batch_size `mask`
# first, `@broadcast_group mask begin ... end` changes only the columns where
# `mask` is 1. Each `dest` and the mask are evaluated once.
macro broadcast_group(block)
    return esc(_broadcast_group_expr(nothing, block))
end
macro broadcast_group(mask, block)
    return esc(_broadcast_group_expr(mask, block))
end

function _broadcast_group_expr(mask, block)
    lines = block isa Expr && block.head === :block ? block.args : [block]
    assigns = filter(ex -> !(ex isa LineNumberNode), lines)
    dests = [gensym(:dest) for _ in assigns]
    m = gensym(:mask)
    pairs = map(zip(assigns, dests)) do (ex, d)
        op = ex isa Expr ? string(ex.head) : ""
        startswith(op, ".") && endswith(op, "=") ||
            throw(ArgumentError("@broadcast_group: expected `dest .= ex` or `dest .op= ex`, got $ex"))
        src = op == ".=" ? ex.args[2] : Expr(:call, Symbol(op[1:end-1]), d, ex.args[2])
        mask === nothing || (src = :(ifelse.($m .== 1, $src, $d)))
        :($d => $_lazy.($src))
    end
    bind = [:($d = $(ex.args[1])) for (ex, d) in zip(assigns, dests)]
    return quote
        $(mask === nothing ? nothing : :($m = $mask))
        $(bind...)
        $_broadcast_group!($(pairs...))
    end
end

abstract type AbstractBatchMPCSolver{T,MT,VT} end

function _madnlp_unsafe_column_wrap(
    mat::MT,
    n,
    shift,
    ::Type{VT},
) where {T,MT<:AbstractMatrix{T},VT<:AbstractVector{T}}
    return unsafe_wrap(VT, pointer(mat, shift), n)
end

function _csc_with_nzval(A::SparseArrays.SparseMatrixCSC, nzval, n)
    return SparseArrays.SparseMatrixCSC(
        n,
        n,
        SparseArrays.getcolptr(A),
        SparseArrays.rowvals(A),
        nzval,
    )
end

function zero_inactive_step!(batch_solver::AbstractBatchMPCSolver{T}) where {T}
    ws = batch_solver.workspace
    @broadcast_group begin
        ws.alpha_p .*= ws.active_mask
        ws.alpha_d .*= ws.active_mask
    end
end

function _build_batch_op(nzVals, nz_map, val_map, coo_I, nrows)
    rows = Vector{Int}(coo_I)
    cols = Vector{Int}(val_map)
    nzm = Vector{Int}(nz_map)
    rowptr, colidx = Models._coo_to_csr(rows, nrows)
    return Models._build_op(nzVals, rows, cols, rowptr, nzm, cols, colidx)
end

function _build_jt_op(
    aug_I,
    aug_J,
    jac_range,
    n_tot,
    nzVals::AbstractMatrix{T},
    aug_csc_map,
) where {T}
    n_jac = length(jac_range)
    coo_I = similar(aug_I, n_jac)
    coo_I .= aug_J[jac_range]
    nz_map = similar(aug_csc_map, n_jac)
    nz_map .= jac_range
    con_map = similar(aug_csc_map, n_jac)
    con_map .= aug_I[jac_range] .- Int32(n_tot)
    return _build_batch_op(nzVals, nz_map, con_map, coo_I, n_tot)
end

function _build_j_op(
    aug_I,
    aug_J,
    jac_range,
    n_tot,
    m,
    nzVals::AbstractMatrix{T},
    aug_csc_map,
) where {T}
    n_jac = length(jac_range)
    coo_I = similar(aug_I, n_jac)
    coo_I .= aug_I[jac_range] .- Int32(n_tot)
    nz_map = similar(aug_csc_map, n_jac)
    nz_map .= jac_range
    var_map = similar(aug_csc_map, n_jac)
    var_map .= aug_J[jac_range]
    return _build_batch_op(nzVals, nz_map, var_map, coo_I, m)
end

function _build_hess_op(
    aug_I,
    aug_J,
    n_tot,
    n_hess,
    nzVals::AbstractMatrix{T},
    aug_csc_map,
) where {T}
    if n_hess == 0
        nz_map = similar(aug_csc_map, 0)
        var_map = similar(aug_csc_map, 0)
        return _build_batch_op(nzVals, nz_map, var_map, similar(aug_I, 0), n_tot)
    end

    hess_range = (n_tot+1):(n_tot+n_hess)
    hess_I = aug_I[hess_range]
    hess_J = aug_J[hess_range]

    offdiag_idx = findall(hess_I .!= hess_J)
    n_hess_sym = n_hess + length(offdiag_idx)

    coo_rows = similar(aug_I, n_hess_sym)
    coo_rows[1:n_hess] .= hess_I
    coo_rows[(n_hess+1):end] .= hess_J[offdiag_idx]

    nz_map = similar(aug_csc_map, n_hess_sym)
    nz_map[1:n_hess] .= hess_range
    nz_map[(n_hess+1):end] .= n_tot .+ offdiag_idx

    var_map = similar(aug_csc_map, n_hess_sym)
    var_map[1:n_hess] .= hess_J
    var_map[(n_hess+1):end] .= hess_I[offdiag_idx]

    return _build_batch_op(nzVals, nz_map, var_map, coo_rows, n_tot)
end

struct BatchVector{T,MT<:AbstractMatrix{T}}
    values::MT
end

MadNLP.full(bv::BatchVector) = bv.values

function BatchVector(
    ::Type{MT},
    ::Type{VT},
    len::Int,
    batch_size::Int,
) where {T,MT<:AbstractMatrix{T},VT<:AbstractVector{T}}
    values = MT(undef, len, batch_size)
    fill!(values, zero(T))
    return BatchVector{T,MT}(values)
end

struct BatchCounters
    k::Vector{Int}              # per-instance iteration count
    start_time::Base.RefValue{Float64}
    init_time::Base.RefValue{Float64}
    total_time::Vector{Float64} # per-instance total solve time
    linear_solver_time::Base.RefValue{Float64}
    eval_function_time::Base.RefValue{Float64}
    obj_cnt::Base.RefValue{Int}
    obj_grad_cnt::Base.RefValue{Int}
    con_cnt::Base.RefValue{Int}
end
BatchCounters(batch_size::Int) = BatchCounters(
    zeros(Int, batch_size),
    Ref(0.0),
    Ref(0.0),
    zeros(Float64, batch_size),
    Ref(0.0),
    Ref(0.0),
    Ref(0),
    Ref(0),
    Ref(0),
)

mutable struct BatchExecutionStats{T,VT<:AbstractVector{T},MT<:AbstractMatrix{T}}
    status::Vector{MadNLP.Status}  # (bs,)
    solution::MT                   # (nvar_nlp, bs)
    objective::VT                  # (bs,)
    constraints::MT                # (ncon, bs)
    dual_feas::VT                  # (bs,)
    primal_feas::VT                # (bs,)
    multipliers::MT                # (ncon, bs)
    multipliers_L::MT              # (nvar_nlp, bs)
    multipliers_U::MT              # (nvar_nlp, bs)
    iter::Vector{Int}              # (bs,)
    total_time::Vector{Float64}    # (bs,)
    batch_cnt::BatchCounters       # solver counters (init_time, ...)
end

function BatchExecutionStats(
    ::Type{MT},
    ::Type{VT},
    nvar_nlp::Int,
    ncon::Int,
    batch_size::Int,
    batch_cnt::BatchCounters = BatchCounters(batch_size),
) where {T,MT<:AbstractMatrix{T},VT<:AbstractVector{T}}
    return BatchExecutionStats{T,VT,MT}(
        fill(MadNLP.INITIAL, batch_size),
        MT(undef, nvar_nlp, batch_size),
        VT(undef, batch_size),
        MT(undef, ncon, batch_size),
        VT(undef, batch_size),
        VT(undef, batch_size),
        MT(undef, ncon, batch_size),
        MT(undef, nvar_nlp, batch_size),
        MT(undef, nvar_nlp, batch_size),
        zeros(Int, batch_size),
        zeros(Float64, batch_size),
        batch_cnt,
    )
end

function Base.getindex(stats::BatchExecutionStats, i::Int)
    return (
        status = stats.status[i],
        solution = view(stats.solution, :, i),
        objective = stats.objective[i],
        constraints = view(stats.constraints, :, i),
        dual_feas = stats.dual_feas[i],
        primal_feas = stats.primal_feas[i],
        multipliers = view(stats.multipliers, :, i),
        multipliers_L = view(stats.multipliers_L, :, i),
        multipliers_U = view(stats.multipliers_U, :, i),
        iter = stats.iter[i],
        total_time = stats.total_time[i],
    )
end

# Combines per-slot reductions of tuples: `ops[i]` reduces slot `i`. A slot can
# itself be a tuple, reduced by a nested `_TupleReduce`.
struct _TupleReduce{Ops}
    ops::Ops
end
(r::_TupleReduce)(a, b) = map((op, x, y) -> op(x, y), r.ops, a, b)

# A reduction over the rows of `srcs`, column by column: `f` maps entry `(i, j)`
# of every source to a tuple, and slot `k` of the tuples is reduced with
# `ops[k]`. Every slot starts from zero: the identity of `+`, and of `max` over
# the nonnegative quantities reduced in the solver. Written with `@rowreduce`.
struct _RowReduce{F,Ops,S<:Tuple}
    f::F
    ops::Ops
    srcs::S
end
Adapt.@adapt_structure _RowReduce
_init(r::_RowReduce) = map(_ -> zero(eltype(first(r.srcs))), r.ops)
_nrows(r::_RowReduce) = size(first(r.srcs), 1)

"""
    @rowreduce for (a, b, ...) in (A, B, ...)
        (op1(ex1), op2(ex2), ...)
    end

The reductions over the rows of the matrices `A, B, ...`, column by column:
slot `k` reduces `exk`, a function of the entries `a, b, ...` of one row, with
`opk`. Evaluated by `@columnwise`.
"""
macro rowreduce(loop)
    Meta.isexpr(loop, :for) || error("@rowreduce: expected a for loop")
    spec, body = loop.args
    vars, srcs = spec.args
    slots = Meta.isexpr(body, :block) ? last(filter(x -> !(x isa LineNumberNode), body.args)) : body
    Meta.isexpr(slots, :tuple) || error("@rowreduce: expected a tuple of reductions op(ex)")
    ops = map(x -> x.args[1], slots.args)
    exs = map(x -> x.args[2], slots.args)
    vars = Meta.isexpr(vars, :tuple) ? vars.args : [vars]
    srcs = Meta.isexpr(srcs, :tuple) ? srcs.args : [srcs]
    f = Expr(:->, Expr(:tuple, vars...), Expr(:tuple, exs...))
    return esc(:(_RowReduce($f, ($(ops...),), ($(srcs...),))))
end

# The value of an argument of `_columnwise!` at column `j`: the reduced tuple of
# a `_RowReduce`, entry `j` of a 1 x batch_size matrix, or the argument itself.
_column(x::AbstractMatrix, j) = @inbounds x[1, j]
_column(x, j) = x

# Stores each field of the named tuple `vals` that `dests` has a matrix for.
_store_column!(dests::NamedTuple{N}, vals::NamedTuple, j) where {N} =
    map((d, v) -> @inbounds(d[1, j] = v), values(dests), values(NamedTuple{N}(vals)))

# `@columnwise` on the CPU: each reduction in one `mapreduce`, then a loop over
# the columns. The CUDA extension does all of it in one kernel.
function _columnwise!(dests::NamedTuple, g, args...)
    vals = map(args) do a
        a isa _RowReduce ? mapreduce(a.f, _TupleReduce(a.ops), a.srcs...; dims = 1, init = _init(a)) : a
    end
    for j in axes(first(dests), 2)
        _store_column!(dests, g(map(v -> _column(v, j), vals)...), j)
    end
    return
end

"""
    @columnwise d1, d2, ... = g(args...)

For every instance `j`, calls `g` with each argument at column `j` (a
`@rowreduce` as its reduced tuple, a 1 x batch_size matrix as its entry `j`,
anything else as is), and stores the fields `d1, d2, ...` of the named tuple it
returns in the 1 x batch_size matrices `d1, d2, ...` (fields named after them,
e.g. `ws.mu_curr` takes field `mu_curr`).
"""
macro columnwise(ex)
    Meta.isexpr(ex, :(=)) && Meta.isexpr(ex.args[2], :call) || error("@columnwise: expected `dests = g(args...)`")
    lhs, rhs = ex.args
    dests = Meta.isexpr(lhs, :tuple) ? lhs.args : [lhs]
    return esc(:(_columnwise!($(Expr(:tuple, Expr(:parameters, dests...))), $(rhs.args...))))
end

# Row `1` of `row`, repeated `nrows` times: a value per instance as a source of
# a `_RowReduce`.
struct _RepeatRows{T,M<:AbstractMatrix{T}} <: AbstractMatrix{T}
    row::M
    nrows::Int
end
Base.size(r::_RepeatRows) = (r.nrows, size(r.row, 2))
Base.@propagate_inbounds Base.getindex(r::_RepeatRows, i::Int, j::Int) = r.row[1, j]
Adapt.@adapt_structure _RepeatRows

# Row `pos[i]` of `src` as row `i`, or `default` where `pos[i] == 0`: the values
# at the bounds of each variable, for broadcasts over the variables. With one
# thread per variable, a variable with both bounds is updated by one thread.
struct _Gathered{T,M<:AbstractMatrix{T},P<:AbstractVector} <: AbstractMatrix{T}
    src::M
    pos::P
    default::T
end
_gather(src::AbstractMatrix{T}, pos, default = zero(T)) where {T} = _Gathered(src, pos, T(default))
Base.size(g::_Gathered) = (length(g.pos), size(g.src, 2))
Base.@propagate_inbounds Base.getindex(g::_Gathered, i::Int, j::Int) =
    (k = g.pos[i]; iszero(k) ? g.default : g.src[k, j])
Base.BroadcastStyle(::Type{<:_Gathered{T,M}}) where {T,M} = Base.BroadcastStyle(M)
Adapt.@adapt_structure _Gathered

# The position of each of the `n` variables among the bounds `ind`, or 0.
function _bound_positions(ind::AbstractVector, n::Int)
    pos = fill!(similar(ind, Int32, n), zero(Int32))
    view(pos, ind) .= Int32(1):Int32(length(ind))
    return pos
end

# The sum of rows `rows[ptr[i]:ptr[i+1]-1]` of `src` as row `i`: the entries of a
# sparse matrix in one format summed into another, one thread per target entry
# and in a fixed order, with no atomics.
struct _SegmentSum{T,M<:AbstractMatrix{T},P<:AbstractVector} <: AbstractMatrix{T}
    src::M
    ptr::P
    rows::P
end
Base.size(s::_SegmentSum) = (length(s.ptr) - 1, size(s.src, 2))
Base.@propagate_inbounds Base.getindex(s::_SegmentSum{T}, i::Int, j::Int) where {T} = begin
    acc = zero(T)
    for p in s.ptr[i]:(s.ptr[i+1]-1)
        acc += s.src[s.rows[p], j]
    end
    return acc
end
Base.BroadcastStyle(::Type{<:_SegmentSum{T,M}}) where {T,M} = Base.BroadcastStyle(M)
Adapt.@adapt_structure _SegmentSum

# The segments for `_SegmentSum` that sum each entry `k` into entry `map[k]` of `n`.
function _segments(map::AbstractVector, n::Integer)
    target = Vector{Int}(map)
    ptr = zeros(Int32, n + 1)
    ptr[1] = 1
    foreach(t -> ptr[t+1] += 1, target)
    cumsum!(ptr, ptr)
    rows = Int32.(sortperm(target))
    return copyto!(similar(map, Int32, n + 1), ptr), copyto!(similar(map, Int32, length(rows)), rows)
end
