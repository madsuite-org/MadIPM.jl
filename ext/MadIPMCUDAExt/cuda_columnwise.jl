# `@columnwise` on CUDA: one kernel with one block per column. Each thread
# reduces a strided part of the rows of every `@rowreduce` argument into a
# tuple; the block then reduces the tuples (warp shuffles, then one
# shared-memory round), and its first thread computes and stores the results.
# With too few columns to fill the device, each column is split into parts, one
# block each, whose accumulators a second kernel combines.

# Shuffles move one value each, not tuples. Helpers like these and `_row` keep
# reassigned loop variables out of closures, where they would be boxed.
@inline _shfl_down(acc::Tuple, offset) = map(v -> _shfl_down(v, offset), acc)
@inline _shfl_down(v, offset) = shfl_down_sync(0xffffffff, v, offset)
@inline _shfl_down(::Nothing, offset) = nothing

@inline _warp_reduce(r, acc) = begin
    offset = 16
    while offset > 0
        acc = r(acc, _shfl_down(acc, offset))
        offset >>= 1
    end
    return acc
end

# Entry `(i, j)` of every source.
@inline _row(srcs, i, j) = map(s -> @inbounds(s[i, j]), srcs)

# Per argument: its accumulator (`nothing` for one that is not reduced), how
# row `i` adds to it, how two of them combine, and its value at column `j`.
@inline _acc_init(a::MadIPM._RowReduce) = MadIPM._init(a)
@inline _acc_init(a) = nothing
@inline _add_row(a::MadIPM._RowReduce, acc, i, j) =
    i <= MadIPM._nrows(a) ? MadIPM._TupleReduce(a.ops)(acc, a.f(_row(a.srcs, i, j)...)) : acc
@inline _add_row(a, acc, i, j) = acc
@inline _add_rows(args, acc, i, j) = map((a, ac) -> _add_row(a, ac, i, j), args, acc)
@inline _combine(a::MadIPM._RowReduce, x, y) = MadIPM._TupleReduce(a.ops)(x, y)
@inline _combine(a, x, y) = nothing
@inline _value(a::MadIPM._RowReduce, acc, j) = acc
@inline _value(a, acc, j) = MadIPM._column(a, j)

# Combines the accumulators of all arguments.
struct _Combine{A}
    args::A
end
@inline (c::_Combine)(x, y) = map(_combine, c.args, x, y)

# The reduction of the accumulators of a block; the result is on its first thread.
@inline _block_reduce(r, acc, init) = begin
    shared = CuStaticSharedArray(typeof(init), 32)
    wid, lane = fldmod1(threadIdx().x, 32)
    acc = _warp_reduce(r, acc)
    lane == 1 && @inbounds(shared[wid] = acc)
    sync_threads()
    acc = lane <= fld1(blockDim().x, 32) ? @inbounds(shared[lane]) : init
    return wid == 1 ? _warp_reduce(r, acc) : init
end

# Where a block puts its result: the destinations, after `g`, or its part of the
# accumulators of the column.
@inline _finish!(dests::NamedTuple, g, args, acc, part, j) =
    MadIPM._store_column!(dests, g(map((a, ac) -> _value(a, ac, j), args, acc)...), j)
@inline _finish!(partials::AbstractMatrix, g, args, acc, part, j) = @inbounds(partials[part, j] = acc)

# Block `(j, part)` reduces part `part` of column `j`, every `nparts`-th run of
# `blockDim().x` rows.
_columnwise_kernel(out, g, nrows, args...) = begin
    j, part = blockIdx().x, blockIdx().y
    stride = gridDim().y * blockDim().x
    r = _Combine(args)
    init = map(_acc_init, args)
    acc = init
    i = (part - 1) * blockDim().x + threadIdx().x
    while i <= nrows
        acc = _add_rows(args, acc, i, j)
        i += stride
    end
    acc = _block_reduce(r, acc, init)
    threadIdx().x == 1 && _finish!(out, g, args, acc, part, j)
    return
end

_combine_parts_kernel(dests, g, partials, args...) = begin
    j = blockIdx().x
    r = _Combine(args)
    init = map(_acc_init, args)
    acc = init
    part = threadIdx().x
    while part <= size(partials, 1)
        acc = r(acc, @inbounds(partials[part, j]))
        part += blockDim().x
    end
    acc = _block_reduce(r, acc, init)
    threadIdx().x == 1 && _finish!(dests, g, args, acc, 1, j)
    return
end

@inline _arg_nrows(a::MadIPM._RowReduce) = MadIPM._nrows(a)
@inline _arg_nrows(a) = 0

function MadIPM._columnwise!(dests::NamedTuple{<:Any,<:Tuple{AnyCuMatrix,Vararg{Any}}}, g, args...)
    nrows = max(0, map(_arg_nrows, args)...)
    ncols = size(first(dests), 2)
    ncols == 0 && return
    kernel = @cuda launch = false _columnwise_kernel(dests, g, nrows, args...)
    # enough threads for about eight rows each, within the kernel's limit
    threads = 32 * (min(1024, max(64, 32 * cld(nrows, 32 * 8)), CUDA.maxthreads(kernel)) ÷ 32)
    # parts of at least 8192 rows, for about two blocks per multiprocessor
    nparts = min(cld(nrows, 8192), cld(2 * _multiprocessors(), ncols))
    if nparts <= 1
        kernel(dests, g, nrows, args...; threads, blocks = (ncols, 1))
    else
        partials = CuMatrix{typeof(map(_acc_init, args))}(undef, nparts, ncols)
        @cuda threads = threads blocks = (ncols, nparts) _columnwise_kernel(partials, g, nrows, args...)
        @cuda threads = 32 * cld(nparts, 32) blocks = ncols _combine_parts_kernel(dests, g, partials, args...)
        CUDA.unsafe_free!(partials)
    end
    return
end

_multiprocessors() = CUDA.attribute(CUDA.device(), CUDA.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
