# `_broadcast_group!` on CUDA: one kernel over the rows of the tallest
# destination and every column, where each thread writes its entry of every
# destination that has the row, pair by pair.

# Recursion rather than a loop over the pairs, so that each pair keeps its type.
@inline _write_entries!(i, j) = nothing
@inline _write_entries!(i, j, entry, rest...) = begin
    dest, bc = entry
    i <= size(dest, 1) && @inbounds(dest[i, j] = bc[CartesianIndex(i, j)])
    _write_entries!(i, j, rest...)
end

_broadcast_group_kernel(nrows, ncols, entries...) = begin
    k = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    k > nrows * ncols && return
    j, i = fldmod1(k, nrows)
    _write_entries!(i, j, entries...)
    return
end

# The broadcast of `src` into `dest`, prepared as `dest .= src` would be.
function _entry(dest, src)
    bc = Broadcast.broadcasted(identity, src)
    bc = Broadcast.instantiate(Broadcast.Broadcasted(bc.style, bc.f, bc.args, axes(dest)))
    return (dest, Broadcast.preprocess(dest, bc))
end

# This runs once or more per iteration, so it is kept lean on the host: `map`
# over the pairs gives homogeneous tuples, and the block size needs no query, as
# 256 threads fit any kernel (255 registers per thread at most).
function MadIPM._broadcast_group!(pairs::Pair{<:AnyCuMatrix}...)
    sizes = map(p -> size(p.first), pairs)
    ncols = last(first(sizes))
    all(sz -> last(sz) == ncols, sizes) ||
        throw(DimensionMismatch("_broadcast_group!: destinations with different numbers of columns"))
    nrows = maximum(first, sizes)
    nrows * ncols == 0 && return
    entries = map(p -> _entry(p.first, p.second), pairs)
    @cuda threads = 256 blocks = cld(nrows * ncols, 256) _broadcast_group_kernel(nrows, ncols, entries...)
    return
end
