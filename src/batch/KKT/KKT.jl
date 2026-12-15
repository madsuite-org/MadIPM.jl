abstract type AbstractBatchKKTSystem{T} end

# The diagonal and bound terms of the KKT product, `w += alpha * K x` without the
# sparse part (and `beta * w` on the bound rows), in one group: each block of `w`
# reads only `x`.
function _kktmul!(
    w::BatchUnreducedKKTVector,
    x::BatchUnreducedKKTVector,
    kkt::AbstractBatchKKTSystem,
    alpha,
    beta,
)
    lb, ub = kkt.lb_pos, kkt.ub_pos
    _pw, _dw, _lw, _uw = MadNLP.primal(w), MadNLP.dual(w), MadNLP.dual_lb(w), MadNLP.dual_ub(w)
    @broadcast_group begin
        _pw .+= alpha .* (kkt.reg .* MadNLP.primal(x) .- _gather(MadNLP.dual_lb(x), lb) .+ _gather(MadNLP.dual_ub(x), ub))
        _dw .+= alpha .* du_diag(kkt) .* MadNLP.dual(x)
        _lw .= beta .* _lw .+ alpha .* (xp_lr(x) .* kkt.l_lower .- MadNLP.dual_lb(x) .* kkt.l_diag)
        _uw .= beta .* _uw .+ alpha .* (xp_ur(x) .* kkt.u_lower .+ MadNLP.dual_ub(x) .* kkt.u_diag)
    end
    return
end

include("Sparse/augmented.jl")
