function set_initial_primal_rhs!(solver::AbstractBatchMPCSolver)
    p = solver.p
    fill!(MadNLP.full(p), 0.0)
    py = MadNLP.dual(p)
    b = MadNLP.full(solver.c)

    py .= .- b
    return
end

function set_initial_dual_rhs!(solver::AbstractBatchMPCSolver)
    p = solver.p
    fill!(MadNLP.full(p), 0.0)
    px = MadNLP.primal(p)
    c = MadNLP.primal(solver.f)

    px .= .- c
    return
end

function set_predictive_rhs!(solver::AbstractBatchMPCSolver, kkt::AbstractBatchKKTSystem)
    px = MadNLP.primal(solver.p)
    py = MadNLP.dual(solver.p)
    pzl = MadNLP.dual_lb(solver.p)
    pzu = MadNLP.dual_ub(solver.p)
    f = MadNLP.primal(solver.f)
    c = MadNLP.full(solver.c)
    zl = MadNLP.full(solver.zl)
    zu = MadNLP.full(solver.zu)
    jacl = MadNLP.full(solver.jacl)
    xl_r = lower(solver.xl)
    x_lr = lower(solver.x)
    zl_r = lower(solver.zl)
    xu_r = upper(solver.xu)
    x_ur = upper(solver.x)
    zu_r = upper(solver.zu)

    # the four blocks cover all of p
    @broadcast_group begin
        px .= .-f .+ zl .- zu .- jacl
        py .= .-c
        pzl .= (xl_r .- x_lr) .* zl_r
        pzu .= (xu_r .- x_ur) .* zu_r
    end
    return
end

function set_correction_rhs!(
    bs::AbstractBatchMPCSolver,
    kkt::AbstractBatchKKTSystem,
    mu,
    correction_lb,
    correction_ub,
    ind_lb,
    ind_ub,
)
    px = MadNLP.primal(bs.p)
    py = MadNLP.dual(bs.p)
    pzl = MadNLP.dual_lb(bs.p)
    pzu = MadNLP.dual_ub(bs.p)
    f = MadNLP.primal(bs.f)
    c = MadNLP.full(bs.c)
    zl = MadNLP.full(bs.zl)
    zu = MadNLP.full(bs.zu)
    jacl = MadNLP.full(bs.jacl)
    xl_r = lower(bs.xl)
    x_lr = lower(bs.x)
    zl_r = lower(bs.zl)
    xu_r = upper(bs.xu)
    x_ur = upper(bs.x)
    zu_r = upper(bs.zu)

    @broadcast_group begin
        px .= .-f .+ zl .- zu .- jacl
        py .= .-c
        pzl .= (xl_r .- x_lr) .* zl_r .+ mu .- correction_lb
        pzu .= (xu_r .- x_ur) .* zu_r .- mu .- correction_ub
    end
    return
end

function get_correction!(batch_solver::AbstractBatchMPCSolver, correction_lb, correction_ub)
    dlb = MadNLP.dual_lb(batch_solver.d)
    dub = MadNLP.dual_ub(batch_solver.d)

    dx_lr = xp_lr(batch_solver.d)
    dx_ur = xp_ur(batch_solver.d)

    @broadcast_group begin
        correction_lb .= dx_lr .* dlb
        correction_ub .= dx_ur .* dub
    end
    return
end

# Changes only the columns of the active instances. The bound terms of the
# primal diagonal, -l_lower / l_diag and -u_lower / u_diag, are gathered per
# variable from the iterate, as l_lower and l_diag are written in the same group.
function set_aug_diagonal_reg!(kkt, solver::AbstractBatchMPCSolver)
    mask = solver.workspace.active_mask
    lb, ub = kkt.lb_pos, kkt.ub_pos
    x, xl, xu, zl, zu = solver.x, solver.xl, solver.xu, solver.zl, solver.zu
    _du, _pr = du_diag(kkt), pr_diag(kkt)
    @broadcast_group mask begin
        kkt.reg .= solver.del_w
        _du .= solver.del_c
        kkt.l_diag .= lower(xl) .- lower(x)
        kkt.u_diag .= upper(x) .- upper(xu)
        kkt.l_lower .= lower(zl)
        kkt.u_lower .= upper(zu)
        _pr .= solver.del_w .+ _gather(lower(zl), lb) ./ (_gather(lower(x), lb, 1) .- _gather(lower(xl), lb)) .+
               _gather(upper(zu), ub) ./ (_gather(upper(xu), ub, 1) .- _gather(upper(x), ub))
    end
    return
end

# The complementarity after steps alpha_p and alpha_d along d, summed over the
# lower and over the upper bounds.
function _affine_complementarity(solver::AbstractBatchMPCSolver, alpha_p, alpha_d)
    x, xl, xu, zl, zu, d = solver.x, solver.xl, solver.xu, solver.zl, solver.zu, solver.d
    nlb, nub = d.nlb, d.nub
    ap_l, ad_l, ap_u, ad_u = _RepeatRows(alpha_p, nlb), _RepeatRows(alpha_d, nlb), _RepeatRows(alpha_p, nub), _RepeatRows(alpha_d, nub)
    rl = @rowreduce for (xi, xli, zi, dx, dz, ap, ad) in (lower(x), lower(xl), lower(zl), xp_lr(d), MadNLP.dual_lb(d), ap_l, ad_l)
        (+((xi + ap * dx - xli) * (zi + ad * dz)),)
    end
    ru = @rowreduce for (xui, xi, zi, dx, dz, ap, ad) in (upper(xu), upper(x), upper(zu), xp_ur(d), MadNLP.dual_ub(d), ap_u, ad_u)
        (+((xui - (xi + ap * dx)) * (zi + ad * dz)),)
    end
    return rl, ru
end

function get_affine_complementarity_measure!(solver::AbstractBatchMPCSolver, alpha_p, alpha_d)
    ws = solver.workspace
    nbounds = solver.d.nlb + solver.d.nub
    if nbounds == 0
        fill!(ws.mu_affine, zero(eltype(ws.mu_affine)))
    else
        @columnwise ws.mu_affine = _affine_measure(_affine_complementarity(solver, alpha_p, alpha_d)..., nbounds)
    end
    return ws.mu_affine
end

_affine_measure((sl,), (su,), nbounds) = (; mu_affine = (sl + su) / nbounds)

# The affine complementarity measure of the affine step (ws.alpha_p, ws.alpha_d)
# and, from it, the barrier parameter mu_batch.
function update_barrier!(::Mehrotra, solver::AbstractBatchMPCSolver)
    ws = solver.workspace
    T = eltype(ws.mu_curr)
    mu_min = T(solver.opt.mu_min)
    nbounds = solver.d.nlb + solver.d.nub
    if nbounds == 0
        fill!(ws.mu_affine, zero(T))
        ws.mu_batch .= max.(mu_min, ws.mu_curr)
    else
        rl, ru = _affine_complementarity(solver, ws.alpha_p, ws.alpha_d)
        @columnwise ws.mu_affine, ws.mu_batch = _mehrotra_barrier(rl, ru, nbounds, ws.mu_curr, mu_min)
    end
    return
end

# mu_curr: the complementarity measure at the current point
_mehrotra_barrier((sl,), (su,), nbounds, mu_curr::T, mu_min::T) where {T} = begin
    mu_affine = (sl + su) / nbounds
    sigma = clamp((mu_affine / mu_curr)^3, T(1e-6), T(10.0))  # centering parameter
    return (; mu_affine, mu_batch = max(mu_min, sigma * mu_curr))
end

# The largest steps in (0, 1] that keep the bounds' slacks and multipliers
# positive, scaled by the fraction to the boundary `tau` (a number, or a step
# rule), and the current complementarity measure mu_curr, in one pass over the
# lower and one over the upper bounds. Inactive instances take no step. A step
# to the boundary is reduced as its inverse, the largest relative decrease
# -ds / s, so every reduction starts from zero.
function get_fraction_to_boundary_step!(batch_solver::AbstractBatchMPCSolver, tau)
    ws = batch_solver.workspace
    x, xl, xu = batch_solver.x, batch_solver.xl, batch_solver.xu
    zl, zu, d = batch_solver.zl, batch_solver.zu, batch_solver.d

    rl = @rowreduce for (xi, xli, zi, dx, dz) in (lower(x), lower(xl), lower(zl), xp_lr(d), MadNLP.dual_lb(d))
        (max(dx < zero(dx) ? -dx / (xi - xli) : zero(dx)), max(dz < zero(dz) ? -dz / zi : zero(dz)), +((xi - xli) * zi))
    end
    ru = @rowreduce for (xui, xi, zi, dx, dz) in (upper(xu), upper(x), upper(zu), xp_ur(d), MadNLP.dual_ub(d))
        (max(dx > zero(dx) ? dx / (xui - xi) : zero(dx)), max((dz < zero(dz) && zi + dz < zero(dz)) ? -dz / zi : zero(dz)), +((xui - xi) * zi))
    end
    @columnwise ws.alpha_p, ws.alpha_d, ws.mu_curr =
        _step_measures(rl, ru, _StepSize(tau), ws.mu_batch, ws.active_mask, d.nlb + d.nub)
    return
end

_step_measures(rl, ru, step, mu::T, active::T, nbounds::Int) where {T} = begin
    xdec_l, zdec_l, compl_l = rl
    xdec_u, zdec_u, compl_u = ru
    tau = step(mu)
    return (;
        alpha_p = active * min(one(T), tau / max(xdec_l, xdec_u)),
        alpha_d = active * min(one(T), tau / max(zdec_l, zdec_u)),
        mu_curr = nbounds > 0 ? (compl_l + compl_u) / nbounds : zero(T),
    )
end


# The fraction to the boundary of an instance, from its barrier parameter.
struct _StepSize{R}
    rule::R
end
(s::_StepSize{<:Real})(mu) = s.rule
(s::_StepSize{<:ConservativeStep})(mu) = s.rule.tau
(s::_StepSize{<:AdaptiveStep})(mu) = max(1 - mu, s.rule.tau_min)

update_step!(rule::Union{ConservativeStep,AdaptiveStep}, batch_solver::AbstractBatchMPCSolver) =
    get_fraction_to_boundary_step!(batch_solver, rule)

function _mehrotra_step!(
    alpha_p,
    alpha_d,
    mu,
    gamma_f,
    dx_lr,
    x_lr,
    xl_r,
    nlb,
    dzlb,
    zl_r,
    dx_ur,
    x_ur,
    xu_r,
    nub,
    dzub,
    zu_r,
    d_vals,
    ind_lb,
    ind_ub,
    dlb_off,
    dub_off,
)
    for j in axes(alpha_p, 2)
        _mehrotra_step_column!(
            j,
            alpha_p,
            alpha_d,
            mu[1, j],
            gamma_f,
            dx_lr,
            x_lr,
            xl_r,
            nlb,
            dzlb,
            zl_r,
            dx_ur,
            x_ur,
            xu_r,
            nub,
            dzub,
            zu_r,
            d_vals,
            ind_lb,
            ind_ub,
            dlb_off,
            dub_off,
        )
    end
end

@inline function _mehrotra_step_column!(
    j,
    alpha_p,
    alpha_d,
    mu_j::T,
    gamma_f::T,
    dx_lr,
    x_lr,
    xl_r,
    nlb,
    dzlb,
    zl_r,
    dx_ur,
    x_ur,
    xu_r,
    nub,
    dzub,
    zu_r,
    d_vals,
    ind_lb,
    ind_ub,
    dlb_off,
    dub_off,
) where {T}
    max_ap = alpha_p[1, j]
    max_ad = alpha_d[1, j]

    # primal lb
    best_xl = T(Inf);
    i_xl = 0
    @inbounds for i = 1:nlb
        d = dx_lr[i, j]
        d < zero(T) || continue
        v = (xl_r[i, j] - x_lr[i, j]) / d
        v < best_xl && (best_xl = v; i_xl = i)
    end
    # primal ub
    best_xu = T(Inf);
    i_xu = 0
    @inbounds for i = 1:nub
        d = dx_ur[i, j]
        d > zero(T) || continue
        v = (xu_r[i, j] - x_ur[i, j]) / d
        v < best_xu && (best_xu = v; i_xu = i)
    end
    # dual lb
    best_zl = T(Inf);
    i_zl = 0
    @inbounds for i = 1:nlb
        d = dzlb[i, j]
        d < zero(T) || continue
        v = -zl_r[i, j] / d
        v < best_zl && (best_zl = v; i_zl = i)
    end
    # dual ub
    best_zu = T(Inf);
    i_zu = 0
    @inbounds for i = 1:nub
        d = dzub[i, j]
        (d < zero(T) && zu_r[i, j] + d < zero(T)) || continue
        v = -zu_r[i, j] / d
        v < best_zu && (best_zu = v; i_zu = i)
    end

    # primal step
    corrected_p = one(T)
    @inbounds if max_ap < one(T)
        if best_xl <= best_xu && i_xl > 0
            zl_stepped = zl_r[i_xl, j] + max_ad * d_vals[dlb_off+i_xl, j]
            corrected_p =
                (x_lr[i_xl, j] - xl_r[i_xl, j] - mu_j / zl_stepped) / (-dx_lr[i_xl, j])
        elseif i_xu > 0
            zu_stepped = zu_r[i_xu, j] + max_ad * d_vals[dub_off+i_xu, j]
            corrected_p =
                (xu_r[i_xu, j] - x_ur[i_xu, j] - mu_j / zu_stepped) / dx_ur[i_xu, j]
        end
    end
    alpha_p[1, j] = max(corrected_p, gamma_f * max_ap)

    # dual step
    corrected_d = one(T)
    @inbounds if max_ad < one(T)
        if best_zl <= best_zu && i_zl > 0
            x_gap = x_lr[i_zl, j] + max_ap * dx_lr[i_zl, j] - xl_r[i_zl, j]
            corrected_d = -(zl_r[i_zl, j] - mu_j / x_gap) / d_vals[dlb_off+i_zl, j]
        elseif i_zu > 0
            x_gap = xu_r[i_zu, j] - x_ur[i_zu, j] - max_ap * dx_ur[i_zu, j]
            corrected_d = -(zu_r[i_zu, j] - mu_j / x_gap) / d_vals[dub_off+i_zu, j]
        end
    end
    alpha_d[1, j] = max(corrected_d, gamma_f * max_ad)
    return
end

function update_step!(rule::MehrotraAdaptiveStep, batch_solver::AbstractBatchMPCSolver)
    ws = batch_solver.workspace
    x, xl, xu = batch_solver.x, batch_solver.xl, batch_solver.xu
    zl, zu, d = batch_solver.zl, batch_solver.zu, batch_solver.d
    nlb, nub = d.nlb, d.nub
    T = eltype(ws.alpha_p)
    gamma_f = T(rule.gamma_f)
    gamma_a = one(T) / (one(T) - gamma_f)

    get_fraction_to_boundary_step!(batch_solver, one(T))

    get_affine_complementarity_measure!(batch_solver, ws.alpha_p, ws.alpha_d)
    mu_full = ws.mu_curr
    @. mu_full = ws.mu_affine / gamma_a

    dlb_off = d.n + d.m
    dub_off = d.n + d.m + d.nlb
    bs = batch_solver.batch_size

    _mehrotra_step!(
        ws.alpha_p,
        ws.alpha_d,
        mu_full,
        gamma_f,
        xp_lr(d),
        lower(x),
        lower(xl),
        nlb,
        MadNLP.dual_lb(d),
        lower(zl),
        xp_ur(d),
        upper(x),
        upper(xu),
        nub,
        MadNLP.dual_ub(d),
        upper(zu),
        d.values,
        d.ind_lb,
        d.ind_ub,
        dlb_off,
        dub_off,
    )
    zero_inactive_step!(batch_solver)
    return
end

function _adjust_boundary_active!(
    x_lr::AbstractMatrix{T},
    xl_r,
    x_ur,
    xu_r,
    mu,
    mask,
) where {T}
    c2 = eps(T)^(T(3)/T(4))
    c1 = eps(T)
    @broadcast_group begin
        xl_r .= ifelse.(
            (mask .!= 0) .& (x_lr .- xl_r .< (c1 .* mu)),
            xl_r .- c2 .* max.(one(T), abs.(x_lr)),
            xl_r,
        )
        xu_r .= ifelse.(
            (mask .!= 0) .& (xu_r .- x_ur .< (c1 .* mu)),
            xu_r .+ c2 .* max.(one(T), abs.(x_ur)),
            xu_r,
        )
    end
end

function init_regularization!(solver::AbstractBatchMPCSolver, ::NoRegularization)
    fill!(solver.del_w, 1.0)
    fill!(solver.del_c, 0.0)
end
update_regularization!(solver::AbstractBatchMPCSolver, reg) =
    update_regularization!(solver, reg, solver.workspace.active_mask)
function update_regularization!(solver::AbstractBatchMPCSolver, ::NoRegularization, mask)
    @broadcast_group mask begin
        solver.del_w .= 0.0
        solver.del_c .= 0.0
    end
end
function init_regularization!(solver::AbstractBatchMPCSolver, reg::FixedRegularization)
    fill!(solver.del_w, 1.0)
    fill!(solver.del_c, reg.delta_d)
end
function update_regularization!(
    solver::AbstractBatchMPCSolver,
    reg::FixedRegularization,
    mask,
)
    @broadcast_group mask begin
        solver.del_w .= reg.delta_p
        solver.del_c .= reg.delta_d
    end
end
function init_regularization!(solver::AbstractBatchMPCSolver, reg::AdaptiveRegularization)
    fill!(solver.del_w, 1.0)
    fill!(solver.del_c, reg.delta_d)
end
function update_regularization!(
    solver::AbstractBatchMPCSolver,
    reg::AdaptiveRegularization,
    mask,
)
    reg.delta_p = max(reg.delta_p / 10.0, reg.delta_min)
    reg.delta_d = min(reg.delta_d / 10.0, -reg.delta_min)
    @broadcast_group mask begin
        solver.del_w .= reg.delta_p
        solver.del_c .= reg.delta_d
    end
end
