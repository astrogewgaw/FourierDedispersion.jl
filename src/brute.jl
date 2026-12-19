# Brute-force channel sum: every channel is rotated by its exact phase for every
# trial and bin. Exact for any DM grid. dmt's brute force (ddmt_fft_cpu.cpp).
#
# Work item: a tile of BRUTE_TILE bins × a block of BRUTE_DMBLOCK trials. The
# block's accumulators stay in L2 while the channels stream from L1,
# BRUTE_CHANGROUP at a time. Each (channel, trial) phasor exp(2πi τ k / N) is
# set up exactly in Float64 on BRUTE_LANES consecutive bins. It then advances
# along the tile in Float32, rotated by its exact BRUTE_LANES-bin step.

const BRUTE_TILE = 512
const BRUTE_LANES = 16
const BRUTE_DMBLOCK = 64
const BRUTE_CHANGROUP = 4

struct BruteScratch
    acc_re::Matrix{Float32}   # BRUTE_TILE × BRUTE_DMBLOCK
    acc_im::Matrix{Float32}
    pr::Matrix{Float32}       # BRUTE_LANES × BRUTE_CHANGROUP
    pi::Matrix{Float32}
end
function BruteScratch()
    return BruteScratch(
        zeros(Float32, BRUTE_TILE, BRUTE_DMBLOCK),
        zeros(Float32, BRUTE_TILE, BRUTE_DMBLOCK),
        zeros(Float32, BRUTE_LANES, BRUTE_CHANGROUP),
        zeros(Float32, BRUTE_LANES, BRUTE_CHANGROUP),
    )
end

"""
    channel_sum_brute!(out_spec, spec_re, spec_im, model, dms, nbins, nfft, scratch, ntasks)

Sets `out_spec[k, d] = Σ_c X_c[k] exp(2πi (k-1) τ[d, c] / nfft)` for every
trial `d ∈ dms` and bin `k ∈ 1:nbins`. Column `a` of `spec_re` and `spec_im`
holds the spectrum of active channel `model.active[a]`. Both spectra need at
least `cld(nbins, BRUTE_TILE) * BRUTE_TILE` rows, and the rows past `nbins`
may hold anything finite.
"""
function channel_sum_brute!(
        out_spec::AbstractMatrix{ComplexF32},
        spec_re::Matrix{Float32},
        spec_im::Matrix{Float32},
        model::DelayModel,
        dms::Vector{Int},
        nbins::Int,
        nfft::Int,
        scratch::Vector{BruteScratch},
        ntasks::Int,
    )
    isempty(dms) && return out_spec
    ntiles = cld(nbins, BRUTE_TILE)
    nblk = cld(length(dms), BRUTE_DMBLOCK)
    inv_n = 1 / nfft
    # Items tile-major: tasks running at the same time share a tile's spectra.
    tforeach(ntiles * nblk; ntasks = ntasks) do it, tid
        t, b = divrem(it - 1, nblk)
        return _brute_item!(
            out_spec,
            spec_re,
            spec_im,
            model,
            dms,
            nbins,
            inv_n,
            t * BRUTE_TILE,
            b * BRUTE_DMBLOCK,
            scratch[tid],
        )
    end
    return out_spec
end

function _brute_item!(
        out_spec,
        sre,
        sim,
        model::DelayModel,
        dms,
        nbins,
        inv_n,
        k0::Int,
        i0::Int,
        s::BruteScratch,
    )
    nk = min(BRUTE_TILE, nbins - k0)
    nd = min(BRUTE_DMBLOCK, length(dms) - i0)
    nact = length(model.active)
    acc_re, acc_im, pr, pi = s.acc_re, s.acc_im, s.pr, s.pi
    fill!(view(acc_re, :, 1:nd), 0.0f0)
    fill!(view(acc_im, :, 1:nd), 0.0f0)
    rr = MVec4()
    ri = MVec4()
    nchunks = cld(nk, BRUTE_LANES)
    @inbounds for a0 in 1:BRUTE_CHANGROUP:nact
        na = min(BRUTE_CHANGROUP, nact - a0 + 1)
        # Columns of the group; a short group repeats its last channel with
        # a zero phasor.
        c1 = a0
        c2 = a0 + min(1, na - 1)
        c3 = a0 + min(2, na - 1)
        c4 = a0 + min(3, na - 1)
        for di in 1:nd
            dm = model.dm[dms[i0 + di]]
            for i in 1:BRUTE_CHANGROUP
                if i ≤ na
                    α = dm * model.rate[model.active[a0 + i - 1]] * inv_n  # turns per bin
                    _setup_phasors!(pr, pi, i, α, k0, rr, ri)
                else
                    for v in 1:BRUTE_LANES
                        pr[v, i] = 0.0f0
                        pi[v, i] = 0.0f0
                    end
                    rr[i] = 1.0f0
                    ri[i] = 0.0f0
                end
            end
            _accumulate!(
                acc_re, acc_im, di, sre, sim, k0, c1, c2, c3, c4, pr, pi, rr, ri, nchunks
            )
        end
    end
    @inbounds for di in 1:nd
        d = dms[i0 + di]
        for j in 1:nk
            out_spec[k0 + j, d] = ComplexF32(acc_re[j, di], acc_im[j, di])
        end
    end
    return nothing
end

# Small fixed-size mutable vector of 4 Float32s (the rotation steps of a group).
mutable struct MVec4
    x1::Float32
    x2::Float32
    x3::Float32
    x4::Float32
    MVec4() = new(1, 1, 1, 1)
end
@inline Base.getindex(m::MVec4, i::Int) =
if i == 1
    m.x1
elseif i == 2
    m.x2
elseif i == 3
    m.x3
else
    m.x4
end
@inline function Base.setindex!(m::MVec4, v, i::Int)
    if i == 1
        m.x1 = v
    elseif i == 2
        m.x2 = v
    elseif i == 3
        m.x3 = v
    else
        m.x4 = v
    end
    return m
end

# Phasors exp(2πi α (k0 + v)) for v = 0:LANES-1, plus the LANES-bin step,
# exact in Float64. Two sincos calls and complex products, instead of one
# sincos per lane.
@inline function _setup_phasors!(pr, pi, i, α::Float64, k0::Int, rr, ri)
    s0, c0 = sincospi(2 * wrap_turns(α * k0))
    s1, c1 = sincospi(2 * wrap_turns(α))
    p = ComplexF64(c0, s0)
    st = ComplexF64(c1, s1)
    @inbounds for v in 1:BRUTE_LANES
        pr[v, i] = Float32(real(p))
        pi[v, i] = Float32(imag(p))
        p *= st
    end
    sL, cL = sincospi(2 * wrap_turns(α * BRUTE_LANES))
    rr[i] = Float32(cL)
    ri[i] = Float32(sL)
    return nothing
end

# acc[:, di] += Σ_i x_i ⋅ P_i over the tile, with each P_i rotated by R_i every LANES bins.
@inline function _accumulate!(
        acc_re, acc_im, di, sre, sim, k0, c1, c2, c3, c4, pr, pi, rr, ri, nchunks
    )
    r1, r2, r3, r4 = rr[1], rr[2], rr[3], rr[4]
    q1, q2, q3, q4 = ri[1], ri[2], ri[3], ri[4]
    @inbounds for ch in 0:(nchunks - 1)
        s = ch * BRUTE_LANES
        @simd ivdep for v in 1:BRUTE_LANES
            j = s + v
            k = k0 + j
            ar = acc_re[j, di]
            ai = acc_im[j, di]
            # channel 1
            p, q = pr[v, 1], pi[v, 1]
            xr, xi = sre[k, c1], sim[k, c1]
            ar = muladd(xr, p, muladd(-xi, q, ar))
            ai = muladd(xr, q, muladd(xi, p, ai))
            pr[v, 1] = muladd(p, r1, -q * q1)
            pi[v, 1] = muladd(p, q1, q * r1)
            # channel 2
            p, q = pr[v, 2], pi[v, 2]
            xr, xi = sre[k, c2], sim[k, c2]
            ar = muladd(xr, p, muladd(-xi, q, ar))
            ai = muladd(xr, q, muladd(xi, p, ai))
            pr[v, 2] = muladd(p, r2, -q * q2)
            pi[v, 2] = muladd(p, q2, q * r2)
            # channel 3
            p, q = pr[v, 3], pi[v, 3]
            xr, xi = sre[k, c3], sim[k, c3]
            ar = muladd(xr, p, muladd(-xi, q, ar))
            ai = muladd(xr, q, muladd(xi, p, ai))
            pr[v, 3] = muladd(p, r3, -q * q3)
            pi[v, 3] = muladd(p, q3, q * r3)
            # channel 4
            p, q = pr[v, 4], pi[v, 4]
            xr, xi = sre[k, c4], sim[k, c4]
            ar = muladd(xr, p, muladd(-xi, q, ar))
            ai = muladd(xr, q, muladd(xi, p, ai))
            pr[v, 4] = muladd(p, r4, -q * q4)
            pi[v, 4] = muladd(p, q4, q * r4)
            acc_re[j, di] = ar
            acc_im[j, di] = ai
        end
    end
    return nothing
end
