# DDMT-FFT: direct dedispersion in the Fourier domain (Bassa et al. 2022,
# A&A 657, A46), with exact fractional delays. A uniform DM run is summed per
# frequency bin with a type-1 NUFFT (dmt's DDMTFFT). Batch processing only.

"Shortest uniform run of DM trials that the NUFFT sums under `method = :auto`."
const MIN_NUFFT_RUN = 32
"Bins per NUFFT work item, so that each DM column receives a contiguous block."
const NUFFT_BINS = 16
"Default cap on one segment's channel spectra, in bytes."
const DEFAULT_MAX_SPECTRA_BYTES = 1 << 29

struct NufftRun{P}
    run::UniformRun
    plan::NUFFTType1{P}
end

# FFT plans and buffers of one transform length.
struct Geometry{R, C}
    nfft::Int
    nbins::Int
    stride::Int                    # rows of the spectra: whole brute tiles
    r2c::R
    c2r::C
    spec_re::Matrix{Float32}       # stride × nact
    spec_im::Matrix{Float32}
    out_spec::Matrix{ComplexF32}   # stride × ndm (column d: trial d)
    rows::Vector{Vector{Float32}}  # per task: one real row of nfft
    crows::Vector{Vector{ComplexF32}}  # per task: one complex row of nbins
end

"""
    DDMTFFTPlan(fₕ, Δf, nf, δt, dms; kw...)
    DDMTFFTPlan(fₕ, Δf, nf, δt, dmₗ, dmₕ, ndms; kw...)
    DDMTFFTPlan(spec::DynamicSpectrum, dms; kw...)
    DDMTFFTPlan(spec::DynamicSpectrum, dmₗ, dmₕ, ndms; kw...)
    DDMTFFTPlan(model::DelayModel; kw...)

A plan for direct dedispersion in the Fourier domain (FDD), with exact
fractional delays, of `nf` channels sampled every `δt` seconds, at each DM in
`dms` (pc cm⁻³), or at `ndms` DMs evenly spaced from `dmₗ` to `dmₕ`. Evenly
spaced DMs (in any form, e.g. `0:0.25:100`) are summed by the NUFFT. Channel `c` is centred
at `fₕ - (c - 1) * Δf / nf` MHz, so `fₕ` is the centre of the highest channel
and `Δf` is the total bandwidth. Each channel `c` is shifted by `offset + τ[d, c]` as a
phase ramp,

    Ỹ_d[k] = Σ_c X̃_c[k] exp(+2πi k τ[d, c] / N),

which is band-limited interpolation rather than rounding each delay to a whole
sample. Conventions follow [`DelayModel`](@ref). Output sample `t` (0-based) of
trial `d` is

    out[t, d] = Σ_c x_c(t + offset + τ[d, c]),

the stream taken as zero before its first sample, with the last `max_delay`
samples as look-ahead: an `nsamples(plan, nt) × ndms(plan)` `Float32` matrix.
With a `DynamicSpectrum`, its times are arrival times at `f_ref`, starting
`offset` samples after the input.

How the channels are summed in each bin, set by `method`:
- `:brute` rotates every channel for every trial (O(ndm · nchans) per bin).
  It works for any DM grid.
- `:nufft` runs a type-1 NUFFT over every uniformly spaced run of trials
  (O(nchans · w + ndm log ndm) per bin), accurate to `tolerance`. The other
  trials use brute force. It throws if the grid has no uniform run to use.
- `:auto` (the default) behaves as `:nufft` when some run has at least
  $(MIN_NUFFT_RUN) trials, and as `:brute` otherwise.

Keywords:
- `f_ref` (default `fₕ`), `kill_mask`, `guard` (default 64): see
  [`DelayModel`](@ref).
- `method` (default `:auto`).
- `tolerance` (default 1e-6): target relative accuracy of the NUFFT.
- `ntasks` (default `Threads.nthreads()`): number of parallel tasks.
- `max_spectra_bytes`: memory cap on one segment's channel spectra. Longer
  inputs are processed in overlap-save segments.
- `max_segment`: optional upper bound on the transform length.

Use [`fftdd`](@ref) or [`fftdd!`](@ref) to run it.
"""
struct DDMTFFTPlan{P, G <: Geometry} <: AbstractDedispersionPlan
    model::DelayModel
    method::Symbol             # :brute or :nufft (resolved)
    tolerance::Float64
    ntasks::Int
    max_segment::Int
    runs::Vector{NufftRun{P}}
    brute_dms::Vector{Int}
    geometries::Dict{Int, G}
    brute_scratch::Vector{BruteScratch}
end

function DDMTFFTPlan(
        model::DelayModel;
        method::Symbol = :auto,
        tolerance::Real = 1.0e-6,
        ntasks::Integer = Threads.nthreads(),
        max_spectra_bytes::Integer = DEFAULT_MAX_SPECTRA_BYTES,
        max_segment::Union{Nothing, Integer} = nothing,
    )
    method in (:auto, :brute, :nufft) || throw(
        ArgumentError("unknown method :$method (use :auto, :brute or :nufft)")
    )
    ntasks ≥ 1 || throw(ArgumentError("ntasks must be ≥ 1"))
    resolved = resolve_method(method, model)
    # Concrete FFTW plan types, taken from tiny plans, keep the fields concrete.
    P = typeof(_bfft_plan(2))
    G = Geometry{typeof(_r2c_plan(2)), typeof(_c2r_plan(2))}
    nufft_runs = NufftRun{P}[]
    by_nufft = falses(ndms(model))
    if resolved === :nufft
        plans = Dict{Int, NUFFTType1{P}}()
        for r in model.runs
            _is_nufft_run(model, r, true) || continue
            p = get!(() -> NUFFTType1(r.count, tolerance), plans, r.count)
            push!(nufft_runs, NufftRun(r, p))
            by_nufft[range(r)] .= true
        end
    end
    brute_dms = findall(!, by_nufft)
    ctx = context(model)
    seg = max_segment_length(ctx, nactive(model), max_spectra_bytes)
    max_segment === nothing || (seg = min(seg, Int(max_segment)))
    return DDMTFFTPlan{P, G}(
        model,
        resolved,
        Float64(tolerance),
        Int(ntasks),
        seg,
        nufft_runs,
        brute_dms,
        Dict{Int, G}(),
        [BruteScratch() for _ in 1:ntasks],
    )
end

function DDMTFFTPlan(
        fₕ::Real,
        Δf::Real,
        nf::Integer,
        δt::Real,
        dms::AbstractVector{<:Real};
        f_ref::Real = fₕ,
        kill_mask = nothing,
        guard::Integer = 64,
        kw...,
    )
    return DDMTFFTPlan(
        DelayModel(fₕ, Δf, nf, δt, dms; f_ref, kill_mask, guard); kw...
    )
end

function Base.show(io::IO, p::DDMTFFTPlan)
    m = p.model
    return print(
        io,
        "DDMTFFTPlan($(m.nf) channels, $(ndms(m)) DMs, method=$(method_used(p)), ",
        "max_delay=$(m.max_delay), guard=$(m.guard))",
    )
end

# Runs that the NUFFT sums: at least MIN_NUFFT_RUN trials, or the whole grid
# when the NUFFT was asked for explicitly.
function _is_nufft_run(m::DelayModel, r::UniformRun, explicit::Bool)
    return r.count ≥ MIN_NUFFT_RUN ||
        (explicit && r.count == ndms(m) && r.count > 0)
end

"""
    resolve_method(method, model) -> :brute or :nufft

Resolves `:auto` to `:nufft` when the grid has a uniform run that qualifies,
and to `:brute` otherwise. An explicit `:nufft` needs at least one such run.
"""
function resolve_method(method::Symbol, m::DelayModel)
    explicit = method === :nufft
    any_run = any(r -> _is_nufft_run(m, r, explicit), m.runs)
    if explicit && !any_run
        throw(
            ArgumentError(
                "method :nufft needs a uniformly spaced DM grid or uniform " *
                    "runs of at least $MIN_NUFFT_RUN trials",
            ),
        )
    end
    method === :auto && return any_run ? :nufft : :brute
    return method
end

"""
    method_used(plan) -> String

How the channels are summed: `"nufft"` (one uniform grid), `"piecewise_nufft"`
(one NUFFT per uniform run, with the other trials by brute force) or
`"brute"`.
"""
function method_used(p::DDMTFFTPlan)
    isempty(p.runs) && return "brute"
    return if (length(p.runs) == 1 && isempty(p.brute_dms))
        "nufft"
    else
        "piecewise_nufft"
    end
end

"""Number of channels of `plan`."""
nchans(p::DDMTFFTPlan) = p.model.nf

"""Number of DM trials in `plan`."""
ndms(p::DDMTFFTPlan) = ndms(p.model)

"""DMs (pc cm⁻³) of the trials in `plan`, one per output column."""
dms(p::DDMTFFTPlan) = dms(p.model)

"""
    nsamples(plan, nt)

Number of output samples per trial from `nt` input samples:
`nt - max_delay(plan)`, or 0 if that is negative.
"""
nsamples(p::DDMTFFTPlan, nt::Integer) = max(0, nt - p.model.max_delay)

"Effective maximum delay in samples: offset + ceil(largest positive delay) + guard."
max_delay(p::DDMTFFTPlan) = p.model.max_delay

"""
    suggested_nt(plan)

An input length for which at least 80% of each transform is output. It is at
least 4 × the context, rounded so that the transform length suits FFTW.
"""
function suggested_nt(p::DDMTFFTPlan)
    c = max(context(p.model), 1)
    return next_fft_size(5c) - c
end

# ---- segmentation (dmt ddmt_fft_common.hpp) ----

"""
Longest transform whose channel spectra fit in `max_spectra_bytes`, but at least 8 ×
context.
"""
function max_segment_length(
        ctx::Integer, nchans::Integer, max_spectra_bytes::Integer
    )
    cap = (max_spectra_bytes ÷ (max(nchans, 1) * 8)) * 2
    return max(cap, 8 * max(ctx, 512))
end

"""
    plan_segments(n_out, ctx, max_len) -> (nfft, hop, nseg)

Overlap-save plan for `n_out` output samples with `ctx` samples of context per
transform. It uses one transform when that fits `max_len`, and otherwise the
fewest balanced segments that do.
"""
function plan_segments(n_out::Integer, ctx::Integer, max_len::Integer)
    nseg = 1
    while true
        per = cld(n_out, nseg)
        nfft = next_fft_size(per + ctx)
        if nfft ≤ max_len || per ≤ 1
            hop = nfft - ctx
            return (nfft = nfft, hop = hop, nseg = cld(n_out, hop))
        end
        nseg += 1
    end
    return nothing
end

function _r2c_plan(n::Integer)
    return FFTW.plan_rfft(zeros(Float32, n); flags = FFTW.ESTIMATE, num_threads = 1)
end
function _c2r_plan(n::Integer)
    return FFTW.plan_brfft(
        zeros(ComplexF32, n ÷ 2 + 1), n; flags = FFTW.ESTIMATE, num_threads = 1
    )
end

function _geometry(p::DDMTFFTPlan, nfft::Int)
    return get!(p.geometries, nfft) do
        nbins = nfft ÷ 2 + 1
        stride = cld(nbins, BRUTE_TILE) * BRUTE_TILE
        nact, ndm = nactive(p.model), ndms(p.model)
        return Geometry(
            nfft,
            nbins,
            stride,
            _r2c_plan(nfft),
            _c2r_plan(nfft),
            zeros(Float32, stride, nact),
            zeros(Float32, stride, nact),
            zeros(ComplexF32, stride, ndm),
            [zeros(Float32, nfft) for _ in 1:p.ntasks],
            [zeros(ComplexF32, nbins) for _ in 1:p.ntasks],
        )
    end
end

# ---- public API ----

outeltype(::DDMTFFTPlan, ::Type) = Float32
outstartoffset(p::DDMTFFTPlan) = p.model.offset
outreffreq(p::DDMTFFTPlan, spec) = p.model.f_ref

# Too few samples give an empty output, not an error.
function checkinput(p::DDMTFFTPlan, nt, nf)
    return nf == nchans(p) ||
        throw(DimensionMismatch("I has $nf channels, the plan $(nchans(p))"))
end

function dedisperse_kernel!(
        out::AbstractMatrix{Float32}, x::AbstractMatrix{<:Real}, p::DDMTFFTPlan
    )
    return _fftdd!(out, x, p, p.model.guard)
end

# A stream keeps the `guard` samples before its next output, and its first block
# starts with `guard` zeros, so the buffer already holds the look-behind that
# `dedisperse_kernel!` pads with zeros.
streamhistory(p::DDMTFFTPlan) = p.model.guard

function dedisperse_stream!(
        out::AbstractMatrix{Float32}, X::AbstractMatrix{<:Real}, p::DDMTFFTPlan
    )
    n, nf = size(X)
    checkinput(p, n, nf)
    sz = (nsamples(p, n - p.model.guard), ndms(p))
    size(out) == sz ||
        throw(DimensionMismatch("output has size $(size(out)), expected $sz"))
    return _fftdd!(out, X, p, 0)
end

# Dedisperses `x`, taken to follow `lead` zero samples, into `out`.
function _fftdd!(
        out::AbstractMatrix{Float32},
        x::AbstractMatrix{<:Real},
        p::DDMTFFTPlan,
        lead::Int,
    )
    m = p.model
    n_out = size(out, 1)
    (n_out == 0 || ndms(m) == 0) && return out
    ctx = context(m)
    seg = plan_segments(n_out, ctx, p.max_segment)
    g = _geometry(p, seg.nfft)
    for s in 0:(seg.nseg - 1)
        p0 = s * seg.hop                 # combined position of the row's first sample
        cnt = min(seg.hop, n_out - p0)
        _forward!(g, p, x, p0, lead)
        if !isempty(p.runs)
            channel_sum_nufft!(g.out_spec, g.spec_re, g.spec_im, p, g.nbins, g.nfft)
        end
        channel_sum_brute!(
            g.out_spec,
            g.spec_re,
            g.spec_im,
            m,
            p.brute_dms,
            g.nbins,
            g.nfft,
            p.brute_scratch,
            p.ntasks,
        )
        _inverse!(out, g, p, p0, cnt)
    end
    return out
end

# ---- stages ----

# Forward R2C of each active channel's row of combined positions
# [p0, p0 + nfft). The combined series is `lead` zeros (`guard` of them, unless
# `x` starts with its own look-behind) followed by x, then zeros.
function _forward!(g::Geometry, p::DDMTFFTPlan, x, p0::Int, lead::Int)
    m = p.model
    nsamps = size(x, 1)
    tforeach(nactive(m); ntasks = p.ntasks) do a, tid
        row = g.rows[tid]
        crow = g.crows[tid]
        c = m.active[a]
        fill!(row, 0.0f0)
        lo = max(p0, lead)                     # combined positions holding data
        hi = min(p0 + g.nfft, lead + nsamps)
        @inbounds for q in lo:(hi - 1)
            row[q - p0 + 1] = Float32(x[q - lead + 1, c])
        end
        mul!(crow, g.r2c, row)
        re, im = g.spec_re, g.spec_im
        @inbounds for k in 1:g.nbins
            re[k, a] = real(crow[k])
            im[k, a] = imag(crow[k])
        end
    end
    return g
end

# Inverse C2R of each DM column. Transform samples
# [out_start, out_start + cnt) become output samples [p0, p0 + cnt).
function _inverse!(out, g::Geometry, p::DDMTFFTPlan, p0::Int, cnt::Int)
    g0 = out_start(p.model)
    scale = Float32(1 / g.nfft)
    tforeach(ndms(p.model); ntasks = p.ntasks) do d, tid
        row = g.rows[tid]
        crow = g.crows[tid]
        @inbounds for k in 1:g.nbins
            crow[k] = g.out_spec[k, d]
        end
        mul!(row, g.c2r, crow)
        @inbounds for j in 1:cnt
            out[p0 + j, d] = row[g0 + j] * scale
        end
    end
    return out
end

# ---- NUFFT channel sum ----

# For bin k and a run dm_d = dm0 + d ddm, the sum
#
#   Y(d) = Σ_c a_c exp(2πi d x_c),   x_c = k ddm rate_c / N,
#
# has a_c = X_c[k] exp(2πi k dm0 rate_c / N). Each strength is passed already
# centred, i.e. also times exp(2πi half x_c). The strength phase advances by a
# fixed step from bin to bin. It is anchored exactly in Float64 at the first
# bin of each NUFFT_BINS group and then rotated in Float64.

struct NufftScratch
    l0::Vector{Int32}
    u::Vector{Float32}
    ar::Vector{Float32}
    ai::Vector{Float32}
    ph::Vector{ComplexF64}     # strength phasor per channel
    st::Vector{ComplexF64}     # per-bin step per channel
    y::Vector{ComplexF32}      # one run's modes
    ybuf::Matrix{ComplexF32}   # NUFFT_BINS × ndm
    grids::Vector{NUFFTScratch}  # per run
end

function _nufft_scratch(p::DDMTFFTPlan)
    nact = nactive(p.model)
    maxc = maximum(r -> r.run.count, p.runs)
    return NufftScratch(
        zeros(Int32, nact),
        zeros(Float32, nact),
        zeros(Float32, nact),
        zeros(Float32, nact),
        zeros(ComplexF64, nact),
        zeros(ComplexF64, nact),
        zeros(ComplexF32, maxc),
        zeros(ComplexF32, NUFFT_BINS, ndms(p.model)),
        [NUFFTScratch(r.plan) for r in p.runs],
    )
end

"""
    channel_sum_nufft!(out_spec, spec_re, spec_im, plan, nbins, nfft)

Sets `out_spec[k, d]` for every trial `d` in the plan's NUFFT runs and every
bin `k ∈ 1:nbins`. The result is the same channel sum as
[`channel_sum_brute!`](@ref), accurate to `plan.tolerance`.
"""
function channel_sum_nufft!(
        out_spec::AbstractMatrix{ComplexF32},
        spec_re::Matrix{Float32},
        spec_im::Matrix{Float32},
        p::DDMTFFTPlan,
        nbins::Int,
        nfft::Int,
    )
    m = p.model
    nact = nactive(m)
    inv_n = 1 / nfft
    nruns = length(p.runs)
    # Per run and channel: x_c per bin (ddm rate_c / N), and the phase rate of
    # a_c folded with the centring shift half · x_c (turns per bin).
    xr = Matrix{Float64}(undef, nact, nruns)
    sr = Matrix{Float64}(undef, nact, nruns)
    for (q, nr) in enumerate(p.runs)
        r = nr.run
        shift = r.dm0 + nr.plan.half * r.ddm
        for a in 1:nact
            rt = m.rate[m.active[a]] * inv_n
            xr[a, q] = r.ddm * rt
            sr[a, q] = shift * rt
        end
    end
    ntasks = p.ntasks
    scratch = [_nufft_scratch(p) for _ in 1:min(ntasks, cld(nbins, NUFFT_BINS))]
    tforeach(cld(nbins, NUFFT_BINS); ntasks = length(scratch)) do gi, tid
        s = scratch[tid]
        k0 = (gi - 1) * NUFFT_BINS          # 0-based first bin of the group
        nk = min(NUFFT_BINS, nbins - k0)
        for (q, nr) in enumerate(p.runs)
            plan = nr.plan
            nf, hw = Float64(plan.nf), 0.5 * plan.w
            @inbounds for a in 1:nact
                s0, c0 = sincospi(2 * wrap_turns(k0 * sr[a, q]))
                s1, c1 = sincospi(2 * wrap_turns(sr[a, q]))
                s.ph[a] = ComplexF64(c0, s0)
                s.st[a] = ComplexF64(c1, s1)
            end
            y = view(s.y, 1:nr.run.count)
            for b in 1:nk
                k = k0 + b - 1
                @inbounds for a in 1:nact
                    s.l0[a], s.u[a] = locate(k * xr[a, q], nf, hw)
                    ph = s.ph[a]
                    xre, xim = spec_re[k + 1, a], spec_im[k + 1, a]
                    s.ar[a] = Float32(xre * real(ph) - xim * imag(ph))
                    s.ai[a] = Float32(xre * imag(ph) + xim * real(ph))
                    s.ph[a] = ph * s.st[a]
                end
                nufft1_points!(y, plan, s.l0, s.u, s.ar, s.ai, s.grids[q])
                @inbounds for (i, d) in enumerate(range(nr.run))
                    s.ybuf[b, d] = y[i]
                end
            end
        end
        # One contiguous block of nk bins per DM column.
        @inbounds for nr in p.runs, d in range(nr.run), b in 1:nk
            out_spec[k0 + b, d] = s.ybuf[b, d]
        end
    end
    return out_spec
end
