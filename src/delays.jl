"""
    UniformRun(first, count, dm0, ddm)

The DM trials `first:first+count-1` (1-based), spaced exactly
`dm0 + i * ddm` for `i = 0:count-1`. A single trial has `ddm = 0`.
"""
struct UniformRun
    first::Int
    count::Int
    dm0::Float64
    ddm::Float64
end

Base.range(r::UniformRun) = r.first:(r.first + r.count - 1)

"""
    DelayModel(f_min, f_max, nchans, tsamp, dms; f_ref = f_min, kill_mask = nothing, guard = 64)

Exact fractional dispersion delays for one band and DM grid. All values are in
Float64.

Channel `c` (1-based) is centred at `f_min + (c - 1/2) Δf`, with
`Δf = (f_max - f_min) / nchans`. Its delay rate in samples per pc/cm³ is
`rate[c] = KDM (f_c⁻² - f_ref⁻²) / tsamp`, which is negative above `f_ref`.
Trial `d` delays channel `c` by `τ[d, c] = dm[d] * rate[c]`. The dedispersed
series is

    y_d(t) = Σ_c x_c(t + offset + τ[d, c]),

where `offset = ceil(max(0, -min τ))` is computed over all channels, as dmt's
`DDMTPlan::get_time_offset()` does.

The grid is split into maximal uniformly spaced runs (see [`UniformRun`](@ref)).
Each trial of a run is snapped to exactly `dm0 + i * ddm`. The NUFFT needs
that form, and the brute-force sum uses the same values, so the two methods
agree.

`kill_mask[c]` false (or 0) leaves channel `c` out of the sum.
"""
struct DelayModel
    f_min::Float64
    f_max::Float64
    nchans::Int
    tsamp::Float64
    f_ref::Float64
    dm::Vector{Float64}
    rate::Vector{Float64}
    active::Vector{Int}
    runs::Vector{UniformRun}
    max_tau::Float64   # largest |τ| over active channels, in samples
    offset::Int        # constant delay offset, ≥ -min τ
    guard::Int         # look-behind and look-ahead of sinc interpolation
    max_delay::Int     # offset + ceil(largest positive τ) + guard
end

function DelayModel(f_min::Real, f_max::Real, nchans::Integer, tsamp::Real,
                    dms::AbstractVector{<:Real};
                    f_ref::Real = f_min, kill_mask = nothing, guard::Integer = 64)
    f_min < f_max || throw(ArgumentError("f_min must be < f_max"))
    nchans ≥ 1 || throw(ArgumentError("nchans must be ≥ 1"))
    tsamp > 0 || throw(ArgumentError("tsamp must be > 0"))
    f_ref > 0 || throw(ArgumentError("f_ref must be > 0"))
    guard ≥ 0 || throw(ArgumentError("guard must be ≥ 0"))
    dm = Float64.(collect(dms))
    all(v -> isfinite(v) && v ≥ 0, dm) ||
        throw(ArgumentError("DM trials must be finite and ≥ 0"))

    fmin, fmax, fref = Float64(f_min), Float64(f_max), Float64(f_ref)
    df = (fmax - fmin) / nchans
    k = KDM / Float64(tsamp)
    inv_ref = 1 / (fref * fref)
    rate = [k * (1 / (f * f) - inv_ref) for f in (fmin + (c - 0.5) * df for c in 1:nchans)]

    active = if kill_mask === nothing
        collect(1:nchans)
    else
        length(kill_mask) == nchans ||
            throw(ArgumentError("kill_mask must have nchans = $nchans entries"))
        findall(!iszero, kill_mask)
    end

    runs = detect_runs!(dm)

    lo, hi = isempty(dm) ? (0.0, 0.0) : extrema(dm)
    # The most negative delay: channels above f_ref at the largest DM (the
    # top channel's rate is the smallest), else none.
    rtop = rate[end]
    most_negative = rtop < 0 ? hi * rtop : lo * rtop
    offset = Int(ceil(max(0.0, -most_negative)))

    max_pos = 0.0
    max_neg = 0.0
    for c in active
        max_pos = max(max_pos, rate[c])
        max_neg = max(max_neg, -rate[c])
    end
    max_tau = hi * max(max_pos, max_neg)
    max_delay = offset + Int(ceil(hi * max_pos)) + guard
    return DelayModel(fmin, fmax, Int(nchans), Float64(tsamp), fref, dm, rate,
                      active, runs, max_tau, offset, Int(guard), max_delay)
end

"""
    DelayModel(f_min, f_max, nchans, tsamp, dm_min, dm_max, dm_step; kw...)

Linear DM grid `dm_min, dm_min + dm_step, …` up to `dm_max`.
"""
function DelayModel(f_min::Real, f_max::Real, nchans::Integer, tsamp::Real,
                    dm_min::Real, dm_max::Real, dm_step::Real; kw...)
    return DelayModel(f_min, f_max, nchans, tsamp, linear_dm_grid(dm_min, dm_max, dm_step); kw...)
end

"""
    linear_dm_grid(dm_min, dm_max, dm_step)

The trials `dm_min + i * dm_step` for `i = 0:floor((dm_max - dm_min) / dm_step)`.
"""
function linear_dm_grid(dm_min::Real, dm_max::Real, dm_step::Real)
    dm_step > 0 || throw(ArgumentError("dm_step must be > 0"))
    dm_min ≤ dm_max || throw(ArgumentError("dm_min must be ≤ dm_max"))
    n = floor(Int, (Float64(dm_max) - Float64(dm_min)) / Float64(dm_step)) + 1
    return [Float64(dm_min) + i * Float64(dm_step) for i in 0:(n - 1)]
end

ndms(m::DelayModel) = length(m.dm)
nactive(m::DelayModel) = length(m.active)

@inline tau(m::DelayModel, d::Integer, c::Integer) = m.dm[d] * m.rate[c]

"Samples of look-behind plus look-ahead that each transformed segment spends on context."
context(m::DelayModel) = m.guard + m.max_delay

"Index (0-based) within a segment's transform of the segment's first output sample."
out_start(m::DelayModel) = m.guard + m.offset

"True if `m` is one uniform run."
isuniform(m::DelayModel) = length(m.runs) == 1

# ---- uniform-run detection (dmt ddmt_fft_common.hpp) ----

# A grid stored in Float32 is dm0 + i * step rounded to Float32. Allow for that
# rounding (a few ulp of the largest DM), plus 1e-3 of the spacing.
_run_tol(step, a, b) = max(1e-3 * step, 8 * Float64(eps(Float32)) * max(abs(a), abs(b)))

# True if dm[i:j] lies within tolerance of the line through its endpoints.
function _fits(dm, i, j)
    step = (dm[j] - dm[i]) / (j - i)
    step > 0 || return false
    tol = _run_tol(step, dm[i], dm[j])
    for q in i:j
        abs(dm[q] - (dm[i] + step * (q - i))) > tol && return false
    end
    return true
end

"""
    detect_runs!(dm) -> Vector{UniformRun}

Splits `dm` into maximal uniformly spaced runs and snaps each run's trials to
exactly `dm0 + i * ddm`. The search is greedy: a run grows while each step
stays within tolerance of its first step. It then shrinks to the longest
prefix that fits the line through its endpoints. This stops a slowly varying
spacing, as in a continuous Levin grid, from chaining many near-equal steps
into one run that is not uniform.
"""
function detect_runs!(dm::Vector{Float64})
    n = length(dm)
    runs = UniformRun[]
    i = 1
    while i ≤ n
        j = i
        if i < n && dm[i + 1] > dm[i]
            s0 = dm[i + 1] - dm[i]
            j = i + 1
            while j < n
                s = dm[j + 1] - dm[j]
                abs(s - s0) > 2 * _run_tol(s0, dm[i], dm[j + 1]) && break
                j += 1
            end
            if !_fits(dm, i, j)
                lo, hi = i + 1, j  # lo always fits (two points); hi does not
                while hi - lo > 1
                    mid = lo + (hi - lo) ÷ 2
                    if _fits(dm, i, mid)
                        lo = mid
                    else
                        hi = mid
                    end
                end
                j = lo
            end
        end
        count = j - i + 1
        dm0 = dm[i]
        ddm = count > 1 ? (dm[j] - dm[i]) / (j - i) : 0.0
        for q in 0:(count - 1)
            dm[i + q] = dm0 + ddm * q
        end
        push!(runs, UniformRun(i, count, dm0, ddm))
        i = j + 1
    end
    return runs
end
