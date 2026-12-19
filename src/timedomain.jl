# Methods on TimeDomainRadioData's containers. A `DynamicSpectrum` carries its own
# frequencies and sampling time, and is put highest-frequency first with
# `descending`, so none of `fₕ`, `Δf`, `δt` need to be passed. Output sample `t`
# is the arrival time at `f_ref` of input sample `t + offset` (`offset` is 0 for
# the default `f_ref = fₕ`), so results start `offset` samples after the input,
# with `f_ref` as their `reffreq`.

# A channel mask is given in the order `spec` stores its channels; the plan works
# on the band highest-frequency first.
function _mask(spec::DynamicSpectrum, kill_mask)
    return kill_mask === nothing || spec.foff < 0 ? kill_mask : reverse(kill_mask)
end

"""
    DDMTFFTPlan(spec::DynamicSpectrum, dms; f_ref = fhigh(spec), kill_mask = nothing, kw...)
    DDMTFFTPlan(spec::DynamicSpectrum, dmₗ, dmₕ, ndms; kw...)

A [`DDMTFFTPlan`](@ref) for the channels and sampling time of `spec`.
`kill_mask`, if given, is in the order `spec` stores its channels.
"""
function DDMTFFTPlan(
        spec::DynamicSpectrum, dms::AbstractVector{<:Real}; kill_mask = nothing, kw...
    )
    return DDMTFFTPlan(
        fhigh(spec),
        bandwidth(spec),
        nchans(spec),
        sampletime(spec),
        dms;
        kill_mask = _mask(spec, kill_mask),
        kw...,
    )
end
