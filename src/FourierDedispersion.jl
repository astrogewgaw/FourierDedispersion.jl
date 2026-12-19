module FourierDedispersion

using DedispersionBase:
    KDM,
    AbstractDedispersionPlan,
    Dedisperser,
    @dedispersion_api,
    @planforms,
    chanfreq,
    checkband,
    dedisperse,
    dedisperse!,
    process!,
    reset!,
    tforeach,
    timefirst
using FFTW: FFTW
using LinearAlgebra: mul!
using TimeDomainRadioData: DynamicSpectrum, bandwidth, fhigh, sampletime

import DedispersionBase:
    checkinput,
    dedisperse_kernel!,
    dedisperse_stream!,
    outeltype,
    outreffreq,
    outstartoffset,
    streamhistory
import TimeDomainRadioData: dms, nchans, ndms, nsamples

export DDMTFFTPlan, Dedisperser, dedisperse, dedisperse!, dms, fftdd, fftdd!, max_delay
export method_used, ndms, nsamples, process!, reset!, suggested_nt

include("utils.jl")
include("delays.jl")
include("nufft.jl")
include("brute.jl")
include("ddmtfft.jl")
include("timedomain.jl")

@planforms DDMTFFTPlan
@dedispersion_api fftdd fftdd! DDMTFFTPlan

end
