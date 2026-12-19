module FourierDedispersion

using DedispersionBase: @dedispersion_api, @planforms, AbstractDedispersionPlan, Dedisperser, KDM, chanfreq,
    checkband, dedisperse, dedisperse!, process!, reset!, tforeach, timefirst
import DedispersionBase: checkinput, dedisperse_kernel!, dedisperse_stream!, outeltype, outreffreq,
    outstartoffset, streamhistory
using TimeDomainRadioData: DynamicSpectrum, bandwidth, fhigh, sampletime
import TimeDomainRadioData: dms, nchans, ndms, nsamples

export DDMTFFTPlan, Dedisperser, dedisperse, dedisperse!, dms, fftdd, fftdd!, max_delay, method_used, ndms,
    nsamples, process!, reset!, suggested_nt

include("utils.jl")
include("delays.jl")
include("nufft.jl")
include("brute.jl")
include("ddmtfft.jl")
include("timedomain.jl")

@planforms DDMTFFTPlan
@dedispersion_api fftdd fftdd! DDMTFFTPlan

end
