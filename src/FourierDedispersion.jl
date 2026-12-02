module FourierDedispersion

using FFTW
using LinearAlgebra

export DelayModel, DDMTFFTPlan, dedisperse, dedisperse!, output_nsamps, method_used,
       max_delay, suggested_nsamps, NUFFTType1, NUFFTScratch, nufft1!, KDM

include("utils.jl")
include("delays.jl")
include("nufft.jl")
include("threads.jl")
include("brute.jl")
include("ddmtfft.jl")

end
