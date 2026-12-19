using Aqua
using FourierDedispersion
using Random
using Test
using TimeDomainRadioData

const FD = FourierDedispersion

@testset "FourierDedispersion.jl" begin
    include("test_utils.jl")
    include("test_delays.jl")
    include("test_nufft.jl")
    include("test_ddmtfft.jl")
    include("test_lorimer.jl")

    @testset "Aqua" begin
        Aqua.test_all(FourierDedispersion)
    end
end
