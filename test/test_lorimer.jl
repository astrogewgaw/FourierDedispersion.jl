# FRB 010724, the Lorimer burst: 2 s of Parkes data around the burst, at a DM
# of 375 pc cm⁻³. After its SIGPROC header come 2000 spectra of 96 channels of
# 3 MHz, highest first (centred at 1516.5 MHz), one every millisecond.
lorimer() = reshape(read(joinpath(@__DIR__, "data", "frb010724.fil"))[end-96*2000+1:end], 96, :)

@testset "FRB 010724, the Lorimer burst" begin
    I = lorimer()
    p = DDMTFFTPlan(1516.5, 288.0, 96, 1e-3, collect(275.0:1.0:475.0))
    DMT = fftdd(I, p)
    t, d = Tuple(argmax(DMT))
    @test abs(dms(p)[d] - 375) ≤ 10
    @test abs(t - 690) ≤ 3
    @test argmax(DMT[:, findfirst(==(375.0), dms(p))]) == 690
end
