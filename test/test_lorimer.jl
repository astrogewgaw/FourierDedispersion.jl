# FRB 010724, the Lorimer burst: 2 s of Parkes data around the burst, at a DM
# of 375 pc cm⁻³. After its SIGPROC header come 2000 spectra of 96 channels of
# 3 MHz, highest first (centred at 1516.5 MHz), one every millisecond.
function lorimer()
    return reshape(
        read(joinpath(@__DIR__, "data", "frb010724.fil"))[(end - 96 * 2000 + 1):end],
        96,
        :,
    )
end

@testset "FRB 010724, the Lorimer burst" begin
    I = lorimer()
    p = DDMTFFTPlan(1516.5, 288.0, 96, 1.0e-3, collect(275.0:1.0:475.0))
    DMT = fftdd(I, p)
    t, d = Tuple(argmax(DMT))
    @test abs(dms(p)[d] - 375) ≤ 10
    @test abs(t - 690) ≤ 3
    @test argmax(DMT[:, findfirst(==(375.0), dms(p))]) == 690
end

@testset "TimeDomainRadioData" begin
    I = lorimer()
    spec = DynamicSpectrum(
        I;
        fch1 = 1516.5,
        foff = -3.0,
        tsamp = 1.0e-3,
        tstart = 52133.0,
        info = ObservationInfo(source = "FRB 010724"),
    )
    grid = collect(275.0:1.0:475.0)
    p = DDMTFFTPlan(spec, grid)
    ref = DDMTFFTPlan(1516.5, 288.0, 96, 1.0e-3, grid)
    @test p.model.rate == ref.model.rate

    dmt = fftdd(spec, p)
    @test dmt isa DMTransform{Float32}
    @test parent(dmt) == fftdd(I, ref)
    @test dms(dmt) == dms(p)
    @test ndms(dmt) == ndms(p) == 201
    @test nsamples(dmt) == nsamples(p, spec) == nsamples(p, 2000)
    @test (sampletime(dmt), starttime(dmt), source(dmt)) ==
        (1.0e-3, 52133.0, "FRB 010724")
    @test reffreq(dmt) == 1516.5
    @test parent(fftdd(spec, grid)) == parent(dmt)
    @test dms(DDMTFFTPlan(spec, 275.0, 475.0, 201)) == dms(p)
    t, d = Tuple(argmax(dmt))
    @test abs(dms(dmt)[d] - 375) ≤ 10
    @test abs(times(dmt)[t] - 0.689) ≤ 0.003

    out = similar(parent(dmt))
    r = fftdd!(out, spec, p)
    @test r isa DMTransform && parent(r) === out && r == dmt

    # The same band stored lowest frequency first gives the same result, and a
    # channel mask follows the storage order.
    up = DynamicSpectrum(reverse(I; dims = 1); fch1 = 1231.5, foff = 3.0, tsamp = 1.0e-3)
    @test parent(fftdd(up, p)) == parent(dmt)
    mask = trues(96)
    mask[1:10] .= false            # the top 10 channels
    upmask = reverse(mask)                           # the same channels, in `up`'s order
    @test parent(fftdd(up, grid; kill_mask = upmask)) ==
        parent(fftdd(spec, grid; kill_mask = mask))
    @test parent(fftdd(spec, grid; kill_mask = mask)) != parent(dmt)

    # A reference frequency below the band's top shifts the start time.
    low = fftdd(spec, grid; f_ref = 1400.0)
    off = DDMTFFTPlan(spec, grid; f_ref = 1400.0).model.offset
    @test off > 0
    @test starttime(low) ≈ 52133.0 + off * 1.0e-3 / 86400
    @test reffreq(low) == 1400.0

    # Data stored time-first, behind a lazy transpose.
    tf = DynamicSpectrum(
        transpose(permutedims(I)); fch1 = 1516.5, foff = -3.0, tsamp = 1.0e-3
    )
    @test parent(fftdd(tf, p)) == parent(dmt)
end
