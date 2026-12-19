using FFTW: irfft, rfft

# Float64 reference with the same single transform: every (trial, channel)
# shifted by its own phase ramp, with no tiling, phasor recurrence or NUFFT.
function reference_fdd(p, x)
    m = p.model
    nsamps = size(x, 1)
    n_out = nsamples(p, nsamps)
    seg = FD.plan_segments(n_out, FD.context(m), p.max_segment)
    @assert seg.nseg == 1
    N = seg.nfft
    g0 = FD.out_start(m)
    out = zeros(n_out, FD.ndms(m))
    for c in m.active
        row = zeros(N)
        L = min(N, m.guard + nsamps)
        row[(m.guard + 1):L] .= x[1:(L - m.guard), c]
        X = rfft(row)
        for d in 1:FD.ndms(m)
            Y = X .* cispi.(2 .* (0:(N ÷ 2)) .* (m.dm[d] * m.rate[c]) ./ N)
            out[:, d] .+= irfft(Y, N)[(g0 + 1):(g0 + n_out)]
        end
    end
    return out
end

relerr(a, b) = maximum(abs.(a .- b)) / maximum(abs, b)

@testset "DDMT-FFT" begin
    FH, BW, NCHANS, TSAMP = 1600.0, 400.0, 16, 1.0e-3
    rng = Xoshiro(7)

    @testset "method resolution and properties" begin
        lin = DDMTFFTPlan(FH, BW, NCHANS, TSAMP, 0.0:0.5:30.0)
        @test lin.method === :nufft
        @test method_used(lin) == "nufft"
        @test lin.model.guard == 64
        @test max_delay(lin) > 64
        @test nsamples(lin, max_delay(lin) + 5) == 5
        @test nsamples(lin, 3) == 0
        @test suggested_nt(lin) ≥ 4 * max_delay(lin)

        uneven = DDMTFFTPlan(FH, BW, NCHANS, TSAMP, [0.0, 1.0, 3.0, 7.0])
        @test uneven.method === :brute
        @test method_used(uneven) == "brute"
        # A short uniform grid uses the NUFFT only when asked to.
        short = [0.0, 1.0, 2.0]
        @test DDMTFFTPlan(FH, BW, NCHANS, TSAMP, short).method === :brute
        @test DDMTFFTPlan(FH, BW, NCHANS, TSAMP, short; method = :nufft).method ===
            :nufft
        @test_throws ArgumentError DDMTFFTPlan(
            FH, BW, NCHANS, TSAMP, [0.0, 1.0, 3.0]; method = :nufft
        )
        @test_throws ArgumentError DDMTFFTPlan(
            FH, BW, NCHANS, TSAMP, 0.0:1.0:10.0; method = :x
        )
    end

    @testset "against a Float64 reference ($method)" for method in (:brute, :nufft)
        x = randn(rng, Float32, 1500, NCHANS)
        p = DDMTFFTPlan(FH, BW, NCHANS, TSAMP, 0.0:0.5:40.0; guard = 16, method)
        y = fftdd(transpose(x), p)
        @test size(y) == (1500 - max_delay(p), 81)
        @test eltype(y) == Float32
        @test relerr(y, reference_fdd(p, x)) < (method === :brute ? 2.0e-6 : 1.0e-5)

        # f_ref below the band: negative delays, an offset instead of look-ahead.
        @test p.model.offset == 0
        q = DDMTFFTPlan(
            FH, BW, NCHANS, TSAMP, 0.0:0.25:20.0; f_ref = FH - BW, guard = 8, method
        )
        @test q.model.offset > 0
        @test relerr(fftdd(transpose(x), q), reference_fdd(q, x)) < 1.0e-5
    end

    @testset "layouts and plan-free form" begin
        x = randn(rng, Float32, 1500, NCHANS)
        p = DDMTFFTPlan(FH, BW, NCHANS, TSAMP, 0.0:0.5:40.0; guard = 16)
        y = fftdd(transpose(x), p)
        @test fftdd(permutedims(x), p) == y
        @test fftdd(x', p) == y
        @test fftdd(PermutedDimsArray(x, (2, 1)), p) == y
        @test fftdd!(similar(y), transpose(x), p) == y
        @test fftdd(
            permutedims(x),
            FH,
            BW,
            TSAMP,
            FD.linear_dm_grid(0.0, 40.0, 0.5);
            guard = 16,
        ) == y
        @test ndms(p) == 81 && dms(p) == p.model.dm
        @test fftdd(transpose(x), FH, BW, TSAMP, 0.0, 40.0, 81; guard = 16) == y
        @test DDMTFFTPlan(FH, BW, NCHANS, TSAMP, 0.0, 40.0, 81; guard = 16).model.dm ==
            p.model.dm
        @test fftdd!(
            similar(y), transpose(x), FH, BW, TSAMP, 0.0, 40.0, 81; guard = 16
        ) == y
        @test dedisperse(transpose(x), p) == y
        @test_throws DimensionMismatch fftdd(randn(Float32, NCHANS + 1, 1500), p)
    end

    @testset "NUFFT matches brute force" begin
        kw = (guard = 16,)
        x = randn(rng, Float32, 1500, NCHANS)
        a = fftdd(
            transpose(x),
            DDMTFFTPlan(FH, BW, NCHANS, TSAMP, 0.0:0.5:40.0; method = :brute, kw...),
        )
        b = fftdd(
            transpose(x),
            DDMTFFTPlan(FH, BW, NCHANS, TSAMP, 0.0:0.5:40.0; method = :nufft, kw...),
        )
        @test maximum(abs.(b .- a)) ≤ 1.0e-5 * maximum(abs, a)

        # Piecewise-uniform grid: two NUFFT runs, the rest by brute force.
        dms = Float32.([0.5 .* (0:39); 20.3; 21.7; 23.0; 24.0 .+ 0.75 .* (0:63)])
        mixed = DDMTFFTPlan(FH, BW, NCHANS, TSAMP, dms; kw...)
        brute = DDMTFFTPlan(FH, BW, NCHANS, TSAMP, dms; method = :brute, kw...)
        @test method_used(mixed) == "piecewise_nufft"
        @test length(mixed.runs) == 2
        a = fftdd(transpose(x), brute)
        b = fftdd(transpose(x), mixed)
        @test maximum(abs.(b .- a)) ≤ 1.0e-5 * maximum(abs, a)

        # Many channels and a long grid, past one brute tile and DM block.
        x2 = randn(rng, Float32, 3000, 96)
        p1 = DDMTFFTPlan(FH, BW, 96, TSAMP, 0.0:1.0:100.0; method = :brute, guard = 16)
        p2 = DDMTFFTPlan(FH, BW, 96, TSAMP, 0.0:1.0:100.0; method = :nufft, guard = 16)
        a = fftdd(transpose(x2), p1)
        @test relerr(a, reference_fdd(p1, x2)) < 2.0e-6
        @test maximum(abs.(fftdd(transpose(x2), p2) .- a)) ≤
            1.0e-5 * maximum(abs, a)
    end

    @testset "kill mask" begin
        mask = trues(NCHANS)
        mask[[1, 9, 15]] .= false
        x = randn(rng, Float32, 1200, NCHANS)
        xz = copy(x)
        xz[:, .!mask] .= 0
        for method in (:brute, :nufft)
            pm = DDMTFFTPlan(
                FH,
                BW,
                NCHANS,
                TSAMP,
                0.0:0.5:40.0;
                kill_mask = mask,
                method,
                guard = 16,
            )
            pz = DDMTFFTPlan(FH, BW, NCHANS, TSAMP, 0.0:0.5:40.0; method, guard = 16)
            @test fftdd(transpose(x), pm) ≈ fftdd(transpose(xz), pz) rtol = 1.0e-5
        end
    end

    @testset "overlap-save segments" begin
        guard = 64
        x = randn(rng, Float32, 20_000, NCHANS)
        one = DDMTFFTPlan(FH, BW, NCHANS, TSAMP, 0.0:0.5:40.0; guard)
        segd = DDMTFFTPlan(
            FH, BW, NCHANS, TSAMP, 0.0:0.5:40.0; guard, max_segment = 1024
        )
        n_out = nsamples(one, size(x, 1))
        @test FD.plan_segments(n_out, FD.context(segd.model), segd.max_segment).nseg >
            1
        a = fftdd(transpose(x), one)
        b = fftdd(transpose(x), segd)
        # Sinc truncation at segment edges: about 1/(π√guard) of the per-sample noise.
        rms(v) = sqrt(sum(abs2, v) / length(v))
        @test rms(b .- a) < rms(a) / (π * sqrt(guard))
        @test maximum(abs.(b .- a)) < 0.5 * maximum(abs, a)
    end

    @testset "tasks give identical results" begin
        x = randn(rng, Float32, 4000, 48)
        for method in (:brute, :nufft)
            p1 = DDMTFFTPlan(FH, BW, 48, TSAMP, 0.0:0.5:80.0; method, ntasks = 1)
            p4 = DDMTFFTPlan(FH, BW, 48, TSAMP, 0.0:0.5:80.0; method, ntasks = 4)
            @test fftdd(transpose(x), p1) == fftdd(transpose(x), p4)
        end
    end

    @testset "dispersed pulse" begin
        nch, tsamp, nsamps, σ, dm_true = 64, 1.0e-3, 2048, 1.5, 20.0
        m = FD.DelayModel(FH, BW, nch, tsamp, [dm_true])
        # Gaussian pulse arriving at f_ref at (fractional) sample T: in channel c
        # it peaks at T + τ_c, sampled exactly.
        function pulse(T)
            wf = zeros(Float32, nsamps, nch)
            for c in 1:nch, t in 0:(nsamps - 1)
                wf[t + 1, c] = exp(-(t - (T + dm_true * m.rate[c]))^2 / (2σ^2))
            end
            return wf
        end
        p = DDMTFFTPlan(FH, BW, nch, tsamp, 0.0:0.25:40.0)
        M = p.model.offset
        d_true = findfirst(==(dm_true), p.model.dm)

        # σ = 1.5 samples keeps the pulse band-limited (its spectrum is ~1e-5 at Nyquist).
        # Whole-sample arrival: the global peak is at the true (DM, t), and it
        # equals the fully aligned sum.
        T = 900.0
        x = pulse(T)
        y = fftdd(transpose(x), p)
        t_pk, d_pk = Tuple(argmax(y))
        @test d_pk == d_true
        @test t_pk - 1 == T - M
        @test y[t_pk, d_pk] ≈ nch rtol = 1.0e-4

        # Rounding each delay to a whole sample, as time-domain DDMT does,
        # smears the pulse.
        best_int = maximum(
            t -> sum(
                x[t + 1 + M + round(Int, dm_true * m.rate[c]), c] for c in 1:nch
            ),
            0:(nsamps - max_delay(p) - 1),
        )
        # Expected loss ≈ E[u²]/(2σ²) = 1/(24σ²), about 1.9% at σ = 1.5.
        @test y[t_pk, d_pk] > 1.01 * best_int

        # Fractional arrival: at the true DM every channel is interpolated to
        # the same sub-sample phase, so both neighbours of T match the analytic
        # pulse.
        T = 900.37
        y = fftdd(transpose(pulse(T)), p)
        t0 = floor(Int, T) - M                    # 0-based output sample
        @test y[t0 + 1, d_true] ≈ nch * exp(-(T - floor(T))^2 / (2σ^2)) rtol =
            1.0e-4
        @test y[t0 + 2, d_true] ≈ nch * exp(-(ceil(T) - T)^2 / (2σ^2)) rtol = 1.0e-4
    end

    # Every output depends a little on samples beyond `guard` (the tails of the
    # band-limited interpolation), so the result depends on how the data are
    # cut, into overlap-save segments or stream blocks, to about that level.
    @testset "streaming: $method, blocks of $nb" for method in (:brute, :nufft),
            nb in (1, 97, 1000)

        x = randn(rng, Float32, 4000, NCHANS)
        p = DDMTFFTPlan(FH, BW, NCHANS, TSAMP, 0.0:0.5:40.0; method)
        ref = fftdd(transpose(x), p)
        sd = Dedisperser(p)
        @test process!(sd, transpose(x)) == ref
        segerr = relerr(
            fftdd(
                transpose(x),
                DDMTFFTPlan(
                    FH, BW, NCHANS, TSAMP, 0.0:0.5:40.0; method, max_segment = 1024
                ),
            ),
            ref,
        )
        reset!(sd)
        outs = [
            process!(sd, transpose(x[t:min(t + nb - 1, end), :])) for
                t in 1:nb:size(x, 1)
        ]
        out = reduce(vcat, outs)
        @test size(out) == size(ref)
        @test relerr(out, ref) < 2segerr
    end
end
