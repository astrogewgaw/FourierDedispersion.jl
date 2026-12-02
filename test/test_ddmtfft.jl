using FFTW: irfft, rfft

# Float64 reference with the same single transform: every (trial, channel)
# shifted by its own phase ramp, with no tiling, phasor recurrence or NUFFT.
function reference_fdd(p, x)
    m = p.model
    nsamps = size(x, 1)
    n_out = output_nsamps(p, nsamps)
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
    F_MIN, F_MAX, NCHANS, TSAMP = 1200.0, 1600.0, 16, 1e-3
    rng = Xoshiro(7)

    @testset "method resolution and properties" begin
        lin = DDMTFFTPlan(F_MIN, F_MAX, NCHANS, TSAMP, 0.0, 30.0, 0.5)
        @test lin.method === :nufft
        @test method_used(lin) == "nufft"
        @test lin.model.guard == 64
        @test max_delay(lin) > 64
        @test output_nsamps(lin, max_delay(lin) + 5) == 5
        @test output_nsamps(lin, 3) == 0
        @test suggested_nsamps(lin) ≥ 4 * max_delay(lin)

        uneven = DDMTFFTPlan(F_MIN, F_MAX, NCHANS, TSAMP, [0.0, 1.0, 3.0, 7.0])
        @test uneven.method === :brute
        @test method_used(uneven) == "brute"
        # A short uniform grid uses the NUFFT only when asked to.
        short = [0.0, 1.0, 2.0]
        @test DDMTFFTPlan(F_MIN, F_MAX, NCHANS, TSAMP, short).method === :brute
        @test DDMTFFTPlan(F_MIN, F_MAX, NCHANS, TSAMP, short; method = :nufft).method === :nufft
        @test_throws ArgumentError DDMTFFTPlan(F_MIN, F_MAX, NCHANS, TSAMP, [0.0, 1.0, 3.0]; method = :nufft)
        @test_throws ArgumentError DDMTFFTPlan(F_MIN, F_MAX, NCHANS, TSAMP, 0.0, 10.0, 1.0; method = :x)
    end

    @testset "against a Float64 reference ($method)" for method in (:brute, :nufft)
        x = randn(rng, Float32, 1500, NCHANS)
        p = DDMTFFTPlan(F_MIN, F_MAX, NCHANS, TSAMP, 0.0, 40.0, 0.5; guard = 16, method)
        y = dedisperse(p, x)
        @test size(y) == (1500 - max_delay(p), 81)
        @test eltype(y) == Float32
        @test relerr(y, reference_fdd(p, x)) < (method === :brute ? 2e-6 : 1e-5)

        # f_ref = f_max: positive delays, look-ahead instead of an offset.
        q = DDMTFFTPlan(F_MIN, F_MAX, NCHANS, TSAMP, 0.0, 20.0, 0.25; f_ref = F_MAX, guard = 8, method)
        @test q.model.offset == 0
        @test relerr(dedisperse(q, x), reference_fdd(q, x)) < 1e-5
    end

    @testset "NUFFT matches brute force" begin
        kw = (guard = 16,)
        x = randn(rng, Float32, 1500, NCHANS)
        a = dedisperse(DDMTFFTPlan(F_MIN, F_MAX, NCHANS, TSAMP, 0.0, 40.0, 0.5; method = :brute, kw...), x)
        b = dedisperse(DDMTFFTPlan(F_MIN, F_MAX, NCHANS, TSAMP, 0.0, 40.0, 0.5; method = :nufft, kw...), x)
        @test maximum(abs.(b .- a)) ≤ 1e-5 * maximum(abs, a)

        # Piecewise-uniform grid: two NUFFT runs, the rest by brute force.
        dms = Float32.([0.5 .* (0:39); 20.3; 21.7; 23.0; 24.0 .+ 0.75 .* (0:63)])
        mixed = DDMTFFTPlan(F_MIN, F_MAX, NCHANS, TSAMP, dms; kw...)
        brute = DDMTFFTPlan(F_MIN, F_MAX, NCHANS, TSAMP, dms; method = :brute, kw...)
        @test method_used(mixed) == "piecewise_nufft"
        @test length(mixed.runs) == 2
        a = dedisperse(brute, x)
        b = dedisperse(mixed, x)
        @test maximum(abs.(b .- a)) ≤ 1e-5 * maximum(abs, a)

        # Many channels and a long grid, past one brute tile and DM block.
        x2 = randn(rng, Float32, 3000, 96)
        p1 = DDMTFFTPlan(F_MIN, F_MAX, 96, TSAMP, 0.0, 100.0, 1.0; method = :brute, guard = 16)
        p2 = DDMTFFTPlan(F_MIN, F_MAX, 96, TSAMP, 0.0, 100.0, 1.0; method = :nufft, guard = 16)
        a = dedisperse(p1, x2)
        @test relerr(a, reference_fdd(p1, x2)) < 2e-6
        @test maximum(abs.(dedisperse(p2, x2) .- a)) ≤ 1e-5 * maximum(abs, a)
    end

    @testset "kill mask" begin
        mask = trues(NCHANS); mask[[2, 9, 16]] .= false
        x = randn(rng, Float32, 1200, NCHANS)
        xz = copy(x); xz[:, .!mask] .= 0
        for method in (:brute, :nufft)
            pm = DDMTFFTPlan(F_MIN, F_MAX, NCHANS, TSAMP, 0.0, 40.0, 0.5; kill_mask = mask, method, guard = 16)
            pz = DDMTFFTPlan(F_MIN, F_MAX, NCHANS, TSAMP, 0.0, 40.0, 0.5; method, guard = 16)
            @test dedisperse(pm, x) ≈ dedisperse(pz, xz) rtol = 1e-5
        end
    end

    @testset "overlap-save segments" begin
        guard = 64
        x = randn(rng, Float32, 20_000, NCHANS)
        one = DDMTFFTPlan(F_MIN, F_MAX, NCHANS, TSAMP, 0.0, 40.0, 0.5; guard)
        segd = DDMTFFTPlan(F_MIN, F_MAX, NCHANS, TSAMP, 0.0, 40.0, 0.5; guard, max_segment = 1024)
        n_out = output_nsamps(one, size(x, 1))
        @test FD.plan_segments(n_out, FD.context(segd.model), segd.max_segment).nseg > 1
        a = dedisperse(one, x)
        b = dedisperse(segd, x)
        # Sinc truncation at segment edges: about 1/(π√guard) of the per-sample noise.
        rms(v) = sqrt(sum(abs2, v) / length(v))
        @test rms(b .- a) < rms(a) / (π * sqrt(guard))
        @test maximum(abs.(b .- a)) < 0.5 * maximum(abs, a)
    end

    @testset "tasks give identical results" begin
        x = randn(rng, Float32, 4000, 48)
        for method in (:brute, :nufft)
            p1 = DDMTFFTPlan(F_MIN, F_MAX, 48, TSAMP, 0.0, 80.0, 0.5; method, ntasks = 1)
            p4 = DDMTFFTPlan(F_MIN, F_MAX, 48, TSAMP, 0.0, 80.0, 0.5; method, ntasks = 4)
            @test dedisperse(p1, x) == dedisperse(p4, x)
        end
    end

    @testset "dispersed pulse" begin
        nch, tsamp, nsamps, σ, dm_true = 64, 1e-3, 2048, 1.5, 20.0
        m = DelayModel(F_MIN, F_MAX, nch, tsamp, [dm_true])
        # Gaussian pulse arriving at f_ref at (fractional) sample T: in channel c
        # it peaks at T + τ_c, sampled exactly.
        function pulse(T)
            wf = zeros(Float32, nsamps, nch)
            for c in 1:nch, t in 0:(nsamps - 1)
                wf[t + 1, c] = exp(-(t - (T + dm_true * m.rate[c]))^2 / (2σ^2))
            end
            return wf
        end
        p = DDMTFFTPlan(F_MIN, F_MAX, nch, tsamp, 0.0, 40.0, 0.25)
        M = p.model.offset
        d_true = findfirst(==(dm_true), p.model.dm)

        # σ = 1.5 samples keeps the pulse band-limited (its spectrum is ~1e-5 at Nyquist).
        # Whole-sample arrival: the global peak is at the true (DM, t), and it
        # equals the fully aligned sum.
        T = 900.0
        x = pulse(T)
        y = dedisperse(p, x)
        t_pk, d_pk = Tuple(argmax(y))
        @test d_pk == d_true
        @test t_pk - 1 == T - M
        @test y[t_pk, d_pk] ≈ nch rtol = 1e-4

        # Rounding each delay to a whole sample, as time-domain DDMT does,
        # smears the pulse.
        best_int = maximum(t -> sum(x[t + 1 + M + round(Int, dm_true * m.rate[c]), c] for c in 1:nch),
                           0:(nsamps - max_delay(p) - 1))
        # Expected loss ≈ E[u²]/(2σ²) = 1/(24σ²), about 1.9% at σ = 1.5.
        @test y[t_pk, d_pk] > 1.01 * best_int

        # Fractional arrival: at the true DM every channel is interpolated to
        # the same sub-sample phase, so both neighbours of T match the analytic
        # pulse.
        T = 900.37
        y = dedisperse(p, pulse(T))
        t0 = floor(Int, T) - M                    # 0-based output sample
        @test y[t0 + 1, d_true] ≈ nch * exp(-(T - floor(T))^2 / (2σ^2)) rtol = 1e-4
        @test y[t0 + 2, d_true] ≈ nch * exp(-(ceil(T) - T)^2 / (2σ^2)) rtol = 1e-4
    end
end
