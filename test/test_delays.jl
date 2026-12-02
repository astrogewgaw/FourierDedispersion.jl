@testset "delay model" begin
    f_min, f_max, nchans, tsamp = 1200.0, 1600.0, 16, 1e-3

    @testset "rates and offset" begin
        m = FD.DelayModel(f_min, f_max, nchans, tsamp, 0.0, 30.0, 0.5; guard = 16)
        df = (f_max - f_min) / nchans
        fc = f_min + 2.5df
        @test m.rate[3] ≈ FD.KDM * (1 / fc^2 - 1 / f_min^2) / tsamp
        @test all(<(0), m.rate)                  # f_ref = f_min: all advances
        @test m.offset == ceil(Int, -30.0 * m.rate[end])
        @test m.max_delay == m.offset + 16       # nothing lags f_ref
        @test FD.context(m) == m.max_delay + 16
        @test FD.out_start(m) == 16 + m.offset
        @test FD.ndms(m) == 61

        top = FD.DelayModel(f_min, f_max, nchans, tsamp, [0.0, 10.0]; f_ref = f_max, guard = 0)
        @test all(>(0), top.rate)
        @test top.offset == 0
        @test top.max_delay == ceil(Int, 10.0 * top.rate[1])
    end

    @testset "kill mask" begin
        mask = trues(nchans); mask[[1, 5]] .= false
        m = FD.DelayModel(f_min, f_max, nchans, tsamp, [0.0, 1.0]; kill_mask = mask)
        @test m.active == setdiff(1:nchans, [1, 5])
        @test_throws ArgumentError FD.DelayModel(f_min, f_max, nchans, tsamp, [0.0]; kill_mask = trues(3))
    end

    @testset "uniform runs" begin
        lin = FD.DelayModel(f_min, f_max, nchans, tsamp, 0.0, 40.0, 0.5)
        @test FD.isuniform(lin)
        @test lin.runs[1].count == 81
        @test lin.runs[1].ddm ≈ 0.5

        # The grid stored in Float32 still counts as uniform, and is snapped.
        f32 = Float32.(0.1 .+ 0.3 .* (0:99))
        m32 = FD.DelayModel(f_min, f_max, nchans, tsamp, f32)
        @test FD.isuniform(m32)
        r = m32.runs[1]
        @test m32.dm == [r.dm0 + i * r.ddm for i in 0:99]

        mixed = [0.5 .* (0:39); 20.3; 21.7; 23.0; 24.0 .+ 0.75 .* (0:63)]
        mm = FD.DelayModel(f_min, f_max, nchans, tsamp, mixed)
        counts = [r.count for r in mm.runs]
        @test counts[1] == 40
        # Greedy detection pairs 23.0 with 24.0, so the 0.75 run keeps 63 trials.
        @test counts[end] == 63
        @test sum(counts) == length(mixed)
        @test mm.runs[end].ddm ≈ 0.75
        @test mm.runs[end].first == 45

        uneven = FD.DelayModel(f_min, f_max, nchans, tsamp, [0.0, 1.0, 3.0, 7.0])
        @test maximum(r.count for r in uneven.runs) ≤ 2

        @test_throws ArgumentError FD.DelayModel(f_min, f_max, nchans, tsamp, [-1.0])
    end
end
