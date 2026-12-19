@testset "delay model" begin
    fₕ, Δf, nchans, tsamp = 1600.0, 400.0, 16, 1.0e-3

    @testset "rates and offset" begin
        m = FD.DelayModel(fₕ, Δf, nchans, tsamp, 0.0, 30.0, 0.5; guard = 16)
        fc = fₕ - 2Δf / nchans                   # centre of channel 3
        @test m.rate[3] ≈ FD.KDM * (1 / fc^2 - 1 / fₕ^2) / tsamp
        @test m.rate[1] == 0                     # f_ref = fₕ: all lag the top
        @test all(≥(0), m.rate) && issorted(m.rate)
        @test m.offset == 0
        @test m.max_delay == ceil(Int, 30.0 * m.rate[end]) + 16
        @test FD.context(m) == m.max_delay + 16
        @test FD.out_start(m) == 16
        @test FD.ndms(m) == 61
        @test FD.dms(m) == m.dm

        below = FD.DelayModel(fₕ, Δf, nchans, tsamp, [0.0, 10.0]; f_ref = 1000.0, guard = 0)
        @test all(<(0), below.rate)
        @test below.offset == ceil(Int, -10.0 * below.rate[1])
        @test below.max_delay == below.offset

        @test_throws ArgumentError FD.DelayModel(fₕ, -Δf, nchans, tsamp, [0.0])
        @test_throws ArgumentError FD.DelayModel(100.0, 400.0, nchans, tsamp, [0.0])
    end

    @testset "kill mask" begin
        mask = trues(nchans)
        mask[[1, 5]] .= false
        m = FD.DelayModel(fₕ, Δf, nchans, tsamp, [0.0, 1.0]; kill_mask = mask)
        @test m.active == setdiff(1:nchans, [1, 5])
        @test_throws ArgumentError FD.DelayModel(
            fₕ, Δf, nchans, tsamp, [0.0]; kill_mask = trues(3)
        )
    end

    @testset "uniform runs" begin
        lin = FD.DelayModel(fₕ, Δf, nchans, tsamp, 0.0, 40.0, 0.5)
        @test FD.isuniform(lin)
        @test lin.runs[1].count == 81
        @test lin.runs[1].ddm ≈ 0.5

        # The grid stored in Float32 still counts as uniform, and is snapped.
        f32 = Float32.(0.1 .+ 0.3 .* (0:99))
        m32 = FD.DelayModel(fₕ, Δf, nchans, tsamp, f32)
        @test FD.isuniform(m32)
        r = m32.runs[1]
        @test m32.dm == [r.dm0 + i * r.ddm for i in 0:99]

        mixed = [0.5 .* (0:39); 20.3; 21.7; 23.0; 24.0 .+ 0.75 .* (0:63)]
        mm = FD.DelayModel(fₕ, Δf, nchans, tsamp, mixed)
        counts = [r.count for r in mm.runs]
        @test counts[1] == 40
        # Greedy detection pairs 23.0 with 24.0, so the 0.75 run keeps 63 trials.
        @test counts[end] == 63
        @test sum(counts) == length(mixed)
        @test mm.runs[end].ddm ≈ 0.75
        @test mm.runs[end].first == 45

        uneven = FD.DelayModel(fₕ, Δf, nchans, tsamp, [0.0, 1.0, 3.0, 7.0])
        @test maximum(r.count for r in uneven.runs) ≤ 2

        @test_throws ArgumentError FD.DelayModel(fₕ, Δf, nchans, tsamp, [-1.0])
    end
end
