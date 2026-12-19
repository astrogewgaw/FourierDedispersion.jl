@testset "type-1 NUFFT" begin
    rng = Xoshiro(42)
    direct(x, a, M) =
        [sum(ComplexF64(a[j]) * cispi(2d * x[j]) for j in eachindex(x)) for d in 0:(M - 1)]

    @testset "tol=$tol M=$M" for tol in (1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5, 1.0e-6, 1.0e-7),
            M in (1, 2, 31, 32, 33, 1000)

        n = 300
        x = 4 .* randn(rng, n)
        a = randn(rng, ComplexF32, n)
        p = FD.NUFFTType1(M, tol)
        f = zeros(ComplexF32, M)
        FD.nufft1!(f, p, x, a)
        @test maximum(abs.(f .- direct(x, a, M))) ≤ 10tol * sum(abs, a)
    end

    @testset "centred strengths and scratch reuse" begin
        p = FD.NUFFTType1(64, 1.0e-6)
        s = FD.NUFFTScratch(p)
        x = rand(rng, 100)
        a = randn(rng, ComplexF32, 100)
        f1 = FD.nufft1!(zeros(ComplexF32, 64), p, x, a, s)
        ac = ComplexF32.(a .* cispi.(2p.half .* x))
        f2 = FD.nufft1!(zeros(ComplexF32, 64), p, x, ac, s; centred = true)
        @test f1 ≈ f2 rtol = 1.0e-5
        @test FD.nufft1!(zeros(ComplexF32, 64), p, Float64[], ComplexF32[], s) ==
            zeros(ComplexF32, 64)
    end

    @test_throws ArgumentError FD.NUFFTType1(0, 1.0e-6)
    @test_throws ArgumentError FD.NUFFTType1(10, 1.0e-9)
    @test_throws ArgumentError FD.NUFFTType1(10, 0.1)
end
