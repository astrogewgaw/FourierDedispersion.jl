@testset "utils" begin
    @test FD.next_fft_size(1) == 2
    @test FD.next_fft_size(1000) == 1000
    @test FD.next_fft_size(1001) == 1008       # 2 * 504 = 2 * 2^3 3^2 7
    @test FD.next_fft_size(2 * 11) == 24
    @test all(iseven, FD.next_fft_size.(1:500))
    @test all(n -> FD.next_fft_size(n) ≥ n, 1:500)

    x, w = FD.gauss_legendre(20)
    @test sum(w) ≈ 2
    @test sum(w .* x .^ 6) ≈ 2 / 7
    @test sum(w .* cos.(x)) ≈ 2sin(1)

    @test FD.wrap_turns(3.25) == 0.25
    @test FD.wrap_turns(-0.75) == 0.25
    @test FD.dispersion_delay(1.0, 1000.0, Inf) ≈ FD.KDM / 1.0e6
end
