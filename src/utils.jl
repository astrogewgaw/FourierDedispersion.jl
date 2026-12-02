"""
    KDM

Dispersion constant in s MHz² cm³ / pc: `1 / 2.41e-4` (the TEMPO2 /
Manchester & Taylor 1972 convention, the same as dmt's `kDispConst`).
"""
const KDM = 1 / 2.41e-4

"""
    dispersion_delay(dm, f_lo, f_hi)

Dispersion delay in seconds of `f_lo` behind `f_hi` (both in MHz) at
dispersion measure `dm` (pc/cm³). `f_hi = Inf` gives the delay from infinite
frequency.
"""
dispersion_delay(dm, f_lo, f_hi) = KDM * dm * (inv(f_lo * f_lo) - inv(f_hi * f_hi))

function _is_smooth7(m::Integer)
    m < 1 && return false
    for p in (2, 3, 5, 7)
        while m % p == 0
            m ÷= p
        end
    end
    return m == 1
end

"""
    next_fft_size(n)

Smallest even length `≥ n` whose prime factors are all 2, 3, 5 or 7, which
FFTW transforms quickly. The length is even so that real-to-complex and
complex-to-real transforms keep a Nyquist bin.
"""
function next_fft_size(n::Integer)
    m = max(1, (n + 1) ÷ 2)
    while !_is_smooth7(m)
        m += 1
    end
    return 2m
end

"""
    wrap_turns(x)

`x` reduced to the range [-1/2, 1/2] modulo 1. Phases are wrapped in turns so
that they keep full precision before being rounded to Float32.
"""
@inline wrap_turns(x::Float64) = x - round(x)

"""
    gauss_legendre(n) -> (x, w)

Nodes and weights of `n`-point Gauss–Legendre quadrature on [-1, 1], found by
Newton iteration on Pₙ.
"""
function gauss_legendre(n::Integer)
    x = zeros(Float64, n)
    w = zeros(Float64, n)
    for i in 1:n
        z = cos(π * (i - 0.25) / (n + 0.5))
        dp = 0.0
        for _ in 1:100
            p0, p1 = 1.0, z
            for k in 2:n
                p0, p1 = p1, ((2k - 1) * z * p1 - (k - 1) * p0) / k
            end
            dp = n * (z * p1 - p0) / (z * z - 1)
            δ = p1 / dp
            z -= δ
            abs(δ) < 1e-16 && break
        end
        x[i] = z
        w[i] = 2 / ((1 - z * z) * dp * dp)
    end
    return x, w
end
