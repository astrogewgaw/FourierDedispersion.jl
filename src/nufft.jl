# 1D type-1 non-uniform FFT with the "exponential of semicircle" (ES) kernel of
# Barnett, Magland & af Klinteberg (2019), SIAM J. Sci. Comput. 41, C479.
# Port of dmt's lib/cpu/nufft_cpu.cpp.

const NUFFT_PAD = 16          # grid padding (cells) on each side, ≥ widest kernel
const NUFFT_MAX_WIDTH = 8
const NUFFT_TOL_RANGE = (1.0e-7, 1.0e-2)

"""
    NUFFTType1(modes, tol)

Plan of a 1D type-1 NUFFT with `modes` = M output modes and target relative
accuracy `tol` (1e-7 … 1e-2). The plan computes

    f[d + 1] = Σ_j a_j exp(+2πi d x_j),   d = 0, …, M - 1,

for real points `x_j` in turns (only `x_j mod 1` matters) and complex
strengths `a_j`. The accuracy is about `tol * Σ_j |a_j|`.

Algorithm, with upsampling factor σ = 2:

1. Shift to the centred modes `m = d - half`, where `half = M ÷ 2`.
2. Spread every point onto a periodic grid of `nf ≥ 2M` cells, with kernel
   width `w = ceil(-log10 tol) + 1` and `ψ(z) = exp(β(√(1 - z²) - 1))`,
   `β = 2.30 w`.
3. Take one length-`nf` FFT with the + sign.
4. Divide the wanted modes by the kernel's Fourier transform `Ψ̂(m)`.

The kernel is evaluated as a polynomial in each cell (a Chebyshev fit
converted to monomials, evaluated by Horner), as in FINUFFT and dmt.

The plan is immutable and safe to share across tasks. Each task needs its own
[`NUFFTScratch`](@ref).
"""
struct NUFFTType1{P}
    modes::Int
    tol::Float64
    w::Int
    β::Float64
    nf::Int
    half::Int
    deg::Int                  # Horner degree (w + 2)
    coef::Matrix{Float32}     # (deg + 1) × w monomial coefficients in u
    inv_psi::Vector{Float32}  # 1 / Ψ̂(d - half), d = 0:M-1
    fft::P                    # out-of-place bfft plan of length nf
end

"Kernel width `w` used for tolerance `tol` (upsampling factor 2)."
nufft_width(tol::Real) = clamp(ceil(Int, -log10(tol)) + 1, 2, NUFFT_MAX_WIDTH)

"Fine grid length used for `modes` output modes at tolerance `tol`."
nufft_fine_grid(modes::Integer, tol::Real) = next_fft_size(max(2modes, 2nufft_width(tol)))

function NUFFTType1(modes::Integer, tol::Real = 1.0e-6)
    modes ≥ 1 || throw(ArgumentError("NUFFT: modes must be ≥ 1"))
    (isfinite(tol) && NUFFT_TOL_RANGE[1] ≤ tol ≤ NUFFT_TOL_RANGE[2]) ||
        throw(ArgumentError("NUFFT: tolerance $tol outside [1e-7, 1e-2]"))
    w = nufft_width(tol)
    β = 2.3 * w
    nf = nufft_fine_grid(modes, tol)
    half = modes ÷ 2
    hw = 0.5 * w
    ψ(z) = abs(z) ≥ 1 ? 0.0 : exp(β * (sqrt(1 - z * z) - 1))

    # Ψ̂(m) = ∫ ψ(t / hw) cos(2π m t / nf) dt over t ∈ [-hw, hw].
    gx, gw = gauss_legendre(2w + 40)
    inv_psi = Vector{Float32}(undef, modes)
    for d in 0:(modes - 1)
        m = d - half
        acc = 0.0
        for q in eachindex(gx)
            acc += gw[q] * hw * ψ(gx[q]) * cos(2π * m * hw * gx[q] / nf)
        end
        inv_psi[d + 1] = Float32(1 / acc)
    end

    # Kernel on the w cells a point touches, as polynomials in its offset
    # u ∈ [-1, 1]: cell k (0-based) holds ψ((s - hw + k) / hw), where
    # s = (u + 1)/2. Chebyshev interpolation in Float64, then monomials.
    deg = w + 2
    np = deg + 1
    coef = zeros(Float32, np, w)
    for k in 0:(w - 1)
        nodes = [cos(π * (j + 0.5) / np) for j in 0:(np - 1)]
        vals = [ψ((0.5 * (u + 1) - hw + k) / hw) for u in nodes]
        cheb = [
            (n == 0 ? 1.0 : 2.0) / np *
                sum(vals[j + 1] * cos(π * n * (j + 0.5) / np) for j in 0:(np - 1)) for
                n in 0:(np - 1)
        ]
        # Accumulate Σₙ cheb[n] Tₙ(u) in monomials, with the Chebyshev
        # recurrence Tₙ = 2u Tₙ₋₁ - Tₙ₋₂ on coefficient vectors.
        mono = zeros(Float64, np)
        tm2 = zeros(Float64, np)
        tm2[1] = 1.0              # T₀
        tm1 = zeros(Float64, np)
        np > 1 && (tm1[2] = 1.0)  # T₁
        tn = zeros(Float64, np)
        for n in 0:(np - 1)
            if n == 0
                tn .= tm2
            elseif n == 1
                tn .= tm1
            else
                for q in 1:np
                    tn[q] = 2 * (q > 1 ? tm1[q - 1] : 0.0) - tm2[q]
                end
                tm2 .= tm1
                tm1 .= tn
            end
            mono .+= cheb[n + 1] .* tn
        end
        coef[:, k + 1] .= Float32.(mono)
    end

    fft = _bfft_plan(nf)
    return NUFFTType1(Int(modes), Float64(tol), w, β, nf, half, deg, coef, inv_psi, fft)
end

function _bfft_plan(n::Integer)
    return FFTW.plan_bfft(zeros(ComplexF32, n); flags = FFTW.ESTIMATE, num_threads = 1)
end

function Base.show(io::IO, p::NUFFTType1)
    return print(io, "NUFFTType1(modes=$(p.modes), tol=$(p.tol), w=$(p.w), nf=$(p.nf))")
end

"""
    NUFFTScratch(plan)

Per-task work buffers for [`nufft1!`](@ref). These are the padded spreading
grid and the FFT input and output.
"""
struct NUFFTScratch
    ext::Vector{ComplexF32}   # nf + 2 NUFFT_PAD cells
    grid::Vector{ComplexF32}  # nf
    spec::Vector{ComplexF32}  # nf
end
function NUFFTScratch(p::NUFFTType1)
    return NUFFTScratch(
        zeros(ComplexF32, p.nf + 2NUFFT_PAD),
        zeros(ComplexF32, p.nf),
        zeros(ComplexF32, p.nf),
    )
end

"""
    locate(x, nf, hw) -> (l0, u)

Position of point `x` (in turns) on a fine grid of `nf` cells. `l0 ∈ [-w/2, nf)`
is the first cell the kernel touches (0-based). `u ∈ [-1, 1]` is the kernel
offset that the Horner polynomials take.
"""
@inline function locate(x::Float64, nf::Float64, hw::Float64)
    g = (x - floor(x)) * nf
    lc = ceil(g - hw)
    return unsafe_trunc(Int32, lc), Float32(2 * (lc - g + hw) - 1)
end

"""
    nufft1!(f, plan, x, a, scratch = NUFFTScratch(plan); centred = false)

Type-1 NUFFT `f[d + 1] = Σ_j a[j] exp(+2πi d x[j])` for `d = 0:plan.modes-1`.
Pass `centred = true` when every `a[j]` has already been multiplied by
`exp(2πi plan.half x[j])`, which saves one sincos per point.
"""
function nufft1!(
        f::AbstractVector{ComplexF32},
        p::NUFFTType1,
        x::AbstractVector{<:Real},
        a::AbstractVector{<:Complex},
        s::NUFFTScratch = NUFFTScratch(p);
        centred::Bool = false,
    )
    length(x) == length(a) || throw(DimensionMismatch("x and a differ in length"))
    length(f) == p.modes || throw(DimensionMismatch("f must have $(p.modes) entries"))
    n = length(x)
    l0 = Vector{Int32}(undef, n)
    u = Vector{Float32}(undef, n)
    ar = Vector{Float32}(undef, n)
    ai = Vector{Float32}(undef, n)
    nf, hw = Float64(p.nf), 0.5 * p.w
    @inbounds for j in 1:n
        xj = Float64(x[j])
        l0[j], u[j] = locate(xj, nf, hw)
        aj = ComplexF32(a[j])
        if !centred
            sn, cs = sincospi(2 * wrap_turns(p.half * xj))
            aj *= ComplexF32(cs, sn)
        end
        ar[j], ai[j] = reim(aj)
    end
    return nufft1_points!(f, p, l0, u, ar, ai, s)
end

"""
    nufft1_points!(f, plan, l0, u, ar, ai, scratch)

The fast path of [`nufft1!`](@ref). It takes points already located (see
[`locate`](@ref)) whose strengths `ar + i ai` are already centred.
"""
function nufft1_points!(
        f::AbstractVector{ComplexF32},
        p::NUFFTType1,
        l0::AbstractVector{Int32},
        u::AbstractVector{Float32},
        ar::AbstractVector{Float32},
        ai::AbstractVector{Float32},
        s::NUFFTScratch,
    )
    fill!(s.ext, zero(ComplexF32))
    _spread_dispatch!(s.ext, p, l0, u, ar, ai)
    _finish!(f, p, s)
    return f
end

function _spread_dispatch!(ext, p::NUFFTType1, l0, u, ar, ai)
    w = p.w
    # Constant loop bounds let the compiler unroll the Horner and the spread.
    return if w == 2
        _spread!(ext, p.coef, l0, u, ar, ai, Val(2), Val(5))
    elseif w == 3
        _spread!(ext, p.coef, l0, u, ar, ai, Val(3), Val(6))
    elseif w == 4
        _spread!(ext, p.coef, l0, u, ar, ai, Val(4), Val(7))
    elseif w == 5
        _spread!(ext, p.coef, l0, u, ar, ai, Val(5), Val(8))
    elseif w == 6
        _spread!(ext, p.coef, l0, u, ar, ai, Val(6), Val(9))
    elseif w == 7
        _spread!(ext, p.coef, l0, u, ar, ai, Val(7), Val(10))
    else
        _spread!(ext, p.coef, l0, u, ar, ai, Val(8), Val(11))
    end
end

function _spread!(
        ext::Vector{ComplexF32}, coef::Matrix{Float32}, l0, u, ar, ai, ::Val{W}, ::Val{NP}
    ) where {W, NP}
    c = ntuple(k -> ntuple(q -> coef[q, k], Val(NP)), Val(W))
    @inbounds for j in eachindex(l0)
        uj = u[j]
        a = ComplexF32(ar[j], ai[j])
        base = NUFFT_PAD + Int(l0[j])  # ext index of cell l0 is base + 1
        Base.Cartesian.@nexprs 8 k -> begin
            if k ≤ W
                ck = c[k]
                v = ck[NP]
                Base.Cartesian.@nexprs 10 q -> begin
                    if q < NP
                        v = muladd(v, uj, ck[NP - q])
                    end
                end
                ext[base + k] += v * a
            end
        end
    end
    return ext
end

# Fold the pads onto the periodic grid, FFT, and deconvolve the wanted modes.
function _finish!(f, p::NUFFTType1, s::NUFFTScratch)
    nf, ext, grid = p.nf, s.ext, s.grid
    @inbounds for l in 1:nf
        grid[l] = ext[NUFFT_PAD + l]
    end
    @inbounds for l in 1:NUFFT_PAD
        # Left pad cell l sits at grid position (l - 1 - PAD) mod nf. The
        # right pad cell at grid position nf + l - 1 wraps to (l - 1) mod nf.
        grid[mod(l - 1 - NUFFT_PAD, nf) + 1] += ext[l]
        grid[mod(l - 1, nf) + 1] += ext[NUFFT_PAD + nf + l]
    end
    mul!(s.spec, p.fft, grid)
    spec, half = s.spec, p.half
    @inbounds for d in 0:(p.modes - 1)
        m = d - half
        f[d + 1] = spec[(m < 0 ? nf + m : m) + 1] * p.inv_psi[d + 1]
    end
    return f
end
