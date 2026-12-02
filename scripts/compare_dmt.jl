# Cross-check against dmt's DDMTFFT (https://github.com/pravirkr/dmt).
#
# Not part of the test suite. scripts/CondaPkg.toml has CondaPkg.jl build
# dmtlib from source; the first run takes a few minutes.
#
#   julia --project=scripts -e 'using Pkg; Pkg.instantiate()'
#   julia --project=scripts scripts/compare_dmt.jl
#
# A cold dmt `execute()` on a waterfall outputs the same samples as `fftdd`
# (output length nsamps - max_delay, same time reference), so the two should
# agree to float rounding (NUFFT: to its tolerance). dmt takes the band as its
# edges with the lowest channel first, and delays relative to `f_min` by
# default; the Julia side is given the same band as `fₕ`, `Δf`, the channels
# highest first, and `f_ref = f_min`. The script exits with status 1 if any
# case disagrees.
using FourierDedispersion: DDMTFFTPlan, fftdd, linear_dm_grid, method_used
using PythonCall: pyconvert, pyimport
using Random: Xoshiro

# dmt stores band, tsamp and DM grid in Float32: use the same values.
f32(v) = Float64(Float32(v))

const F_MIN, F_MAX, TSAMP = f32(1200.0), f32(1600.0), f32(1e-3)

# Relative tolerances (max |Δ| / max |dmt|) per method that actually ran.
const TOL = Dict("brute" => 1e-5, "nufft" => 2e-5, "piecewise_nufft" => 2e-5)

# Each case: name, nchans, nsamps, DM grid, and keywords shared by both sides.
function cases()
    lin = linear_dm_grid(0.0, 40.0, 0.5)
    mixed = [0.5 .* (0:39); 20.3; 21.7; 23.0; 24.0 .+ 0.75 .* (0:63)]
    mask = trues(64); mask[[3, 17, 40, 64]] .= false
    return [
        ("linear, brute", 64, 3000, lin, (method = "brute", guard = 16)),
        ("linear, nufft", 64, 3000, lin, (method = "nufft", guard = 16)),
        ("linear, auto, guard 64", 64, 3000, lin, (method = "auto", guard = 64)),
        ("piecewise grid, auto", 64, 3000, mixed, (method = "auto", guard = 16)),
        ("piecewise grid, brute", 64, 3000, mixed, (method = "brute", guard = 16)),
        ("f_ref = f_max, auto", 64, 3000, lin, (method = "auto", guard = 16, f_ref = F_MAX)),
        ("kill mask, auto", 64, 3000, lin, (method = "auto", guard = 16, kill_mask = mask)),
        ("1024 chans, long grid", 1024, 8192, linear_dm_grid(0.0, 100.0, 0.25),
         (method = "auto", guard = 64)),
    ]
end

function main()
    dmtlib = pyimport("dmtlib")
    np = pyimport("numpy")
    failed = 0
    for (name, nchans, nsamps, dms, kw) in cases()
        dms = f32.(dms)
        x = randn(Xoshiro(nchans + nsamps), Float32, nsamps, nchans)
        # x is nsamps × nchans in column-major order, the same memory as dmt's
        # C-order (nchans, nsamps).
        wf = np.ascontiguousarray(np.asarray(x).T)

        pykw = Dict{Symbol,Any}(:method => kw.method, :guard => kw.guard, :nthreads => 4)
        jlkw = Dict{Symbol,Any}(:method => Symbol(kw.method), :guard => kw.guard, :f_ref => F_MIN)
        if haskey(kw, :f_ref)
            pykw[:f_ref] = kw.f_ref
            jlkw[:f_ref] = kw.f_ref
        end
        if haskey(kw, :kill_mask)
            pykw[:kill_mask] = np.asarray(UInt8.(kw.kill_mask))
            jlkw[:kill_mask] = reverse(kw.kill_mask)
        end
        eng = dmtlib.DDMTFFT(F_MIN, F_MAX, nchans, TSAMP, np.asarray(Float32.(dms)); pykw...)
        ref = permutedims(pyconvert(Matrix{Float32}, eng.execute(wf)))  # nout × ndm
        # The same band and data, highest channel first, as an nf × nt view.
        Δf = F_MAX - F_MIN
        fₕ = F_MAX - Δf / 2nchans
        p = DDMTFFTPlan(fₕ, Δf, nchans, TSAMP, dms; jlkw...)
        y = fftdd(transpose(view(x, :, nchans:-1:1)), p)

        used = method_used(p)
        dmt_used = pyconvert(String, eng.method_used)
        ok = size(y) == size(ref) && used == dmt_used
        err = ok ? maximum(abs.(y .- ref)) / maximum(abs, ref) : NaN
        ok = ok && err ≤ TOL[used]
        failed += !ok
        println(rpad(name, 26), rpad(used, 17), "size=", rpad(string(size(y)), 14),
                "rel err = ", rpad(string(Float32(err)), 14), ok ? "ok" : "FAIL")
        size(y) == size(ref) || println("    shape $(size(y)) vs dmt $(size(ref))")
        used == dmt_used || println("    method $used vs dmt $dmt_used")
    end
    println(failed == 0 ? "All cases agree with dmt." : "$failed case(s) disagree with dmt.")
    return failed == 0
end

main() || exit(1)
