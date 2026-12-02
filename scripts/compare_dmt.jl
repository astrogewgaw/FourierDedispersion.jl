# Cross-check against dmt's DDMTFFT (https://github.com/pravirkr/dmt).
#
# Not part of the test suite. Needs `dmtlib` (and numpy) in the system
# `python3`; scripts/LocalPreferences.toml points PythonCall at it.
#
#   julia --project=scripts -e 'using Pkg; Pkg.instantiate()'
#   julia --project=scripts scripts/compare_dmt.jl
#
# A cold dmt `execute()` on the same waterfall outputs the same samples as
# `dedisperse` (output length nsamps - max_delay, same time reference), so the
# two should agree to float rounding (NUFFT: to the tolerance).
using FourierDedispersion: DDMTFFTPlan, dedisperse, linear_dm_grid
using PythonCall: pyconvert, pyimport
using Random: Xoshiro

# dmt stores band, tsamp and DM grid in Float32: use the same values.
f32(v) = Float64(Float32(v))

function main()
    dmtlib = pyimport("dmtlib")
    np = pyimport("numpy")
    f_min, f_max, nchans, tsamp = f32(1200.0), f32(1600.0), 64, f32(1e-3)
    dm_min, dm_max, dm_step, guard = 0.0, 40.0, 0.5, 16

    x = randn(Xoshiro(1), Float32, 3000, nchans)
    # x is nsamps × nchans in column-major order, which is the same memory as
    # dmt's C-order (nchans, nsamps).
    wf = np.ascontiguousarray(np.asarray(x).T)
    dms = f32.(linear_dm_grid(dm_min, dm_max, dm_step))

    for method in ("brute", "nufft")
        eng = dmtlib.DDMTFFT(f_min, f_max, nchans, tsamp, dm_max, dm_step;
                             dm_min, guard, method, nthreads = 1)
        ref = permutedims(pyconvert(Matrix{Float32}, eng.execute(wf)))  # nout × ndm
        p = DDMTFFTPlan(f_min, f_max, nchans, tsamp, dms; guard, method = Symbol(method))
        y = dedisperse(p, x)
        size(y) == size(ref) || error("shape $(size(y)) vs dmt $(size(ref))")
        err = maximum(abs.(y .- ref)) / maximum(abs, ref)
        println(rpad(method, 6), " max |Δ| / max |dmt| = ", err)
    end
end

main()
