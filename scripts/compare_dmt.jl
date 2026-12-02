# Cross-check against dmt's DDMTFFT (https://github.com/pravirkr/dmt).
#
# Needs PythonCall and a Python environment where `import dmtlib` works.
# Not part of the test suite. Run it from an environment that has both
# packages, for example:
#
#   julia --project=scripts -e 'using Pkg; Pkg.develop(path="."); Pkg.add("PythonCall")'
#   JULIA_PYTHONCALL_EXE=python3 julia --project=scripts scripts/compare_dmt.jl
#
# A cold dmt `execute()` on the same waterfall outputs the same samples as
# `dedisperse` (output length nsamps - max_delay, same time reference), so the
# two should agree to float rounding (NUFFT: to the tolerance).
using FourierDedispersion, PythonCall, Random

const dmtlib = pyimport("dmtlib")
const np = pyimport("numpy")

# dmt stores band, tsamp and DM grid in Float32: use the same values.
f32(v) = Float64(Float32(v))
F_MIN, F_MAX, NCHANS, TSAMP = f32(1200.0), f32(1600.0), 64, f32(1e-3)
DM_MIN, DM_MAX, DM_STEP, GUARD = 0.0, 40.0, 0.5, 16

x = randn(Xoshiro(1), Float32, 3000, NCHANS)
# x is nsamps × nchans in column-major order, which is the same memory as
# dmt's C-order (nchans, nsamps).
wf = np.ascontiguousarray(np.asarray(x).T)
dms = Float64.(Float32.(FourierDedispersion.linear_dm_grid(DM_MIN, DM_MAX, DM_STEP)))

for method in ("brute", "nufft")
    eng = dmtlib.DDMTFFT(F_MIN, F_MAX, NCHANS, TSAMP, DM_MAX, DM_STEP;
                         dm_min = DM_MIN, guard = GUARD, method, nthreads = 1)
    ref = permutedims(pyconvert(Matrix{Float32}, eng.execute(wf)))  # nout × ndm
    p = DDMTFFTPlan(F_MIN, F_MAX, NCHANS, TSAMP, dms; guard = GUARD, method = Symbol(method))
    y = dedisperse(p, x)
    @assert size(y) == size(ref) "shape $(size(y)) vs dmt $(size(ref))"
    err = maximum(abs.(y .- ref)) / maximum(abs, ref)
    println(rpad(method, 6), " max |Δ| / max |dmt| = ", err)
end
