# Brute force vs NUFFT as the number of DM trials grows.
#
#   julia --project -t auto bench/bench.jl [log2 nsamps ...]
#
# Prints the best of 3 runs (after one warm-up run) per configuration.
using FourierDedispersion, Printf, Random

const F_MIN, F_MAX, NCHANS, TSAMP = 1200.0, 1600.0, 1024, 64e-6
const DM_STEP = 0.25

function best_time(p, x; n = 3)
    dedisperse(p, x)  # warm-up: plans, buffers, compilation
    return minimum(@elapsed(dedisperse(p, x)) for _ in 1:n)
end

function main(log2s)
    @printf("threads=%d  nchans=%d  tsamp=%.0e  band=%g–%g MHz  dm_step=%g\n",
            Threads.nthreads(), NCHANS, TSAMP, F_MIN, F_MAX, DM_STEP)
    @printf("%8s %6s %8s %10s %10s %8s %12s\n", "nsamps", "ndm", "maxdelay", "brute[s]", "nufft[s]", "speedup", "Msamp·DM/s")
    for l in log2s
        nsamps = 1 << l
        x = randn(Xoshiro(0), Float32, nsamps, NCHANS)
        for ndm in (64, 256, 1024)
            dm_max = (ndm - 1) * DM_STEP
            pn = DDMTFFTPlan(F_MIN, F_MAX, NCHANS, TSAMP, 0.0, dm_max, DM_STEP; method = :nufft)
            output_nsamps(pn, nsamps) > 0 || continue
            tn = best_time(pn, x)
            # Brute force grows as ndm; skip the slowest cases.
            tb = ndm ≤ 256 ? best_time(DDMTFFTPlan(F_MIN, F_MAX, NCHANS, TSAMP, 0.0, dm_max, DM_STEP;
                                                   method = :brute), x) : NaN
            rate = output_nsamps(pn, nsamps) * ndm / tn / 1e6
            @printf("%8d %6d %8d %10.3f %10.3f %8.1f %12.1f\n", nsamps, ndm, max_delay(pn), tb, tn, tb / tn, rate)
        end
    end
end

main(isempty(ARGS) ? [16, 18] : parse.(Int, ARGS))
