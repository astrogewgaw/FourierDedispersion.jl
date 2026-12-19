# Brute force vs NUFFT as the number of DM trials grows.
#
#   julia --project -t auto bench/bench.jl [log2 nsamps ...]
#
# Prints the best of 3 runs (after one warm-up run) per configuration.
using FourierDedispersion, Printf, Random

const FH, BW, NCHANS, TSAMP = 1600.0, 400.0, 1024, 64.0e-6
const DM_STEP = 0.25

function best_time(p, x; n = 3)
    fftdd(x, p)  # warm-up: plans, buffers, compilation
    return minimum(@elapsed(fftdd(x, p)) for _ in 1:n)
end

function main(log2s)
    @printf(
        "threads=%d  nchans=%d  tsamp=%.0e  fₕ=%g MHz  Δf=%g MHz  dm_step=%g\n",
        Threads.nthreads(),
        NCHANS,
        TSAMP,
        FH,
        BW,
        DM_STEP
    )
    @printf(
        "%8s %6s %8s %10s %10s %8s %12s\n",
        "nsamps",
        "ndm",
        "maxdelay",
        "brute[s]",
        "nufft[s]",
        "speedup",
        "Msamp·DM/s"
    )
    for l in log2s
        nsamps = 1 << l
        x = transpose(randn(Xoshiro(0), Float32, nsamps, NCHANS))  # nf × nt, no copy
        for ndm in (64, 256, 1024)
            dm_max = (ndm - 1) * DM_STEP
            pn = DDMTFFTPlan(
                FH, BW, NCHANS, TSAMP, 0.0:DM_STEP:dm_max; method = :nufft
            )
            nsamples(pn, nsamps) > 0 || continue
            tn = best_time(pn, x)
            # Brute force grows as ndm; skip the slowest cases.
            tb = if ndm ≤ 256
                best_time(
                    DDMTFFTPlan(
                        FH, BW, NCHANS, TSAMP, 0.0:DM_STEP:dm_max; method = :brute
                    ),
                    x,
                )
            else
                NaN
            end
            rate = nsamples(pn, nsamps) * ndm / tn / 1.0e6
            @printf(
                "%8d %6d %8d %10.3f %10.3f %8.1f %12.1f\n",
                nsamps,
                ndm,
                max_delay(pn),
                tb,
                tn,
                tb / tn,
                rate
            )
        end
    end
    return nothing
end

main(isempty(ARGS) ? [16, 18] : parse.(Int, ARGS))
