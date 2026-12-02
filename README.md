# FourierDedispersion

[![Tests](https://github.com/astrogewgaw/FourierDedispersion.jl/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/astrogewgaw/FourierDedispersion.jl/actions/workflows/tests.yml)
[![Compare with dmt](https://github.com/astrogewgaw/FourierDedispersion.jl/actions/workflows/compare-dmt.yml/badge.svg?branch=main)](https://github.com/astrogewgaw/FourierDedispersion.jl/actions/workflows/compare-dmt.yml)

Fourier-domain direct dedispersion (**DDMT-FFT**), following Bassa et al. (2022), A&A 657, A46. Each channel is shifted by its exact fractional dispersion delay as a phase ramp in the Fourier domain, so delays are never rounded to whole samples. A uniformly spaced run of DM trials is summed per frequency bin with a type-1 non-uniform FFT. The NUFFT uses the "exponential of semicircle" kernel of Barnett, Magland & af Klinteberg (2019), SIAM J. Sci. Comput. 41, C479. The design follows the `DDMTFFT` engine of [dmt](https://github.com/pravirkr/dmt), and its conventions match dmt's so the outputs can be compared.

```julia
using FourierDedispersion

# Waterfall: nsamps × nchans (time fastest), band 1200–1600 MHz, 64 µs samples.
x = randn(Float32, 1 << 16, 1024)
plan = DDMTFFTPlan(1200.0, 1600.0, 1024, 64e-6, 0.0, 500.0, 0.25)   # dm_min, dm_max, dm_step
y = dedisperse(plan, x)          # output_nsamps(plan, nsamps) × ndm
method_used(plan)                # "nufft"
```

- **Methods.** `method = :auto` (the default) uses the NUFFT on every uniform run of at least 32 trials, accurate to `tolerance` (default `1e-6`), and brute force on the other trials. `:brute` is exact for any DM grid. `:nufft` requires a uniform run.
- **Time reference.** `y[t+1, d] = Σ_c x_c(t + offset + τ_dc)`, where `τ_dc = DM_d · KDM (f_c⁻² − f_ref⁻²) / tsamp`. The default `f_ref` is `f_min`. The input is taken as zero before its first sample, and the last `max_delay(plan)` samples supply the look-ahead.
- **Other keywords.** `kill_mask`, `guard` (sinc-interpolation context, default 64), `ntasks` (threads), and `max_spectra_bytes` / `max_segment` (long inputs run as overlap-save segments).

Run with threads (`julia -t auto`). Benchmarks: `julia --project -t auto bench/bench.jl`.

## Cross-check against dmt

`scripts/compare_dmt.jl` runs dmt's `DDMTFFT` and this package on the same data and fails if they disagree. The cases cover linear and piecewise grids, both methods, `f_ref = f_max` and a kill mask. CI runs it on every push and pull request (`.github/workflows/compare-dmt.yml`). CondaPkg.jl builds `dmtlib` from source at a pinned commit (see `scripts/CondaPkg.toml`), so the first local run takes a few minutes:

```sh
julia --project=scripts -e 'using Pkg; Pkg.instantiate()'
julia --project=scripts scripts/compare_dmt.jl
```
