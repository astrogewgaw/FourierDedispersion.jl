<div align="center">
<h1><code>FourierDedispersion.jl</code></h1>
<h4><i>Fourier-domain dedispersion, in Julia.</i></h4>
<br/>

![License][license]
![GitHub Stars][stars]
[![Gitmoji Badge][gitmoji_badge]][gitmoji]
[![Tests][tests_badge]][tests]
[![Compare with dmt][dmt_badge]][dmt_ci]

<br/>
</div>

<div align="justify">

This package implements **Fourier-domain dedispersion (FDD)** in pure Julia, following [**Bassa et al. (2022)**][bassa]. Direct dedispersion shifts each frequency channel by its dispersion delay and sums the channels, so every delay has to be rounded to a whole number of samples. FDD applies the delays in the Fourier domain instead. A shift in time is a phase ramp in frequency, so the delays stay exact, fractional numbers of samples:

$$\boxed{\tilde{D}_{d}(k) = \sum_{\nu}^{N_{\nu}} \tilde{A}_{\nu}(k)\, \exp\left(\frac{2\pi i\, k\, \Delta t(d, \nu)}{N}\right)}$$

Here $\tilde{A}_\nu(k)$ is the Fourier transform of channel $\nu$, of length $N$, at frequency bin $k$. $\Delta t(d, \nu)$ is the delay of channel $\nu$ at trial DM $d$, in samples. $\tilde{D}_d(k)$ is transformed back to give the dedispersed time series at DM $d$. Rounding the delays smears a narrow pulse by up to half a sample per channel; FDD removes that smearing.

The sum over channels costs $N_\nu N_{\mathrm{DM}}$ operations per frequency bin. When the trial DMs are uniformly spaced, $\mathrm{DM}_d = \mathrm{DM}_0 + d\,\delta\mathrm{DM}$, the phase is linear in $d$. The sum is then a **type-1 non-uniform FFT** over the DM axis, which costs about $N_\nu w + N_{\mathrm{DM}} \log N_{\mathrm{DM}}$ per bin instead, for a kernel width $w$ of a few cells. The NUFFT uses the "exponential of semicircle" kernel of [**Barnett, Magland & af Klinteberg (2019)**][barnett], implemented here in Julia. The design follows the `DDMTFFT` engine in [**`dmt`**][dmt].

Install it by typing and running:

```bash
] add https://github.com/astrogewgaw/FourierDedispersion.jl
```

in the Julia REPL.

## Usage

```julia
using FourierDedispersion

# x: an nt × nf waterfall (time first), with the lowest frequency channel first.
# f_min, f_max: edges of the band (MHz), tsamp: sampling time (s).

plan = DDMTFFTPlan(f_min, f_max, nf, tsamp, dmₗ, dmₕ, δdm)  # linear DM grid
DMT = dedisperse(plan, x)                                   # one column per DM
dedisperse!(DMT, plan, x)                                   # in place
```

A plan holds the delays, the FFT plans and the buffers, so build it once to dedisperse data repeatedly with the same parameters. An explicit list of trial DMs also works, `DDMTFFTPlan(f_min, f_max, nf, tsamp, dms)`, and so does a one-off call, `dedisperse(x, f_min, f_max, tsamp, dms)`.

Channel $c$ is centred at $f_{\min} + (c - \frac{1}{2})\,\delta f$, and the delays are measured from the reference frequency `f_ref`, which defaults to `f_min`. The dispersion constant is `1 / 2.41e-4` MHz² pc⁻¹ cm³ s, as in TEMPO2 and `dmt`. The output is an `output_nsamps(plan, nt) × ndms` matrix, so each DM's time series is a contiguous column. It has `nt - max_delay(plan)` samples: the dispersion sweep, plus `guard` samples of look-ahead for the interpolation. The data is taken as zero before its first sample.

The waterfall is stored time-first so that each channel's samples are contiguous. If your data is an `nf × nt` matrix with the highest channel first, as in [**`DirectDedispersion.jl`**][directdedispersion], pass it as a lazy view and no copy is made:

```julia
DMT = dedisperse(plan, view(transpose(I), :, nf:-1:1))
```

The `method` keyword chooses how the channels are summed in each frequency bin:

- `:auto` (the default) runs the NUFFT on every uniformly spaced run of at least 32 trial DMs, and brute force on any other trials. A linear grid is a single run; a piecewise-uniform grid, as made by `DDplan.py` in PRESTO, gives a few.
- `:brute` rotates every channel for every trial DM. It is exact for any DM grid.
- `:nufft` uses the NUFFT, and throws if the grid has no uniformly spaced run.

The NUFFT is accurate to `tolerance`, which defaults to `1e-6`. `method_used(plan)` reports what was chosen: `"nufft"`, `"piecewise_nufft"` or `"brute"`. Other keywords:

- `kill_mask` leaves out flagged channels.
- `guard` sets the samples of context the fractional shifts need, 64 by default.
- `ntasks` sets the number of parallel tasks.
- `max_spectra_bytes` and `max_segment` bound the memory use. Long inputs are then processed in overlapping segments.

The forward transforms, the channel sums and the inverse transforms are all SIMD-vectorised and multithreaded. Start Julia with `-t auto` to use every core. To compare brute force and the NUFFT on your machine, run:

```bash
julia --project -t auto bench/bench.jl
```

## Comparison with `dmt`

Every change is checked against the `DDMTFFT` engine in [**`dmt`**][dmt]. Both run on the same data, and their outputs agree to within $3 \times 10^{-6}$ of the peak. The cases cover linear and piecewise-uniform DM grids, brute force and the NUFFT, both reference frequencies and a kill mask. The check runs on CI. To run it locally, use the script in `scripts/`. There, [**`CondaPkg.jl`**][condapkg] builds `dmt` from source at a pinned commit, so the first run takes a few minutes:

```bash
julia --project=scripts -e 'using Pkg; Pkg.instantiate()'
julia --project=scripts scripts/compare_dmt.jl
```

</div>

[gitmoji]: https://gitmoji.dev
[dmt]: https://github.com/pravirkr/dmt
[condapkg]: https://github.com/JuliaPy/CondaPkg.jl
[directdedispersion]: https://github.com/astrogewgaw/DirectDedispersion.jl
[bassa]: https://doi.org/10.1051/0004-6361/202142099
[barnett]: https://doi.org/10.1137/18M120885X
[tests]: https://github.com/astrogewgaw/FourierDedispersion.jl/actions/workflows/tests.yml
[dmt_ci]: https://github.com/astrogewgaw/FourierDedispersion.jl/actions/workflows/compare-dmt.yml
[gitmoji_badge]: https://img.shields.io/badge/gitmoji-%20😜%20😍-FFDD67.svg?style=for-the-badge
[stars]: https://img.shields.io/github/stars/astrogewgaw/FourierDedispersion.jl?style=for-the-badge
[license]: https://img.shields.io/github/license/astrogewgaw/FourierDedispersion.jl?style=for-the-badge
[tests_badge]: https://img.shields.io/github/actions/workflow/status/astrogewgaw/FourierDedispersion.jl/tests.yml?branch=main&label=tests&style=for-the-badge
[dmt_badge]: https://img.shields.io/github/actions/workflow/status/astrogewgaw/FourierDedispersion.jl/compare-dmt.yml?branch=main&label=dmt%20check&style=for-the-badge
