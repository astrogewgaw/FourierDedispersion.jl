<div align="center">
<h1><code>FourierDedispersion.jl</code></h1>
<h4><i>Fourier-domain dedispersion, in Julia.</i></h4>
<br/>

![License][license]
![GitHub Stars][stars]
[![Gitmoji Badge][gitmoji_badge]][gitmoji]
[![CI][ci_badge]][ci]
[![Coverage][coverage_badge]][coverage]
[![Code Style: Blue][blue_badge]][blue]
[![Code Style: Runic][runic_badge]][runic]

<br/>
</div>

<div align="justify">

This package implements **Fourier-domain dedispersion (FDD)** in pure Julia, following [**Bassa et al. (2022)**][bassa]. Direct dedispersion shifts each frequency channel by its dispersion delay and sums the channels, so every delay has to be rounded to a whole number of samples. FDD applies the delays in the Fourier domain instead. A shift in time is a phase ramp in frequency, so the delays stay exact, fractional numbers of samples:

$$\boxed{\tilde{D}_{d}(k) = \sum_{\nu}^{N_{\nu}} \tilde{A}_{\nu}(k)\, \exp\left(\frac{2\pi i\, k\, \Delta t(d, \nu)}{N}\right)}$$

Here $\tilde{A}_\nu(k)$ is the Fourier transform of channel $\nu$, of length $N$, at frequency bin $k$. $\Delta t(d, \nu)$ is the delay of channel $\nu$ at trial DM $d$, in samples. $\tilde{D}_d(k)$ is transformed back to give the dedispersed time series at DM $d$. Rounding the delays smears a narrow pulse by up to half a sample per channel; FDD removes that smearing.

The sum over channels costs $N_\nu N_{\mathrm{DM}}$ operations per frequency bin. When the trial DMs are uniformly spaced, $\mathrm{DM}_d = \mathrm{DM}_0 + d\,\delta\mathrm{DM}$, the phase is linear in $d$. The sum is then a **type-1 non-uniform FFT** over the DM axis, which costs about $N_\nu w + N_{\mathrm{DM}} \log N_{\mathrm{DM}}$ per bin instead, for a kernel width $w$ of a few cells. The NUFFT uses the "exponential of semicircle" kernel of [**Barnett, Magland & af Klinteberg (2019)**][barnett], implemented here in Julia. The design follows the `DDMTFFT` engine in [**`dmt`**][dmt].

Install it by typing and running:

```bash
] add FourierDedispersion
```

in the Julia REPL.

## Usage

```julia
using FourierDedispersion

# I: an nf × nt dynamic spectrum, with the highest frequency channel first.
# fₕ: centre of the highest channel (MHz), Δf: total bandwidth (MHz),
# δt: sampling time (s).

DMT = fftdd(I, fₕ, Δf, δt, dms)                  # one column per DM

plan = DDMTFFTPlan(fₕ, Δf, nf, δt, dmₗ, dmₕ, ndms) # ndms DMs, evenly spaced
DMT = fftdd(I, plan)                             # nsamples(plan, nt) × ndms(plan)
fftdd!(DMT, I, plan)                             # in place
```

A plan holds the delays, the FFT plans and the buffers, so build it once to dedisperse data repeatedly with the same parameters. An explicit list of trial DMs also works, `DDMTFFTPlan(fₕ, Δf, nf, δt, dms)`, and evenly spaced DMs in any form (e.g. `0:0.25:100`) are summed by the NUFFT. These conventions are shared with [**`DirectDedispersion.jl`**][directdedispersion] and its sibling packages.

Channel $c$ is centred at $f_h - (c - 1)\,\Delta f / n_f$, and the delays are measured from the reference frequency `f_ref`, which defaults to `fₕ`, so output sample $t$ is the arrival time at the top of the band. The dispersion constant is `KDM = 4.1488064239 × 10³` MHz² pc⁻¹ cm³ s, shared by every `*Dedispersion.jl` package (TEMPO2 and `dmt` use `1 / 2.41e-4`, about 4 × 10⁻⁶ larger). The output is an `nsamples(plan, nt) × ndms(plan)` matrix, so each DM's time series is a contiguous column; `dms(plan)` gives the DMs. It has `nt - max_delay(plan)` samples: the dispersion sweep, plus `guard` samples of look-ahead for the interpolation. The data is taken as zero before its first sample.

Each channel's samples are read as a contiguous series, so `I` is copied to a time-first layout first. If your data is already stored time-first, as an `nt × nf` matrix `It`, pass it as a lazy transpose and no copy is made:

```julia
DMT = fftdd(transpose(It), plan)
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

## The shared API

`FourierDedispersion` is built on [**`DedispersionBase.jl`**](https://github.com/astrogewgaw/DedispersionBase.jl), and has the same API as its sibling packages: only the names, `fftdd` and `DDMTFFTPlan`, and the keywords of the plan change. Every form takes either a plain `nf × nt` matrix `I`, with the centre of its highest channel `fₕ` and its total bandwidth `Δf` (both in MHz) and its sampling time `δt` (in seconds), or a TimeDomainRadioData `DynamicSpectrum` `spec`, which carries them, in either channel order. The latter returns `DMTransform`s, with their start time, sampling time and reference frequency set.

```julia
plan = DDMTFFTPlan(fₕ, Δf, nf, δt, dms; kw...)             # any vector of DMs (pc cm⁻³)
plan = DDMTFFTPlan(fₕ, Δf, nf, δt, dmₗ, dmₕ, ndms; kw...)  # ndms DMs evenly spaced from dmₗ to dmₕ
plan = DDMTFFTPlan(spec, dms; kw...)                       # the band and sampling of a DynamicSpectrum

out = fftdd(I, plan)                                       # I: nf × nt, highest frequency first
out = fftdd(I, fₕ, Δf, δt, dms; kw...)                     # building the plan on the way
out = fftdd(I, fₕ, Δf, δt, dmₗ, dmₕ, ndms; kw...)
dmt = fftdd(spec, plan)                                    # a DMTransform
dmt = fftdd(spec, dms; kw...)
dmt = fftdd(spec, dmₗ, dmₕ, ndms; kw...)
fftdd!(out, …)                                             # in place, for every form above

sd = Dedisperser(plan)                                     # a stream, block by block
out = process!(sd, block)                                  # every output sample now ready
reset!(sd)                                                 # start a new stream
```

`dedisperse` and `dedisperse!` do the same as `fftdd` and `fftdd!`, for the plan of any of these packages. Delays use the dispersion constant `KDM = 4.1488064239 × 10³` MHz² pc⁻¹ cm³ s. A stream gives the same output as a single call, to the accuracy of the overlap-save segmentation that long inputs go through anyway: every output depends a little, through the tails of the band-limited interpolation, on samples beyond the `guard` window.

## Example

Here is the time series of **FRB 010724**, the [**Lorimer burst**](https://doi.org/10.1126/science.1147532), at its DM of 375 pc cm$^{-3}$. It is one of 201 trial DMs, from 275 to 475 pc cm$^{-3}$, dedispersed together by `FourierDedispersion.jl`:

<br/>

![Plot: Dedispersed time series of FRB 010724 via FourierDedispersion.jl](./assets/frb010724_fftdd.png)

The data are 2 seconds around the burst from beam 7 of the Parkes multibeam receiver, which recorded 96 channels of 3 MHz, from 1230 to 1518 MHz, with 1-bit samples every millisecond. The burst saturated the digitisers in beam 6, the brightest, so beam 7 is used instead. The data come from the [**Parkes archival FRB data**](https://dmc.datacentral.org.au/dataset/parkes-frbs-archival-data) released by Evan Keane, and are included in this package, whose tests also run on them, as a SIGPROC filterbank file [**here**](./test/data/frb010724.fil):

```julia
using FourierDedispersion

# Skip the SIGPROC header: the data are 2000 samples of 96 8-bit channels.
data = read("test/data/frb010724.fil")
I = reshape(data[end-96*2000+1:end], 96, :)
plan = DDMTFFTPlan(1516.5, 288.0, 96, 1e-3, collect(275.0:1.0:475.0))
DMT = fftdd(I, plan)                               # one column per DM
ts = DMT[:, findfirst(==(375.0), dms(plan))]
```

The plot can be made again with [**this script**](./scripts/plot/plot_example.jl):

```bash
julia --project=scripts/plot -e 'using Pkg; Pkg.instantiate()'
julia --project=scripts/plot scripts/plot/plot_example.jl
```

</div>

[gitmoji]: https://gitmoji.dev
[dmt]: https://github.com/pravirkr/dmt
[directdedispersion]: https://github.com/astrogewgaw/DirectDedispersion.jl
[bassa]: https://doi.org/10.1051/0004-6361/202142099
[barnett]: https://doi.org/10.1137/18M120885X
[gitmoji_badge]: https://img.shields.io/badge/gitmoji-%20😜%20😍-FFDD67.svg?style=for-the-badge
[stars]: https://img.shields.io/github/stars/astrogewgaw/FourierDedispersion.jl?style=for-the-badge
[license]: https://img.shields.io/github/license/astrogewgaw/FourierDedispersion.jl?style=for-the-badge
[ci]: https://github.com/astrogewgaw/FourierDedispersion.jl/actions/workflows/CI.yml
[ci_badge]: https://img.shields.io/github/actions/workflow/status/astrogewgaw/FourierDedispersion.jl/CI.yml?branch=main&label=CI&style=for-the-badge
[coverage]: https://codecov.io/gh/astrogewgaw/FourierDedispersion.jl
[coverage_badge]: https://img.shields.io/codecov/c/github/astrogewgaw/FourierDedispersion.jl?style=for-the-badge
[blue]: https://github.com/JuliaDiff/BlueStyle
[blue_badge]: https://img.shields.io/badge/code%20style-blue-4495d1.svg?style=for-the-badge
[runic]: https://github.com/fredrikekre/Runic.jl
[runic_badge]: https://img.shields.io/badge/code_style-%E1%9A%B1%E1%9A%A2%E1%9A%BE%E1%9B%81%E1%9A%B2-black?style=for-the-badge
