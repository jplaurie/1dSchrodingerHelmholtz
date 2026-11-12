# 1D Schrödinger–Helmholtz pseudo-spectral solver

A C++20 solver for three related one-dimensional wave equations on a periodic
domain: the nonlocal Schrödinger–Helmholtz equation, its long-wave limit, and
the local cubic nonlinear Schrödinger equation. One `model` flag selects the
equation while the numerical method and output format remain the same.

Current release: `v0.3.0` (2026-10-08).

The solver provides a fully dealiased pseudo-spectral nonlinear evaluation,
ETDRK2, ETDRK4-B, and integrating-factor RK2 time stepping, reproducible
stochastic forcing, atomic checkpoints, automatic restart, CSV diagnostics,
and plotting/movie tools.

## Equations

Let $\rho=|\psi|^2$ on the periodic interval $0\leq x<L$, and let
$k_m=2\pi m/L$. Each model includes the configured forcing and both
dissipation operators. The `model` flag changes only the nonlinear density
response.

### (i) Schrödinger–Helmholtz

Select `model schrodingerHelmholtz`. The full nonlocal response is

```math
i\,\partial_t\psi
=c\,\partial_{xx}\psi
+g\,\psi(1-\beta\partial_{xx})^{-1}|\psi|^2
+\mu\psi
-i\left[\alpha(-\partial_{xx})^q+\nu(-\partial_{xx})^p\right]\psi
+iF(x,t),
```

with

```math
\widehat{(1-\beta\partial_{xx})^{-1}\rho}_k
=\frac{\widehat{\rho}_k}{1+\beta k^2}.
```

The Helmholtz inverse suppresses short-scale density variations. Setting
`helmholtzParameter 0` (that is, $\beta=0$) reduces this response to the local
cubic one.

### (ii) Long-wave limit

Select `model longWave`. Expanding the Helmholtz inverse to first order gives

```math
i\,\partial_t\psi
=c\,\partial_{xx}\psi
+g\,\psi(1+\beta\partial_{xx})|\psi|^2
+\mu\psi
-i\left[\alpha(-\partial_{xx})^q+\nu(-\partial_{xx})^p\right]\psi
+iF(x,t),
```

where

```math
\widehat{(1+\beta\partial_{xx})\rho}_k
=(1-\beta k^2)\widehat{\rho}_k.
```

This approximation is appropriate when $\beta k^2\ll 1$ for the modes that
carry appreciable density. It is the first-order expansion of
$1/(1+\beta k^2)$; it should not be interpreted as an accurate replacement
for the full model at arbitrarily large wavenumber.

### (iii) One-dimensional nonlinear Schrödinger equation

Select `model nonlinearSchrodinger`. The density response is purely local:

```math
i\,\partial_t\psi
=c\,\partial_{xx}\psi
+g|\psi|^2\psi
+\mu\psi
-i\left[\alpha(-\partial_{xx})^q+\nu(-\partial_{xx})^p\right]\psi
+iF(x,t).
```

`helmholtzParameter` is ignored for this model.

### Dissipation and parameter symbols

In Fourier space the damping rate applied to mode $k$ is

```math
D_k=\alpha(k^2)^q+\nu(k^2)^p,
\qquad
\partial_t\widehat\psi_k\big|_{\mathrm{diss}}=-D_k\widehat\psi_k.
```

The symbols in the equations map directly to `params.txt`:

| Symbol | Parameter key | Meaning |
| --- | --- | --- |
| $L$, $N$, $\Delta t$ | `domainLength`, `gridPoints`, `timeStep` | Domain length, grid size, and fixed step |
| $c$ | `dispersionCoefficient` | Linear dispersion coefficient |
| $g$ | `nonlinearityCoefficient` | Nonlinear coupling |
| $\mu$ | `chemicalPotential` | Chemical-potential coefficient |
| $\beta$ | `helmholtzParameter` | Nonlocal length scale squared |
| $\nu,p$ | `hyperviscosity`, `hyperviscosityOrder` | Small-scale damping coefficient and power |
| $\alpha,q$ | `hypoviscosity`, `hypoviscosityOrder` | Large-scale damping coefficient and power |

When $\alpha>0$ and $q<0$, the wavefunction mean is constrained to zero,
including during intermediate integration stages. The singular hypoviscous
multiplier at zero is not evaluated.
Set both damping coefficients to zero for conservative dynamics.

### Forcing

For the four stochastic profiles, each retained nonzero Fourier mode obeys

```math
d\widehat\psi_k\big|_{\mathrm{force}}=f(k)\,dW_k,
\qquad
\mathbb{E}[dW_k]=0,
\qquad
\mathbb{E}[dW_k\,dW_{k'}^*]=\delta_{kk'}\,dt,
```

where the $W_k$ are independent circular complex Wiener processes. In the
formal physical-space equations above this is denoted by $F(x,t)$. The
available spectral envelopes are

```math
\begin{aligned}
f_{\mathrm{annulus}}(k)
  &=A\,\mathbf{1}_{\{\left|\lvert k\rvert-k_f\right|<\Delta k\}},\\
f_{\mathrm{gaussian}}(k)
  &=A\exp\!\left[-\frac12\left(\frac{|k|-k_f}{\sigma_f}\right)^2\right],\\
f_{\mathrm{exponential}}(k)
  &=A\left(\frac{|k|}{k_f}\right)^s
    \exp\!\left[-\left(\frac{|k|}{k_f}\right)^s\right],\\
f_{\mathrm{logNormal}}(k)
  &=A\exp\!\left[-\frac12
    \left(\frac{\log(|k|/k_f)}{\sigma_{\log}}\right)^2\right].
\end{aligned}
```

Here $A$, $k_f$, $\Delta k=\sigma_f$, $s$, and
$\sigma_{\log}$ are `forcingAmplitude`, `forcingWavenumber`,
`forcingWidth`, `forcingShapeOrder`, and `forcingLogWidth`. The new
`logNormal` option is the same log-space Gaussian envelope used by the 2D
Gross–Pitaevskii solver. A positive `targetWaveActionInjectionRate` rescales
the stochastic envelope so that $\sum_k|f(k)|^2$ equals the requested
spectral injection coefficient.

`singleMode` is deterministic rather than white noise. It sets
$\widehat{F}_k=A$ at both modes satisfying $|k|=k_f$ and zero elsewhere.
`randomSeed` controls stochastic reproducibility; the complete generator state
is included in checkpoints.

## Conservation laws and energy diagnostics

When forcing and dissipation are disabled (`forcingEnabled false`,
`hyperviscosity 0`, and `hypoviscosity 0`), all three equations conserve wave
action

```math
\mathcal{N} = \int |\psi|^2\,dx
```

and the model-specific Hamiltonian

```math
H = -c\int |\partial_x\psi|^2\,dx + \mu\mathcal{N} + H_{\mathrm{nl}}.
```

The nonlinear energy used by `diagnostics.csv` is, respectively,

```math
H_{\mathrm{nl}}^{\mathrm{SH}}
=\frac{g}{2}\int\rho(1-\beta\partial_{xx})^{-1}\rho\,dx,
```

```math
H_{\mathrm{nl}}^{\mathrm{LW}}
=\frac{g}{2}\int\left[\rho^2-\beta(\partial_x\rho)^2\right]dx,
```

and

```math
H_{\mathrm{nl}}^{\mathrm{NLS}}=\frac{g}{2}\int\rho^2\,dx.
```

The reported `total_energy` is the sum of `linear_energy`, `chemical_energy`,
and this model-specific `nonlinear_energy`. The energy-flux calculation uses
the same response multiplier, so switching `model` changes the evolution,
Hamiltonian, and flux diagnostic together. Automated conservative-run tests
check wave-action and energy drift independently for all three models.

## Spatial and temporal discretization

The spatial discretization uses complex FFTW transforms and a two-pass
3/2-rule evaluation: the wavefunction is embedded on the padded grid,
$|\psi|^2$ is transformed and truncated to the retained band, the Helmholtz
multiplier is applied, and the result is multiplied by $\psi$ before the final
transform. Fourier coefficients use the normalization

```math
\widehat{\psi}_k = \frac{1}{N}\sum_j \psi_j e^{-2\pi i j k/N}.
```

More precisely, the finite-resolution nonlinear term is
`-i*g*P_psi[psi*R*P_rho[|psi|^2]]`, where `R` is the selected model's density
response. Both projectors exclude the Nyquist mode; `P_psi` additionally
removes the mean when negative-order hypoviscosity is active. The same
wavefunction projector is applied to every integration-stage RHS and to the
forcing before injection normalization. The density projector keeps the mean
and excludes both cutoff endpoints so its physical field remains real.

This density-projected formulation differs at finite resolution from
projecting the full cubic product only once. Each of its two quadratic
products is dealiased by 3/2 padding. The nonlinear energy actually reported is

```math
H_{\mathrm{nl},h}=\frac{gL}{2}\sum_{|m|<N/2}R(k_m)
\left|\widehat{P_\rho[|\psi|^2]}_m\right|^2.
```

It approaches the corresponding continuum Hamiltonian above as the density
becomes resolved. See [Krstulovic and Brachet, Eq. 18](https://arxiv.org/pdf/1010.0116)
for the density-projected truncated GP formulation.

The nonlinear FFT plans operate directly on reusable, aligned working
buffers. When `nonlinearityCoefficient` is zero, nonlinear stage evaluations
return zero without executing FFTs; density transforms still run when needed
for diagnostics.

## Requirements

- CMake 3.20 or newer
- A C++20 compiler
- FFTW3 development headers and library
- HDF5 development headers and library for optional HDF5 snapshots
- Python 3 for the end-to-end regression test
- NumPy and Matplotlib for the analysis scripts; `h5py` for HDF5 plotting

OpenMP, FFTW's threads library, and HDF5 are optional. If HDF5 is unavailable,
the default text-only build and existing parameter files continue to work.

## Build and test

```bash
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release
cmake --build build/release --parallel
ctest --test-dir build/release --output-on-failure
```

The convenience Makefile provides the same workflow:

```bash
make
make test
```

Use `-DSH1D_OPENMP=OFF` for a strictly serial build.
Use `-DSH1D_HDF5=OFF` to disable HDF5 discovery explicitly.

## Performance benchmark

This benchmark measures complete Schrödinger--Helmholtz ETD4-B timesteps at several spectral
resolutions. Each step evaluates the nonlinearity four times, and each evaluation performs four
complex transforms on a 3/2-padded grid. Points are medians of three calibrated trials lasting
about 0.75 seconds; error bars span the observed minimum and maximum. The speedup panel is
normalized by the separately compiled serial CPU executable.

![Serial CPU and OpenMP/FFTW thread scaling](benchmarks/thread_scaling.svg)

These results were measured on an AMD Ryzen 9 9900X using a serial build and threaded builds with
1, 2, 4, 8, or 12 threads. Lower timestep time is better:

| Resolution | CPU serial | 1 thread | 2 threads | 4 threads | 8 threads | 12 threads |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 0.0282 ms | 0.0285 ms | 0.108 ms | 0.166 ms | 0.308 ms | 0.573 ms |
| 1,024 | 0.0592 ms | 0.0600 ms | 0.149 ms | 0.202 ms | 0.345 ms | 0.744 ms |
| 2,048 | 0.131 ms | 0.132 ms | 0.221 ms | 0.269 ms | 0.404 ms | 0.818 ms |
| 4,096 | 0.388 ms | 0.391 ms | 0.459 ms | 0.501 ms | 0.630 ms | 1.055 ms |
| 8,192 | 0.916 ms | 0.926 ms | 0.962 ms | 1.017 ms | 1.185 ms | 1.608 ms |
| 16,384 | 2.682 ms | 2.704 ms | 1.988 ms | 2.106 ms | 2.259 ms | 2.701 ms |

One thread is fastest through 8,192 points. At the maximum supported resolution, two threads are
best and provide a 1.35x speedup over the serial build; adding further threads reduces performance.
The transforms are too small to amortize additional thread-management and synchronization costs.
These results are specific to this machine and FFTW build.

The timed interval starts after FFTW initialization and planning, allocation, coefficient and
state construction, and three warm-up steps. Diagnostics and file output are excluded, so the
figure measures sustained timestep throughput rather than process startup. Raw trials, system
metadata, and reproduction scripts are in [`benchmarks/`](benchmarks/).

## Quick start

Run the small forced example from the repository root:

```bash
./build/release/schrodinger_helmholtz examples/quickstart.params
```

Equivalent small examples select the other two equations:

```bash
./build/release/schrodinger_helmholtz examples/long_wave.params
./build/release/schrodinger_helmholtz examples/nonlinear_schrodinger.params
```

It writes physical wavefunctions and checkpoints under `data/quickstart/`,
and diagnostics under `output/quickstart/`. A second invocation with the same
parameter file resumes automatically and performs another `numberOfSteps`.

The executable reads `params.txt` when no parameter path is supplied:

```bash
./build/release/schrodinger_helmholtz
```

## Parameters

Each nonempty line is `key value` or `key = value`; `#` starts a comment.
Unknown keys, invalid values, and extra fields stop the run.

| Key | Purpose |
| --- | --- |
| `gridPoints` | Base-grid size; a multiple of four from 8 through 16384 |
| `domainLength` | Periodic-domain length |
| `timeStep`, `numberOfSteps` | Fixed step and additional steps for this invocation |
| `outputIntervalSteps` | Stored-frame cadence; the final step is always saved |
| `diagnosticSampleIntervalSteps` | Flux/spectrum averaging cadence in steps; `0` (default) samples only at output frames |
| `model` | `schrodingerHelmholtz`, `longWave`, or `nonlinearSchrodinger` |
| `integrator` | `etd2`, `etd4`, or `rk2` |
| `dispersionCoefficient` | Coefficient `c` |
| `nonlinearityCoefficient` | Coefficient `g` |
| `chemicalPotential` | Coefficient `mu` |
| `helmholtzParameter` | `beta >= 0`; used by the full and long-wave models |
| `hyperviscosity`, `hyperviscosityOrder` | Small-scale damping coefficient and order |
| `hypoviscosity`, `hypoviscosityOrder` | Large-scale damping coefficient and order |
| `forcingEnabled` | Enable deterministic or stochastic forcing |
| `forcingProfile` | `annulus`, `gaussian`, `exponential`, `logNormal`, or `singleMode` |
| `forcingWavenumber`, `forcingWidth` | Forcing location and width in physical wavenumber |
| `forcingAmplitude`, `forcingShapeOrder` | Forcing magnitude and exponential-profile order |
| `forcingLogWidth` | Log-space standard deviation for `logNormal` forcing |
| `targetWaveActionInjectionRate` | Rescale stochastic forcing when positive |
| `randomSeed` | Reproducible 64-bit seed; zero selects and records a time-based seed |
| `initialConditionFile` | Optional `real imag` or `x real imag` physical field |
| `threadCount` | FFTW/OpenMP threads; zero chooses automatically and is capped at two |
| `writeModeDiagnostics` | Write every complex Fourier mode to `modes.csv` |
| `fieldOutputFormat` | Physical snapshots: `text` (default), `hdf5`, or `both` |
| `hdf5CompressionLevel` | Deflate level from 0 (off) through 9 |
| `fftwPlanning` | FFTW planner: `estimate` (default), `measure`, or `patient` |
| `fftwWisdomFile` | Optional FFTW wisdom file to import and update |
| `overwriteOutput` | Replace managed output from an existing non-restart run |
| `dataDirectory`, `outputDirectory` | State and diagnostic locations |

Stochastic profiles use independent circular complex Gaussian increments.
Their covariance is integrated exactly through the linear damping over one
time step, and both random-generator states are stored in every checkpoint.
`singleMode` is deterministic and acts at both signs of the selected physical
wavenumber.

To average fluxes and spectra more frequently than you write files, set, for example:

```text
outputIntervalSteps 1000
diagnosticSampleIntervalSteps 100
```

A positive sampling interval includes the initial state, then samples every
specified number of completed steps. Each sample contributes equally to the
running averages. Samples accumulate in memory; CSV files, snapshots, and
checkpoints are still written only at the output cadence and final step.
The existing instantaneous columns describe the stored frame, while the
`*_average` columns include all scheduled samples up to that frame. An output
between scheduled samples does not add another sample, including at the end
of a run. Sampling and output intervals need not divide one another.

The sampling cadence continues across restarts, including when an invocation
ends between samples. Omitting `diagnosticSampleIntervalSteps` or setting it
to `0` retains the original behavior: one average sample per output frame,
without an initial-state sample. Diagnostic evaluations require additional
FFTs, so sampling every step can add noticeable overhead; sampling every
100 steps is a reasonable starting point to benchmark and refine for your run.

`measure` and `patient` planning spend more time during startup to search for
faster FFT implementations. Setting `fftwWisdomFile` persists those plans;
subsequent invocations import the file before creating any transforms and
update it after a successful run.

## Output and restart

Every fresh run saves frame zero, followed by the requested cadence and final
step. Output frames are numbered with eight digits.

| Location | Contents |
| --- | --- |
| `dataDirectory/wavefunction_NNNNNNNN.dat` | `x real imaginary` physical field, written in 17-digit scientific notation |
| `dataDirectory/wavefunction_NNNNNNNN.h5` | Optional self-describing HDF5 physical field |
| `dataDirectory/checkpoint_NNNNNNNN.bin` | Spectral state, time, frame, and random-generator state |
| `dataDirectory/restart_state.txt` | Latest committed checkpoint |
| `outputDirectory/diagnostics.csv` | Wave action, energy components, and dissipation rates |
| `outputDirectory/spectra.csv` | Instantaneous and running-average wave-action spectra |
| `outputDirectory/fluxes.csv` | Instantaneous and running-average wave-action/energy fluxes |
| `outputDirectory/modes.csv` | Optional complex Fourier modes |
| `outputDirectory/forcing_*.csv` | Resolved forcing profile and injection coefficients |
| `outputDirectory/segments/` | Per-invocation resolved parameters and start state |

Floating-point values in text and CSV data use scientific notation.

Each output frame is protected by a transaction journal covering its CSV rows,
physical snapshot, checkpoint, and restart metadata. An interrupted frame is
rolled back automatically on the next invocation; fully committed frames are
retained. A detected restart always takes precedence over
`initialConditionFile`; use new output directories for an independent run.

Checkpoint format version 3 stores diagnostic sums, an independent sample count,
and the completed-step counter, so both averages and sampling cadence continue
across restarts. Versions 1 and 2 remain readable. Version-1 sums are reconstructed
once from the committed instantaneous CSV history, with the precision available
in those files; version 2 already stores full-precision sums. For these older
checkpoints, the new step counter starts at the restart point.

Changing the sampling interval on restart retains all previous sums and their
sample count, so the combined average mixes the old and new sampling densities.
Use new run directories for an average with one sampling density throughout.
Recovery uses bounded memory and leaves clean CSV files in place.

The stage-projection correction changes trajectories relative to v0.3.0 when
excluded modes would have been generated in intermediate stages. Existing
checkpoints continue using the corrected method; new runs are needed for
comparisons with the previous implementation. Older executables cannot read
the new version-3 checkpoints.

HDF5 files can also be used as `initialConditionFile` values. When HDF5 support
is enabled, convert a snapshot back to the established text layout with:

```bash
./build/release/sh1d_hdf5_export input.h5 output.dat
./build/release/sh1d_hdf5_export input.h5 output.dat --format gnuplot
```

## Plotting and movies

The [`scripts/`](scripts/) directory contains notebooks for the wavefunction,
spectrum, and time diagnostics, plus a command-line movie renderer. See
[`scripts/README.md`](scripts/README.md) for examples.

## Parallel execution

The solver is intentionally CPU-only and `gridPoints` is limited to 16384. Explicit positive
`threadCount` values are accepted; zero automatically selects at most two threads. The benchmark
above shows that one thread is the best default for ordinary resolutions and two threads can help
at the resolution limit. Larger thread counts are available for other machines but are slower on
the benchmark system.

For parameter scans or ensemble statistics, run independent simulations in
parallel with distinct `dataDirectory` and `outputDirectory` values. This
coarse-grained approach should scale much better than distributing a single
small 1D FFT. MPI and CUDA backends are intentionally outside the scope of
this solver.

## Repository layout

```text
src/
  main.cpp                    executable entry point
  benchmark.cpp               warmed-up complete-timestep benchmark entry point
  parameters.cpp/.hpp         parse, assign, validate, and record settings
  spectral.cpp/.hpp           Fourier indexing and spectral constraints
  fftw_utils.cpp/.hpp         reusable complex FFTW transforms
  host_stepper.hpp            backend-independent host integration stages
  hdf5_io.cpp/.hpp            optional self-describing field snapshots
  nonlinear.cpp/.hpp          dealiased nonlinear and density operators
  integrator.hpp              shared ETD and integrating-factor formulas
  solver.cpp/.hpp             forcing, integration, and run orchestration
  diagnostics.cpp             invariants, spectra, fluxes, and mode output
  output.cpp/.hpp             snapshots, checkpoints, and restart parsing
  output_transaction.cpp      atomic multi-file frame and run records
examples/                     small reproducible parameter files
benchmarks/                   runner, raw timings, metadata, and scaling plot
tests/                        numerical, parameter, and restart regressions
scripts/                      plotting notebooks, readers, and movie renderer
params.txt                    representative forced/dissipated run
```

Configuration strings are converted at the input boundary into typed `Model`,
`Integrator`, and `ForcingProfile` values. Parsing, typed assignment, and
cross-parameter validation are separate steps, so numerical code does not
interpret raw configuration text. The solver similarly keeps run preparation,
restart restoration, time stepping, diagnostics, and state output behind
focused functions.

## Version history

These versions were assigned retrospectively to the main development milestones;
the dates below are the dates of the tagged commits.

| Version | Date | Changes |
| --- | --- | --- |
| `v0.3.0` | 2026-10-08 | Added CI and provenance records, temporal-convergence and recovery tests, FFTW planning/wisdom, optional HDF5 I/O, transactional frames, and a separated host time stepper. |
| `v0.2.0` | 2026-10-04 | Refined the typed solver structure and added a reproducible serial/OpenMP benchmark harness, raw timing data, a scaling plot and additional numerical checks. |
| `v0.1.0` | 2026-09-23 | Introduced the modern C++20 solver unifying the Schrödinger–Helmholtz, long-wave and cubic-NLS models, with validated parameters, restartable output, plotting tools and numerical/regression tests. |

## License and citation

Copyright (c) 2022–2026 Jason Laurie. This project is distributed under the
[BSD 3-Clause License](LICENSE). Third-party dependencies, including FFTW,
remain subject to their own license terms.

If this software contributes to research or a publication, please cite it
using the metadata in [`CITATION.cff`](CITATION.cff).
