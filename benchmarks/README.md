# CPU thread-scaling benchmark

The recorded thread sweep uses FFTW’s OpenMP library (`fftw3_omp`) and `estimate` planning.

This benchmark times complete ETD4-B timesteps for the Schrödinger--Helmholtz model. Each step
performs four nonlinear evaluations, and each evaluation contains four complex FFTs on the
3/2-padded grid.

Construction, FFT planning, allocation, coefficient creation, state initialization, and warm-up
happen before the timed interval. Diagnostics and file output are excluded. The serial reference
is compiled without OpenMP or threaded FFTW; the other configurations use the production
OpenMP/FFTW build with the requested thread count. On Linux the runner uses
`taskset` when available to assign one logical CPU per physical core before using SMT
siblings. The process CPU mask applies to both the solver’s OpenMP loops and the FFTs.

```bash
cmake -S . -B build/benchmarks -DCMAKE_BUILD_TYPE=Release
cmake --build build/benchmarks --parallel \
  --target sh1d_benchmark_cpu_serial sh1d_benchmark_cpu
python3 benchmarks/run_benchmarks.py --threads 1 2 4 6 8 12 24 --overwrite
python3 benchmarks/plot_benchmarks.py
```

Raw trials are in `results.csv`. The checked-in `system.json` records the machine,
build, assigned CPU masks, timing exclusions, and sampled background activity. The runner uses the Python standard library; plot generation also requires
Matplotlib.

The 6-thread and 24-thread series were added using the same executable as the original
sweep. See `thread_sweep_extension` in `system.json` for their run metadata.
