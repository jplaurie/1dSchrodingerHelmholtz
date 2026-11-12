Review of the energy-flux diagnostic, 12 November 2026.

I examined `/home/jpl/Projects/1dSchrodingerHelmholtz`, particularly
`src/diagnostics.cpp`, `src/nonlinear.cpp`, and `src/solver.cpp`, and the saved
N1024 and N2048 runs. The diagnostic source is identical in the Projects and
GitHub checkouts. No production source, parameters, checkpoints, or saved data
were modified. The analysis script and figures are in the GitHub checkout.

**Clarification after the low-wavenumber boundary question:** The plotted
high-pass quadratic transfer J2 is not the cumulative full-Hamiltonian flux
in `energy_flux`. Unlike that flux, J2 need not vanish at K=0: it includes
the global conservative exchange between H2 and H4. Calling its approximately
flat segment evidence that the requested flux plateau exists was too strong.
The full-Hamiltonian flux in the saved data does vanish at K=0 to numerical
precision. The mathematical distinction is spelled out below.

The formula is consistent with the reported Hamiltonian. Sparse diagnostic
sampling is a strong candidate explanation for the noisy average; a dense
sampling pilot is needed to demonstrate convergence of that same diagnostic.
The budget comparison alone does not establish a plateau in `energy_flux`
or prove that more frequent sampling will produce one.

1. **Flux sampling is the main actionable problem.**

   `Solver::run` calls `appendDiagnostics` only when writing a saved frame
   (`src/solver.cpp:342`, `:358`). `appendDiagnostics` then adds that single
   instantaneous flux sample to a running arithmetic mean
   (`src/diagnostics.cpp:101`). It does not integrate transfer between frames.

   Both examined runs save one frame every 10 physical time units. For N2048,
   over the last half of its recorded times (43790–49800), the standard
   deviation of the instantaneous full-Hamiltonian flux at K=64 is
   4.37e8. Its sparse sample mean is 3.91e7. Expected quadratic injection is
   only 4587.3 in the same integrated energy/time units. Four contiguous blocks
   give means of 7.98e7, 3.54e7, 1.40e7, and 2.70e7. These are block comparisons,
   not independent samples or confidence intervals.

   More directly, two estimates of exactly the same high-pass quadratic
   transfer disagree by orders of magnitude. Over the last half of N1024,
   at K=64 the energy-budget estimate is 9665, while the instantaneous-snapshot
   mean is 3.17e6. See the calculation below. An instantaneous RHS may be
   accurate while its sparse average is a poor estimate of a time integral.

2. **The existing column is a particular full-Hamiltonian flux, whereas the
   wave-kinetic energy is quadratic.**

   Write z_k = psi_hat(k), rho_q = P_rho[|psi|^2]_hat(q),
   omega_k = -c k^2 + mu, R(q) for the model's real density response, and B_k
   for the nonlinear RHS returned by `NonlinearOperator::evaluate`.
   The conservative RHS is

   ```math
   \dot z_k^C=-i\omega_k z_k+B_k.
   ```

   The code computes

   ```math
   \Pi_H(K)=-\left.\frac{d}{dt}\left[
      L\sum_{|k|\le K}\omega_k|z_k|^2
      +\frac{gL}{2}\sum_{|q|\le K}R(q)|\rho_q|^2
   \right]\right|_C.
   ```

   Quadratic energy is assigned to wavefunction wavenumber k, and interaction
   energy is assigned to density wavenumber q. Density wavenumbers are
   differences of wavefunction wavenumbers; these are distinct partitions.
   This is a consistent partition of the discrete conserved Hamiltonian,
   but the interpretation must be stated when comparing with a wave cascade.

   In contrast, the quadratic diagnostic is

   ```math
   T_k=2L\operatorname{Re}(z_k^*B_k),\qquad
   \Pi_2(K)=-\sum_{|k|\le K}\omega_k T_k.
   ```

   Pi_2 at the final retained mode need not vanish: H2 exchanges energy with
   H4. The transfer into the complementary high-pass region is

   ```math
   J_2(K)=\sum_{|k|>K}\omega_kT_k
         =\Pi_2(K)-\Pi_2(K_{\max}).
   ```

   Since the state zero mode is suppressed in these runs, Pi_2(0)=0 but
   J_2(0)=dH2/dt|C=-dH4/dt|C need not vanish. Equivalently,
   Pi_2(K)=J_2(K)-J_2(0). Estimating the offset from the finite-window
   whole-system budget also involves the realized forcing fluctuations;
   simply subtracting its expected-injection budget estimate is not an
   exact correction for a single realization.

   Keeping both quadratic and full-Hamiltonian diagnostics would make this
   distinction visible. The kinetic description of this same model conserves
   quadratic wave energy; see [Colleaux et al., Eq. (7)](https://arxiv.org/html/2412.14153v1).
   The kinetic variables additionally involve a near-identity canonical
   transformation, so an instantaneous raw-field diagnostic is not an exact
   six-wave kinetic flux at finite nonlinearity.

3. **The signs, normalization, density derivative, and cumulative sums check
   out.**

   In `src/diagnostics.cpp:83`, the wave transfer is minus the conservative
   action derivative. The gradient term at line 87 is minus the derivative of
   -c L k^2 |z_k|^2, and `mu * wave` supplies the chemical term. The last term
   is -g L R Re(rho* rho_dot); the factor 2 from differentiating |rho|^2
   correctly cancels the 1/2 in H4. The cumulative sum therefore uses the
   conventional positive-outward sign.

   `densityTimeDerivativeSpectrum` computes the transform of
   2 Re(psi* psi_dot) on a padded grid. Importantly, the code supplies the full
   conservative psi_dot, including dispersion. Dropping that linear term
   while retaining the interaction-energy derivative would change the flux
   and generally break total-Hamiltonian closure.

   The normalized Fourier coefficients require the factor L used here. The
   shell bins already add positive and negative modes. No extra factor 2 or
   dk is required for this cumulative discrete sum. Excluding the Nyquist
   state/density modes agrees with the evolution projectors. Forcing and
   damping are deliberately excluded from a conservative transfer diagnostic.

   I reconstructed the fluxes independently from every saved field used here:
   3776 N1024 frames and 1204 N2048 frames. The NumPy implementation uses a
   different, 2N padded grid with the same spectral projectors. The largest
   full-flux discrepancy was 1.03e-4 against instantaneous fluxes reaching
   1.69e10. The largest wave-flux discrepancy was 1.27e-8. Reconstructed H2
   and H4 also agree to relative floating-point accuracy.

   A separate small-grid check used explicit convolution sums and centered
   finite differences of the energy in each cutoff region, for all three
   models. Maximum flux discrepancies were below 1.5e-9. Existing serial and
   threaded direct-convolution tests and the CPU regression test also passed
   (3/3). These checks support the formula; they do not validate long-time
   stochastic statistics.

**An alternative estimate using saved data.**

Above the forcing band, the time-averaged quadratic transfer into modes
|k| > K can be recovered without sampling the large oscillatory conservative
RHS:

```math
\overline{J_2(K)}\simeq
 \frac{H_2^{>K}(t_b)-H_2^{>K}(t_a)}{t_b-t_a}
 +\overline{D_2^{>K}}-I_2^{>K}.
```

Here D2 is the positive quadratic damping loss and I2 is expected quadratic
noise injection. The omitted term is the realized forcing martingale divided
by the window length. For this narrow pump at k=32 it is negligible above
K=64; this is not an assumption of statistical stationarity. Damping is
integrated with trapezoidal quadrature on saved samples, so this remains a
finite-sampling estimate of the loss integral. The storage term uses the
actual endpoint energies. The nonzero lognormal forcing tail is included
in the expected injection calculation.

The results in integrated energy/time units are:

| Cutoff K | N1024 budget transfer | N1024 snapshot mean of same transfer | N2048 budget transfer |
| --- | ---: | ---: | ---: |
| 40 | 9669.5 | 1.77e6 | 9822.0 |
| 64 | 9665.0 | 3.17e6 | 9354.6 |
| 100 | 9765.2 | 2.43e7 | 9650.8 |
| 128 | 9527.6 | 6.48e5 | 8364.0 |
| 256 | 20.94 | 1.23e4 | 1747.5 |

Windows: N1024 t=18890.0005–37760.0069; N2048
t=43790.0177–49800.0285. Only the instantaneous columns were used for the
snapshot comparisons; these are not the whole-run running averages.

Across all 89 N1024 cutoffs K=40,...,128, the mean budget transfer is
9633.59, with a minimum of 9287.89 and maximum of 9918.05. The largest
deviation from that mean is 3.59%. `flux_plateau_N1024.png` (also PDF)
shows the full curve and a zoom of this approximately flat range. This is
J2, not the existing full-Hamiltonian `energy_flux` column.

**A stationary cascade is still a separate question.**

For N2048 the late-half mean quadratic UV loss is only 4.886, compared with
quadratic injection 4587.3. At K=64, 9349.7 of the inferred transfer 9354.6 is
energy storage above the cutoff. Energy is predominantly building up there.
For N1024 the situation is different: at K=64, storage accounts for 2012.8
of transfer 9665.0 and most of the remainder is UV loss. N1024 therefore has
evidence of transport to its sink, although its energy continues to evolve.

The N2048 run is a continuation at a later time with a different UV damping
coefficient, not a matched resolution convergence test. Comparing these two
curves alone cannot isolate spatial-resolution error.

Quadratic injection and loss are not a complete budget for the full
Hamiltonian: nonlinear energy also receives forcing and damping contributions.
`forcing_summary.csv` reports spectral coefficients without L; the values
above include L. The raw |H4|/H2 ratio is about 0.30 in both late windows,
but most H4 is the uniform-density term g N^2/(2L), which generates a uniform
phase rotation in conservative dynamics. After removing that term, the mean
ratio is about 0.015 for N1024 and 0.011 for N2048. The raw 0.30 ratio alone
would be a misleading argument against weak wave dynamics. These ratios
also do not establish homogeneity or kinetic validity.

**Recommended implementation changes, in order.**

1. Accumulate flux during integration independently of saving fields. Start
   with a short dense-sampling pilot and compare progressively downsampled
   integrals to choose a converged measurement interval. Accumulate with
   time weights and emit interval averages. Do not run millions of expensive
   extra FFTs blindly before establishing an adequate sampling rate.
2. Save full-Hamiltonian flux, quadratic low-pass flux, and/or quadratic
   high-pass transfer with explicit names and documented definitions. Keep
   existing columns compatible with old analysis files.
3. Output per-window averages and allow a burn-in time. Current averages
   include startup and give equal weight to every saved frame, including
   shortened final intervals. Restarts preserve those averages.
4. Check measured flux against storage, forcing, and damping on the same
   window. Use approximate stationarity and block stability in addition to
   visual flatness before interpreting a weak-turbulence plateau.

Reproduce the field reconstruction, tables, and overview figures from the
GitHub checkout with:

```bash
MPLCONFIGDIR=/tmp/sh1d-flux-matplotlib python3 analysis/energy_flux_review.py \
  --root /home/jpl/Projects/1dSchrodingerHelmholtz
```

`energy_flux_review.json` contains the numerical results;
`energy_flux_budget_N1024.csv` and `energy_flux_budget_N2048.csv` contain
the budget and sparse-snapshot curves. `energy_flux_review.png` compares
the original diagnostic with quadratic flux and energy histories;
`energy_flux_budget.png` compares two estimates of the same high-pass
quadratic transfer.

Recreate the focused plateau figure from the generated CSV with
`MPLCONFIGDIR=/tmp/sh1d-flux-matplotlib python3 analysis/plot_flux_plateau.py`.
