#!/usr/bin/env python3
"""Read-only audit of saved SH1D fluxes; writes review artifacts elsewhere.

Usage: python3 analysis/energy_flux_review.py --root ~/Projects/1dSchrodingerHelmholtz
Uses independent NumPy transforms on a 2N grid and the solver's two projectors.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parameters(path):
    result = {}
    for line in path.read_text().splitlines():
        fields = line.split("#", 1)[0].split()
        if len(fields) >= 2:
            result[fields[0]] = fields[1].strip('"')
    return result


def reconstruct(physical, p, forcing_power):
    n = len(physical)
    length = float(p["domainLength"])
    c, g, mu, beta = [float(p[key]) for key in (
        "dispersionCoefficient", "nonlinearityCoefficient", "chemicalPotential",
        "helmholtzParameter")]
    mode = np.rint(np.fft.fftfreq(n) * n).astype(int)
    index = mode % (2*n)
    k = mode * 2*np.pi / length
    omega = -c*k*k + mu
    response = (1/(1+beta*k*k) if p["model"] == "schrodingerHelmholtz"
                else 1-beta*k*k if p["model"] == "longWave" else np.ones(n))
    response[n//2] = 0
    z = np.fft.fft(physical)/n
    z[n//2] = 0
    remove_mean = float(p["hypoviscosity"]) > 0 and float(p["hypoviscosityOrder"]) < 0
    if remove_mean:
        z[0] = 0

    def inverse(z):
        padded = np.zeros(2*n, complex)
        padded[index] = z
        return np.fft.ifft(padded)*(2*n)

    def forward(x):
        return (np.fft.fft(x)/(2*n))[index]

    psi = inverse(z)
    rho = forward(abs(psi)**2)
    rho[n//2] = 0
    nonlinear = -1j*g*forward(psi*inverse(response*rho))
    nonlinear[n//2] = 0
    if remove_mean:
        nonlinear[0] = 0
    dot = -1j*omega*z + nonlinear
    rho_dot = forward(2*np.real(np.conj(psi)*inverse(dot)))
    rho_dot[n//2] = 0
    transfer = 2*length*np.real(np.conj(z)*nonlinear)

    def fold(values):
        return np.bincount(abs(mode), weights=values, minlength=n//2+1)[:n//2]

    quadratic = np.cumsum(fold(-omega*transfer))
    interaction = np.cumsum(fold(-g*length*response*np.real(np.conj(rho)*rho_dot)))
    full = quadratic+interaction
    wave = np.cumsum(fold(-transfer))
    h2 = fold(length*omega*abs(z)**2)
    h4 = fold(.5*g*length*response*abs(rho)**2)
    damping = np.zeros(n)
    for coefficient, order in [("hypoviscosity", "hypoviscosityOrder"),
                                ("hyperviscosity", "hyperviscosityOrder")]:
        rate = float(p[coefficient])
        if rate:
            damping[mode != 0] += rate*(k[mode != 0]**2)**float(p[order])
            if float(p[order]) >= 0:
                damping[0] += rate*0.**float(p[order])
    damp_rho_dot = forward(2*np.real(np.conj(psi)*inverse(-damping*z)))
    loss2 = fold(2*length*omega*damping*abs(z)**2)
    loss4 = fold(-g*length*response*np.real(np.conj(rho)*damp_rho_dot))

    # Exact Ito source for H4 under independent circular complex additive noise.
    padded_s, padded_power = np.zeros(2*n), np.zeros(2*n)
    padded_s[index], padded_power[index] = forcing_power, abs(z)**2
    corr = np.fft.ifft(np.fft.fft(padded_s)*np.conj(np.fft.fft(padded_power))).real
    variance = corr[index]+corr[(-mode) % (2*n)]
    source4 = .5*g*length*response*variance
    source4[0] += g*length*forcing_power.sum()*rho[0].real
    source = fold(length*omega*forcing_power+source4)
    return wave, quadratic, full, h2, h4, loss2, loss4, source


def audit(root, name):
    out = root / "run" / f"output_{name}"
    data = root / "run" / f"data_{name}"
    p = parameters(out / "resolved_parameters.txt")
    n = int(p["gridPoints"])
    diagnostics = np.loadtxt(out / "diagnostics.csv", delimiter=",", skiprows=1)
    forcing = np.loadtxt(out / "forcing_spectrum.csv", delimiter=",", skiprows=1)
    # Forcing spectrum columns: mode,wavenumber,amplitude,... (read header explicitly).
    header = (out / "forcing_spectrum.csv").open().readline().strip().split(",")
    forcing_power = forcing[:, header.index("amplitude")]**2
    stored = np.loadtxt(out / "fluxes.csv", delimiter=",", skiprows=1,
                        usecols=(3, 4, 5, 6)).reshape(-1, n//2, 4)
    if len(stored) != len(diagnostics):
        raise ValueError("Flux and diagnostic frame counts differ")
    results = []
    for row in diagnostics:
        field = np.loadtxt(data / f"wavefunction_{int(row[1]):08d}.dat")
        results.append(reconstruct(field[:, 1]+1j*field[:, 2], p, forcing_power))
    values = np.array(results)
    time = diagnostics[:, 0]
    start = len(time)//2
    late = slice(start, None)
    k = np.arange(n//2)*2*np.pi/float(p["domainLength"])
    injection2 = float(p["domainLength"])*np.sum(
        (-float(p["dispersionCoefficient"])*forcing[:, header.index("wavenumber")]**2
         + float(p["chemicalPotential"]))*forcing_power)
    # Four contiguous blocks expose sampling variability without assuming independence.
    blocks = np.array_split(np.arange(start, len(time)), 4)
    selected = [int(np.argmin(abs(k-target))) for target in (40, 64, 100, 128, 256)]
    # High-pass quadratic budget avoids differentiating sparsely sampled fields.
    # J2(K) = d H2(>K)/dt + D2(>K) - I2(>K).
    high_energy = values[:,3].sum(axis=1)[:,None]-np.cumsum(values[:,3],axis=1)
    high_loss = values[:,5].sum(axis=1)[:,None]-np.cumsum(values[:,5],axis=1)
    injection_shell = np.bincount(
        abs(np.rint(forcing[:,header.index("mode")]).astype(int)),
        weights=float(p["domainLength"])*(-float(p["dispersionCoefficient"])*
            forcing[:,header.index("wavenumber")]**2+float(p["chemicalPotential"]))*forcing_power,
        minlength=n//2+1)[:n//2]
    duration = time[-1]-time[start]
    high_storage_rate = (high_energy[-1]-high_energy[start])/duration
    high_budget = (high_storage_rate + np.trapezoid(high_loss[late],time[late],axis=0)/duration
                   -(injection2-np.cumsum(injection_shell)))
    summary = {
        "frames": len(time), "time_range": time[[0, -1]].tolist(),
        "analysis_window": time[[start, -1]].tolist(),
        "sample_spacing_median": float(np.median(np.diff(time))),
        "quadratic_injection": injection2,
        "mean_quadratic_loss_hypo": float(diagnostics[late, 9].mean()),
        "mean_quadratic_loss_hyper": float(diagnostics[late, 10].mean()),
        "linear_fit_growth_action_H2_H4_H": np.polyfit(time[late], diagnostics[late][:, [2,3,5,6]], 1)[0].tolist(),
        "first_last_window_H": diagnostics[[start, -1], 6].tolist(),
        "mean_H4_over_H2": float(np.mean(abs(diagnostics[late, 5])/diagnostics[late, 3])),
        "mean_varying_H4_over_H2": float(np.mean(
            abs(diagnostics[late, 5]-.5*float(p["nonlinearityCoefficient"])*
                diagnostics[late, 2]**2/float(p["domainLength"]))/diagnostics[late, 3])),
        "max_wave_flux_reconstruction_error": float(abs(values[:, 0]-stored[:,:,0]).max()),
        "max_full_flux_reconstruction_error": float(abs(values[:, 2]-stored[:,:,1]).max()),
        "max_full_flux_magnitude": float(abs(stored[:,:,1]).max()),
        "max_full_flux_endpoint": float(abs(values[:,2,-1]).max()),
        "max_H2_reconstruction_error": float(abs(values[:,3].sum(axis=1)-diagnostics[:,3]-diagnostics[:,4]).max()),
        "max_H4_reconstruction_error": float(abs(values[:,4].sum(axis=1)-diagnostics[:,5]).max()),
        "running_average_reconstruction_error": float(abs(stored[-1,:,3]-stored[:,:,1].mean(axis=0)).max()),
        "mean_full_Hamiltonian_Ito_injection": float(values[late,7].sum(axis=1).mean()),
        "mean_full_Hamiltonian_damping_loss": float((values[late,5]+values[late,6]).sum(axis=1).mean()),
        "selected_fluxes": [],
    }
    for i in selected:
        summary["selected_fluxes"].append({
            "k": float(k[i]), "quadratic_flux_mean": float(values[late,1,i].mean()),
            "full_flux_mean": float(values[late,2,i].mean()),
            "full_flux_std": float(values[late,2,i].std()),
            "high_pass_quadratic_flux_budget": float(high_budget[i]),
            "high_pass_quadratic_storage_rate": float(high_storage_rate[i]),
            "high_pass_quadratic_flux_snapshot_mean": float((values[late,1,i]-values[late,1,-1]).mean()),
            "quadratic_flux_blocks": [float(values[b,1,i].mean()) for b in blocks],
            "full_flux_blocks": [float(values[b,2,i].mean()) for b in blocks],
        })
    curves = {"k": k, "time": time, "diagnostics": diagnostics,
              "quadratic": values[late,1].mean(axis=0),
              "full": values[late,2].mean(axis=0),
              "full_blocks": np.array([values[b,2].mean(axis=0) for b in blocks]),
              "quadratic_blocks": np.array([values[b,1].mean(axis=0) for b in blocks]),
              "full_source_minus_loss": np.cumsum((values[late,7]-values[late,5]-values[late,6]).mean(axis=0)),
              "quadratic_loss": np.cumsum(values[late,5].mean(axis=0)),
              "high_budget": high_budget, "high_storage_rate": high_storage_rate,
              "high_snapshot_mean": (values[late,1]-values[late,1,-1,None]).mean(axis=0)}
    return summary, curves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--destination", type=Path, default=Path("analysis"))
    parser.add_argument("--runs", nargs="+", default=["N1024", "N2048"])
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    summaries = {}
    fig, axes = plt.subplots(len(args.runs), 3, figsize=(16, 4.5*len(args.runs)), squeeze=False,
                             constrained_layout=True)
    budget_fig, budget_axes = plt.subplots(len(args.runs),2,figsize=(12,4*len(args.runs)),
                                           squeeze=False,constrained_layout=True)
    for row, name in enumerate(args.runs):
        summary, curves = audit(args.root, name)
        summaries[name] = summary
        k, t, d = [curves[key] for key in ("k", "time", "diagnostics")]
        np.savetxt(args.destination / f"energy_flux_budget_{name}.csv",
                   np.column_stack((k,curves["high_budget"],curves["high_storage_rate"],
                       curves["high_budget"]-curves["high_storage_rate"],curves["high_snapshot_mean"])),
                   delimiter=",",header="cutoff_K,budget_transfer,storage_rate,loss_minus_injection,snapshot_transfer_mean",
                   comments="")
        scale = summary["quadratic_injection"]
        ax = axes[row,0]
        for block in curves["full_blocks"]:
            ax.plot(k, block/scale, alpha=.3, lw=.8, color="tab:blue")
        ax.plot(k, curves["full"]/scale, label="Hamiltonian flux", color="tab:blue")
        ax.plot(k, curves["quadratic"]/scale, label="quadratic flux", color="tab:orange")
        ax.axhline(1, color="gray", ls=":")
        ax.axhline(0, color="black", lw=.6)
        ax.axvline(32, color="red", ls=":")
        ax.set(xlim=(0,min(300,k[-1])), xlabel="cutoff K", ylabel="flux / quadratic injection",
               title=f"{name}: late-half flux (faint: four blocks)")
        ax.legend(fontsize=8)
        ax = axes[row,1]
        ax.plot(t,d[:,3],label="quadratic H2")
        ax.plot(t,d[:,6],label="Hamiltonian H")
        ax.plot(t,-d[:,5],label="|interaction H4|")
        ax.set(xlabel="time",ylabel="energy",title="Energy keeps evolving")
        ax.legend(fontsize=8)
        ax = axes[row,2]
        ax.semilogy(t,d[:,9]/scale,label="IR quadratic loss / injection")
        ax.semilogy(t,d[:,10]/scale,label="UV quadratic loss / injection")
        ax.axhline(1,color="gray",ls=":")
        ax.set(xlabel="time",ylabel="quadratic loss / injection",title="Measured sink budgets")
        ax.legend(fontsize=8)
        ax = budget_axes[row,0]
        ax.plot(k,curves["high_budget"],label="mean transfer into |k| > K, from budget")
        ax.plot(k,curves["high_storage_rate"],label="energy storage rate above K",ls="--")
        ax.plot(k,curves["high_budget"]-curves["high_storage_rate"],label="loss minus injection above K",ls=":")
        ax.set(xlim=(40,300),xlabel="cutoff K",ylabel="quadratic energy / time",
               title=f"{name}: transfer from high-pass energy budget")
        ax.legend(fontsize=7)
        ax = budget_axes[row,1]
        ax.plot(k,curves["high_snapshot_mean"],label="sparse snapshot mean")
        ax.plot(k,curves["high_budget"],label="high-pass budget estimate",color="black",lw=1.5)
        ax.set_yscale("symlog",linthresh=1.e4)
        ax.set(xlim=(40,300),xlabel="cutoff K",ylabel="quadratic energy / time (symlog)",
               title="Two estimates of the same mean quadratic transfer")
        ax.legend(fontsize=8)
        print(name,json.dumps(summary),flush=True)
    fig.savefig(args.destination / "energy_flux_review.png", dpi=160)
    plt.close(fig)
    budget_fig.savefig(args.destination / "energy_flux_budget.png",dpi=160)
    plt.close(budget_fig)
    (args.destination / "energy_flux_review.json").write_text(json.dumps(summaries,indent=2)+"\n")


if __name__ == "__main__":
    main()
