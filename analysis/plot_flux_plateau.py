#!/usr/bin/env python3
"""Plot the finite-window N1024 quadratic transfer reconstructed by the audit."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

directory = Path(__file__).resolve().parent
data = np.loadtxt(directory / "energy_flux_budget_N1024.csv", delimiter=",", skiprows=1)
k, transfer, storage, net_loss, snapshot_mean = data.T
window = (k >= 40) & (k <= 128)
mean = transfer[window].mean()
variation = np.max(abs(transfer[window]-mean))/mean

plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.facecolor": "white"})
fig, axes = plt.subplots(1,2,figsize=(12,5.3))
fig.subplots_adjust(left=.08,right=.97,bottom=.22,top=.77,wspace=.23)
fig.suptitle("N = 1024: high-pass quadratic-energy budget",fontsize=17,y=.96)
fig.text(.5,.865,"Saved-data energy budget over t = 18,890–37,760; forcing centred at k = 32",
         ha="center",color="#444444",fontsize=11)

ax = axes[0]
ax.axvspan(40,128,color="#dbeafe",alpha=.65)
ax.plot(k,transfer/1000,color="#1d4ed8",lw=2.4,label="Transfer into |k| > K, from budget")
ax.plot(k,net_loss/1000,color="#d97706",lw=1.7,label="Damping loss − injection above K")
ax.plot(k,storage/1000,color="#15803d",lw=1.7,ls="--",label="Energy storage rate above K")
ax.axvline(32,color="#dc2626",ls=":",lw=1)
ax.set(xlim=(0,280),ylim=(-.5,11),xlabel="Cutoff K",
       ylabel=r"Quadratic energy / time  ($\times 10^3$)",title="Transport and its budget contributions")
ax.axhline(0,color="#888888",lw=.7)
ax.grid(axis="y",alpha=.18)
ax.legend(loc="lower left",fontsize=8.5,framealpha=.95)

ax = axes[1]
ax.plot(k[window],transfer[window]/1000,color="#1d4ed8",lw=2)
ax.axhline(mean/1000,color="#64748b",ls="--",lw=1,label=f"Mean across cutoffs: {mean/1000:.3f} × 10³")
for target,offset in [(40,(12,10)),(64,(-10,12)),(100,(-10,12)),(128,(-54,-27))]:
    index=np.argmin(abs(k-target))
    ax.scatter([k[index]],[transfer[index]/1000],s=30,color="#1d4ed8",zorder=3)
    ax.annotate(f"{transfer[index]:,.0f}",(k[index],transfer[index]/1000),
                xytext=offset,textcoords="offset points",fontsize=9)
ax.set(xlim=(38,130),ylim=(8.9,10.25),xlabel="Cutoff K",
       ylabel=r"Transfer $J_2(K)$  ($\times 10^3$ energy / time)",
       title=f"Zoom: K = 40–128, deviations ≤ {100*variation:.1f}%")
ax.grid(axis="y",alpha=.18)
ax.legend(loc="lower left",fontsize=9)
fig.text(.08,.095,r"Budget:  $\overline{J_2(K)} \simeq \Delta H_2^{>K}/\Delta t + \overline{D_2^{>K}} - I_2^{>K}$",
         fontsize=12)
fig.text(.08,.04,"J₂(0) can be nonzero because H₂ exchanges energy with H₄. This curve is distinct from the code's energy_flux column.",
         fontsize=9,color="#444444")
fig.text(.08,.005,"A flat segment in this budget estimate does not establish a plateau in the full-Hamiltonian flux or a stationary cascade.",
         fontsize=9,color="#444444")
for suffix in ("png","pdf"):
    fig.savefig(directory / f"flux_plateau_N1024.{suffix}",dpi=180)
print(f"Mean across K=40..128: {mean:.6f}; maximum deviation: {variation:.2%}")
