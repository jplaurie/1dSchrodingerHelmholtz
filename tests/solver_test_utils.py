"""Shared solver invocation and input fixtures for end-to-end tests."""

from __future__ import annotations

import math
import subprocess
from pathlib import Path


def write_initial(path: Path, count: int) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for index in range(count):
            x = 2.0 * math.pi * index / count
            phase_1 = complex(math.cos(x), math.sin(x))
            phase_2 = complex(math.cos(-2.0 * x), math.sin(-2.0 * x))
            phase_3 = complex(math.cos(3.0 * x), math.sin(3.0 * x))
            value = 0.08 * (phase_1 + 0.7 * phase_2 + 0.45 * phase_3)
            handle.write(f"{x:.17g} {value.real:.17g} {value.imag:.17g}\n")


def write_parameters(
    path: Path,
    initial: Path,
    data: Path,
    output: Path,
    steps: int,
    integrator: str = "etd4",
    model: str = "schrodingerHelmholtz",
    forcing_enabled: bool = True,
    forcing_profile: str = "annulus",
    helmholtz_parameter: float = 1.0,
    output_interval: int = 10,
) -> None:
    # Keep FFT plans fixed across invocations that compare exact trajectories.
    path.write_text(
        f"""gridPoints 32
domainLength {2.0 * math.pi:.17g}
timeStep 0.0001
numberOfSteps {steps}
outputIntervalSteps {output_interval}
model {model}
integrator {integrator}
dispersionCoefficient -0.5
nonlinearityCoefficient -1
chemicalPotential 0
helmholtzParameter {helmholtz_parameter:.17g}
hyperviscosity 0
hyperviscosityOrder 2
hypoviscosity 0
hypoviscosityOrder -2
forcingEnabled {str(forcing_enabled).lower()}
forcingProfile {forcing_profile}
forcingWavenumber 4
forcingWidth 1
forcingAmplitude 0.01
forcingShapeOrder 4
forcingLogWidth 0.2
targetWaveActionInjectionRate 0
randomSeed 1234
writeModeDiagnostics true
threadCount 1
fftwPlanning estimate
overwriteOutput false
initialConditionFile {initial}
dataDirectory {data}
outputDirectory {output}
""",
        encoding="utf-8",
    )


def run(*command: Path | str) -> None:
    result = subprocess.run(command, text=True, capture_output=True, check=False)
    if result.returncode:
        raise RuntimeError(
            f"command failed: {' '.join(map(str, command))}\n"
            f"{result.stdout}\n{result.stderr}"
        )


def require_run_failure(executable: Path, parameters: Path) -> str:
    result = subprocess.run(
        [str(executable), str(parameters)],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.returncode == 0:
        raise AssertionError(f"invalid run unexpectedly succeeded: {parameters}")
    return result.stderr
