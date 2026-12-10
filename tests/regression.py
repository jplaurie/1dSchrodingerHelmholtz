#!/usr/bin/env python3
"""End-to-end output and restart regression test for the CPU solver."""

from __future__ import annotations

import argparse
import csv
import math
import struct
import tempfile
from pathlib import Path

from solver_test_utils import require_run_failure, run, write_initial, write_parameters


def read_wavefunction(path: Path) -> list[complex]:
    values: list[complex] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            _, real, imaginary = line.split()
            values.append(complex(float(real), float(imaginary)))
    return values


def reject_malformed_initial(executable: Path, root: Path) -> None:
    malformed_initial = root / "malformed-initial.dat"
    malformed_initial.write_text("0 1 0 trailing-text\n", encoding="utf-8")
    malformed_parameters = root / "malformed-initial.params"
    write_parameters(
        malformed_parameters,
        malformed_initial,
        root / "malformed-data",
        root / "malformed-output",
        1,
        forcing_enabled=False,
        output_interval=1,
    )
    require_run_failure(executable, malformed_parameters)


def check_restart(executable: Path, root: Path, initial: Path) -> None:
    split_parameters = root / "split.params"
    split_data, split_output = root / "split-data", root / "split-output"
    write_parameters(split_parameters, initial, split_data, split_output, 20)
    run(executable, split_parameters)
    csv_inodes = {name: (split_output / name).stat().st_ino
                  for name in ("diagnostics.csv", "spectra.csv", "fluxes.csv", "modes.csv")}
    run(executable, split_parameters)
    for name, inode in csv_inodes.items():
        if (split_output / name).stat().st_ino != inode:
            raise AssertionError(f"clean restart unnecessarily rewrote {name}")

    full_parameters = root / "full.params"
    full_data, full_output = root / "full-data", root / "full-output"
    write_parameters(full_parameters, initial, full_data, full_output, 40)
    run(executable, full_parameters)

    split = read_wavefunction(split_data / "wavefunction_00000004.dat")
    full = read_wavefunction(full_data / "wavefunction_00000004.dat")
    if len(split) != 32 or len(full) != 32:
        raise AssertionError("unexpected wavefunction length")
    error = max(abs(a - b) for a, b in zip(split, full, strict=True))
    if error > 2.0e-12:
        raise AssertionError(f"split restart differs from full run: {error}")
    for name in ("spectra.csv", "fluxes.csv"):
        if (split_output / name).read_bytes() != (full_output / name).read_bytes():
            raise AssertionError(f"split restart changed running statistics in {name}")

    with (split_output / "diagnostics.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if [int(row["frame"]) for row in rows] != [1, 2, 3, 4]:
        raise AssertionError("diagnostics did not append cleanly across restart")
    for name in (
        "spectra.csv",
        "fluxes.csv",
        "modes.csv",
        "forcing_summary.csv",
        "forcing_spectrum.csv",
        "resolved_parameters.txt",
    ):
        if not (split_output / name).is_file():
            raise AssertionError(f"missing output file: {name}")
    if len(list((split_output / "segments").iterdir())) != 2:
        raise AssertionError("restart did not create a second segment record")


def reject_corrupt_checkpoint(executable: Path, root: Path, initial: Path) -> None:
    corrupt_parameters = root / "corrupt-checkpoint.params"
    corrupt_data = root / "corrupt-checkpoint-data"
    corrupt_output = root / "corrupt-checkpoint-output"
    write_parameters(
        corrupt_parameters,
        initial,
        corrupt_data,
        corrupt_output,
        10,
    )
    run(executable, corrupt_parameters)
    checkpoint = corrupt_data / "checkpoint_00000001.bin"
    payload = checkpoint.read_bytes()
    for version in (1, 2):
        checkpoint.write_bytes(payload[:8] + struct.pack("=Q", version) + payload[16:])
        if "unsupported checkpoint version" not in require_run_failure(executable, corrupt_parameters):
            raise AssertionError(f"checkpoint version {version} was not rejected at the header")
    checkpoint.write_bytes(payload)
    with checkpoint.open("ab") as handle:
        handle.write(b"unexpected trailing data")
    require_run_failure(executable, corrupt_parameters)
    # Reject a truncated statistics tail as well as trailing bytes.
    checkpoint.write_bytes(payload[:-8])
    require_run_failure(executable, corrupt_parameters)


def reject_bad_csv_header(executable: Path, root: Path, initial: Path) -> None:
    header_parameters = root / "bad-header.params"
    header_data = root / "bad-header-data"
    header_output = root / "bad-header-output"
    write_parameters(
        header_parameters,
        initial,
        header_data,
        header_output,
        10,
    )
    run(executable, header_parameters)
    diagnostics_path = header_output / "diagnostics.csv"
    diagnostics_text = diagnostics_path.read_text(encoding="utf-8")
    diagnostics_path.write_text(
        diagnostics_text.replace("time,frame,", "bad,header,", 1),
        encoding="utf-8",
    )
    require_run_failure(executable, header_parameters)


def check_integrators(executable: Path, root: Path, initial: Path) -> None:
    for method, model in (
        ("etd2", "nonlinearSchrodinger"),
        ("rk2", "longWave"),
    ):
        parameters = root / f"{method}.params"
        data, output = root / f"{method}-data", root / f"{method}-output"
        write_parameters(
            parameters,
            initial,
            data,
            output,
            10,
            integrator=method,
            model=model,
        )
        run(executable, parameters)
        if not (data / "wavefunction_00000001.dat").is_file():
            raise AssertionError(f"{method} did not write its final frame")


def check_forcing_profiles(executable: Path, root: Path, initial: Path) -> None:
    lognormal_parameters = root / "lognormal.params"
    lognormal_data = root / "lognormal-data"
    lognormal_output = root / "lognormal-output"
    write_parameters(
        lognormal_parameters,
        initial,
        lognormal_data,
        lognormal_output,
        10,
        forcing_profile="logNormal",
    )
    run(executable, lognormal_parameters)
    with (lognormal_output / "forcing_spectrum.csv").open(
        encoding="utf-8"
    ) as handle:
        forcing_rows = list(csv.DictReader(handle))
    forcing_by_mode = {
        int(row["mode"]): float(row["amplitude"]) for row in forcing_rows
    }
    expected_mode_2 = 0.01 * math.exp(
        -0.5 * (math.log(2.0 / 4.0) / 0.2) ** 2
    )
    if not math.isclose(forcing_by_mode[4], 0.01, rel_tol=1.0e-13):
        raise AssertionError("log-normal forcing does not peak at k_f")
    if not math.isclose(
        forcing_by_mode[2], expected_mode_2, rel_tol=1.0e-13
    ):
        raise AssertionError("log-normal forcing envelope is incorrect")
    resolved = (lognormal_output / "resolved_parameters.txt").read_text(
        encoding="utf-8"
    )
    resolved_parameters = dict(
        line.split(maxsplit=1) for line in resolved.splitlines() if line
    )
    profile_recorded = resolved_parameters.get("forcingProfile") == "logNormal"
    width_recorded = math.isclose(
        float(resolved_parameters.get("forcingLogWidth", "nan")), 0.2
    )
    if not profile_recorded or not width_recorded:
        raise AssertionError("resolved log-normal parameters were not recorded")

    for profile in ("gaussian", "exponential", "singleMode"):
        parameters = root / f"forcing-{profile}.params"
        data = root / f"forcing-{profile}-data"
        output = root / f"forcing-{profile}-output"
        write_parameters(
            parameters,
            initial,
            data,
            output,
            10,
            forcing_profile=profile,
        )
        run(executable, parameters)
        if not (data / "wavefunction_00000001.dat").is_file():
            raise AssertionError(f"{profile} forcing did not finish")


def check_forcing_support(executable: Path, root: Path, initial: Path) -> None:
    invalid_forcing = root / "nyquist-forcing.params"
    write_parameters(invalid_forcing, initial, root / "nyquist-data", root / "nyquist-output", 1)
    invalid_forcing.write_text(invalid_forcing.read_text().replace("forcingWavenumber 4", "forcingWavenumber 16")
                              .replace("forcingWidth 1", "forcingWidth 0.1"))
    require_run_failure(executable, invalid_forcing)
    normalized = root / "normalized.params"
    write_parameters(normalized, initial, root / "normalized-data", root / "normalized-output", 1,
                     forcing_profile="gaussian")
    normalized.write_text(normalized.read_text().replace("forcingWavenumber 4", "forcingWavenumber 14")
                          .replace("forcingWidth 1", "forcingWidth 4")
                          .replace("targetWaveActionInjectionRate 0", "targetWaveActionInjectionRate 1"))
    run(executable, normalized)
    with (root / "normalized-output/forcing_spectrum.csv").open() as handle:
        forcing = list(csv.DictReader(handle))
    amplitudes = {int(row["mode"]): float(row["amplitude"]) for row in forcing}
    if amplitudes[-16] != 0 or amplitudes[0] != 0:
        raise AssertionError("forcing contains a forbidden mode")
    if not math.isclose(sum(a*a for a in amplitudes.values()), 1, rel_tol=2.e-14):
        raise AssertionError("admissible forcing was not normalized to its target")


def check_conservation(executable: Path, root: Path, initial: Path) -> None:
    for model in (
        "schrodingerHelmholtz",
        "longWave",
        "nonlinearSchrodinger",
    ):
        parameters = root / f"conservation-{model}.params"
        data = root / f"conservation-{model}-data"
        output = root / f"conservation-{model}-output"
        write_parameters(
            parameters,
            initial,
            data,
            output,
            2000,
            model=model,
            forcing_enabled=False,
            helmholtz_parameter=0.02,
            output_interval=100,
        )
        run(executable, parameters)
        with (output / "diagnostics.csv").open(encoding="utf-8") as handle:
            diagnostics = list(csv.DictReader(handle))
        if len(diagnostics) != 20:
            raise AssertionError(f"{model} conservation run lost output frames")
        with (output / "fluxes.csv").open(encoding="utf-8") as handle:
            fluxes = list(csv.DictReader(handle))
        terminal_fluxes = fluxes[15::16]
        if len(terminal_fluxes) != len(diagnostics):
            raise AssertionError(f"{model} flux output has incomplete frames")
        for quantity in ("wave_action_flux", "energy_flux"):
            closure_error = max(
                abs(float(row[quantity])) for row in terminal_fluxes
            )
            if closure_error > 1.0e-10:
                raise AssertionError(
                    f"{model} {quantity} does not close: {closure_error:.3e}"
                )
        for quantity in ("wave_action", "total_energy"):
            values = [float(row[quantity]) for row in diagnostics]
            scale = max(abs(values[0]), 1.0e-14)
            relative_drift = max(abs(value - values[0]) for value in values) / scale
            print(f"{model} {quantity} maximum relative drift: {relative_drift:.3e}")
            if relative_drift > 2.0e-8:
                raise AssertionError(
                    f"{model} {quantity} relative drift is {relative_drift:.3e}"
                )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--executable", type=Path, required=True)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="sh1d-regression-") as temporary:
        root = Path(temporary)
        initial = root / "initial.dat"
        write_initial(initial, 32)

        reject_malformed_initial(args.executable, root)
        check_restart(args.executable, root, initial)
        reject_corrupt_checkpoint(args.executable, root, initial)
        reject_bad_csv_header(args.executable, root, initial)
        check_integrators(args.executable, root, initial)
        check_forcing_profiles(args.executable, root, initial)
        check_forcing_support(args.executable, root, initial)
        check_conservation(args.executable, root, initial)
    print("regression tests passed")


if __name__ == "__main__":
    main()
