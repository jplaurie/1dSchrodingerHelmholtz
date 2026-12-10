#!/usr/bin/env python3
"""Check sampled averages against every-step output and across uneven restarts."""

from __future__ import annotations

import argparse
import csv
import math
import struct
import tempfile
from pathlib import Path

from solver_test_utils import run, write_initial, write_parameters


QUANTITIES = {
    "spectra.csv": (("wave_action_spectrum", "wave_action_spectrum_average", 0),),
    "fluxes.csv": (
        ("wave_action_flux", "wave_action_flux_average", 1),
        ("energy_flux", "energy_flux_average", 2),
    ),
}


def checkpoint_statistics(path: Path) -> tuple[int, tuple[tuple[float, ...], ...], int]:
    payload = path.read_bytes()
    version, size = struct.unpack_from("=QQ", payload, 8)
    if version != 3:
        raise AssertionError("expected checkpoint format 3")
    offset = 56
    for _ in range(2):
        length = struct.unpack_from("=Q", payload, offset)[0]
        offset += 8 + length
    offset += size * 16
    count = struct.unpack_from("=Q", payload, offset)[0]
    offset += 8
    sums = []
    for _ in range(3):
        values = struct.unpack_from(f"={size // 2 if count else 0}d", payload, offset)
        sums.append(values)
        offset += len(values) * 8
    steps = struct.unpack_from("=Q", payload, offset)[0]
    if offset + 8 != len(payload):
        raise AssertionError("unexpected checkpoint extension")
    return count, tuple(sums), steps


def rows_by_step(path: Path) -> dict[int, list[dict[str, str]]]:
    result: dict[int, list[dict[str, str]]] = {}
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            step = round(float(row["time"]) / 0.0001)
            result.setdefault(step, []).append(row)
    return result


def check_averages(
    output: Path, reference: Path, initial_sums: tuple[tuple[float, ...], ...], interval: int
) -> None:
    for name, quantities in QUANTITIES.items():
        reference_rows = rows_by_step(reference / name)
        for step, rows in rows_by_step(output / name).items():
            if len(rows) != 16:
                raise AssertionError(f"incomplete {name} output at step {step}")
            sample_steps = range(interval, step + 1, interval)
            for instant, average, quantity in quantities:
                for bin_index, row in enumerate(rows):
                    # The initial sample plus uniformly spaced completed steps.
                    total = initial_sums[quantity][bin_index]
                    for sample_step in sample_steps:
                        total += float(reference_rows[sample_step][bin_index][instant])
                    expected = total / (1 + step // interval)
                    actual = float(row[average])
                    if not math.isclose(actual, expected, rel_tol=2e-13, abs_tol=1e-24):
                        raise AssertionError(
                            f"{average} at step {step}, bin {bin_index}: {actual} != {expected}"
                        )
                    if row[instant] != reference_rows[step][bin_index][instant]:
                        raise AssertionError(f"sampling changed instantaneous {instant}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--executable", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="sh1d-sampling-") as temporary:
        root = Path(temporary)
        initial = root / "initial.dat"
        write_initial(initial, 32)

        def simulate(name: str, steps: int, output_interval: int, interval: int) -> tuple[Path, Path]:
            parameters = root / f"{name}.params"
            data, output = root / f"{name}-data", root / f"{name}-output"
            write_parameters(parameters, initial, data, output, steps, output_interval=output_interval)
            with parameters.open("a", encoding="utf-8") as handle:
                handle.write(f"diagnosticSampleIntervalSteps {interval}\n")
            run(args.executable, parameters)
            return data, output

        reference_data, reference_output = simulate("reference", 23, 1, 0)
        data, output = simulate("sampled", 23, 7, 3)
        initial_count, initial_sums, initial_steps = checkpoint_statistics(
            data / "checkpoint_00000000.bin"
        )
        if (initial_count, initial_steps) != (1, 0):
            raise AssertionError("initial diagnostic sample was not checkpointed")
        if list(rows_by_step(output / "diagnostics.csv")) != [7, 14, 21, 23]:
            raise AssertionError("sampling changed the output cadence")
        if len(list(data.glob("wavefunction_*.dat"))) != 5:
            raise AssertionError("sampling wrote additional snapshots")
        check_averages(output, reference_output, initial_sums, 3)
        statistics = checkpoint_statistics(data / "checkpoint_00000004.bin")
        if (statistics[0], statistics[2]) != (8, 23):
            raise AssertionError("output or final step added an off-cadence sample")
        if (data / "wavefunction_00000004.dat").read_bytes() != (
            reference_data / "wavefunction_00000023.dat"
        ).read_bytes():
            raise AssertionError("diagnostic sampling changed the stochastic trajectory")
        resolved = (output / "resolved_parameters.txt").read_text(encoding="utf-8")
        if "diagnosticSampleIntervalSteps 3\n" not in resolved:
            raise AssertionError("sampling interval was not recorded")

        # Stop between samples and between ordinary outputs; restart must retain phase.
        simulate("split", 8, 7, 3)
        split_data, split_output = simulate("split", 15, 7, 3)
        if checkpoint_statistics(split_data / "checkpoint_00000005.bin") != statistics:
            raise AssertionError("restart changed sample count, sums, or cadence")
        check_averages(split_output, reference_output, initial_sums, 3)

        # Output more often than sampling, including a run shorter than one interval.
        for interval in (1, 3, 100):
            other_data, other_output = simulate(f"output5-sample{interval}", 23, 5, interval)
            check_averages(other_output, reference_output, initial_sums, interval)
            other_statistics = checkpoint_statistics(other_data / "checkpoint_00000005.bin")
            if interval == 3 and other_statistics != statistics:
                raise AssertionError("output frequency changed running averages")

    print("diagnostic sampling tests passed")


if __name__ == "__main__":
    main()
