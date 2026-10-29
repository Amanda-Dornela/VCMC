    #!/usr/bin/env python3
"""Generate a complete harmonic thermal ensemble from VASP normal modes."""

from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

HBAR = 1.054571817e-34
BOLTZMANN = 1.380649e-23
LIGHT_SPEED_CM_S = 2.99792458e10
AMU_ANGSTROM_SQUARED = 1.66053906660e-47


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate geometries by sampling every positive non-acoustic "
            "normal mode from the finite-temperature harmonic distribution."
        )
    )
    parser.add_argument("--poscar", default="POSCAR")
    parser.add_argument("--outcar", default="OUTCAR")
    parser.add_argument("--output-directory", default="GeomInit")
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--temperature", type=float, default=300.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--maximum-vibrational-state", type=int, default=100)
    parser.add_argument("--boltzmann-tail-tolerance", type=float, default=1.0e-6)
    parser.add_argument("--normal-coordinate-sigma-cutoff", type=float, default=6.0)
    parser.add_argument("--maximum-rejection-attempts", type=int, default=100_000)
    parser.add_argument(
        "--plotted-vibrational-states",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3],
        help="Vibrational states shown in the harmonic-sampling diagnostics.",
    )
    parser.add_argument("--animation-frame-interval-ms", type=int, default=80)
    parser.add_argument("--animation-embed-limit-mb", type=float, default=200.0)
    parser.add_argument(
        "--skip-diagnostics",
        action="store_true",
        help="Do not create the HTML, PNG, and PDF sampling diagnostics.",
    )
    parser.add_argument(
        "--debug-file",
        default="DEBUG.txt",
        help="Sampling log file. Pass an empty value to disable it.",
    )
    return parser.parse_args()


def load_dependencies() -> None:
    global np, plt, FuncAnimation, read, write
    global eval_hermite, gammaln, hermite, tqdm
    try:
        import matplotlib.pyplot as plt
        import numpy as np
        from matplotlib.animation import FuncAnimation
        from ase.io import read, write
        from scipy.special import eval_hermite, gammaln, hermite
        from tqdm import tqdm
    except ImportError as error:
        raise RuntimeError(
            "A required package is missing. Run "
            "'python3 -m pip install -r requirements.txt'."
        ) from error


class DebugLog:
    def __init__(self, path: str):
        self.path = Path(path) if path else None
        if self.path is not None:
            self.path.write_text(
                "VCMC harmonic thermal sampling log\n", encoding="utf-8"
            )

    def write(self, message: str) -> None:
        if self.path is None:
            return
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(message.rstrip() + "\n")


def read_structure(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Equilibrium structure not found: '{path}'.")
    structure = read(path, format="vasp")
    # Preserve explicit VASP 5 species blocks, including repeated symbols.
    header = path.read_text(encoding="utf-8").splitlines()
    symbols = header[5].split()
    try:
        counts = [int(value) for value in symbols]
    except ValueError:
        counts = [int(value) for value in header[6].split("!")[0].split()]
        if len(symbols) != len(counts):
            raise ValueError("POSCAR species and count blocks do not match.")
        blocks = list(zip(symbols, counts))
        expanded_symbols = [symbol for symbol, count in blocks for _ in range(count)]
        if expanded_symbols != structure.get_chemical_symbols():
            raise ValueError("POSCAR species blocks do not match the atom order.")
        structure.info["vasp_symbol_count"] = blocks
    if len(structure) == 0:
        raise ValueError(f"No atoms were found in '{path}'.")
    if abs(float(np.linalg.det(structure.cell.array))) < 1.0e-12:
        raise ValueError(f"The cell in '{path}' is singular.")
    structure.set_pbc(True)
    return structure


def read_vasp_modes(path: Path, number_of_atoms: int):
    """Read the last dynamical-matrix block and return omega in rad/s."""
    if not path.is_file():
        raise FileNotFoundError(f"Vibrational OUTCAR not found: '{path}'.")
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    headers = [
        index
        for index, line in enumerate(lines)
        if "Eigenvectors and eigenvalues of the dynamical matrix" in line
    ]
    if not headers:
        raise ValueError("No dynamical-matrix eigenvector block was found.")

    frequencies = []
    vectors = []
    for index in range(headers[-1] + 1, len(lines)):
        line = lines[index]
        if "cm-1" not in line:
            continue
        match = re.search(r"([-+]?\d*\.?\d+(?:[Ee][-+]?\d+)?)\s+cm-1", line)
        if match is None:
            continue
        wavenumber = abs(float(match.group(1)))
        omega = 2.0 * math.pi * LIGHT_SPEED_CM_S * wavenumber
        if "f/i" in line:
            omega = -omega

        displacement = []
        for atom_offset in range(number_of_atoms):
            row_index = index + 2 + atom_offset
            if row_index >= len(lines):
                raise ValueError("The final eigenvector block is incomplete.")
            fields = lines[row_index].split()
            if len(fields) < 6:
                raise ValueError(
                    f"Malformed eigenvector row near OUTCAR line {row_index + 1}."
                )
            displacement.append([float(value) for value in fields[3:6]])
        frequencies.append(omega)
        vectors.append(displacement)
        if len(frequencies) == 3 * number_of_atoms:
            break

    expected = 3 * number_of_atoms
    if len(frequencies) != expected:
        raise ValueError(
            f"Expected {expected} modes, but read {len(frequencies)} from OUTCAR."
        )
    return np.asarray(vectors, dtype=float), np.asarray(frequencies, dtype=float)


def vibrational_state_distribution(
    temperature: float,
    omega: float,
    maximum_state: int,
    tail_tolerance: float,
):
    """Return retained Boltzmann levels and normalized probabilities."""
    if temperature < 0.0:
        raise ValueError("Temperature cannot be negative.")
    if omega <= 0.0:
        raise ValueError("A sampled harmonic mode must have positive omega.")
    if maximum_state < 0:
        raise ValueError("The maximum vibrational state cannot be negative.")
    if not 0.0 < tail_tolerance < 1.0:
        raise ValueError("Boltzmann tail tolerance must lie between 0 and 1.")
    if temperature == 0.0:
        return np.array([0], dtype=int), np.array([1.0], dtype=float)

    q = float(np.exp(-HBAR * omega / (BOLTZMANN * temperature)))
    retained_maximum = 0 if q == 0.0 else max(
        0, int(np.ceil(np.log(tail_tolerance) / np.log(q)) - 1)
    )


    states = np.arange(retained_maximum + 1, dtype=int)
    probabilities = (1.0 - q) * q**states
    probabilities /= probabilities.sum()
    return states, probabilities


def harmonic_wavefunction(coordinate, state: int, omega: float):
    alpha = omega * AMU_ANGSTROM_SQUARED / HBAR
    chi = np.sqrt(alpha) * np.asarray(coordinate)
    log_norm = 0.25 * np.log(alpha / np.pi)
    log_norm -= 0.5 * (state * np.log(2.0) + gammaln(state + 1.0))
    return np.exp(log_norm) * eval_hermite(state, chi) * np.exp(-0.5 * chi**2)


def dimensionless_harmonic_probability(chi, state: int):
    """Return the universal dimensionless density |phi_v(chi)|^2."""
    chi = np.asarray(chi)
    log_norm = -0.5 * (
        state * np.log(2.0)
        + gammaln(state + 1.0)
        + 0.5 * np.log(np.pi)
    )
    phi = np.exp(log_norm) * eval_hermite(state, chi) * np.exp(-0.5 * chi**2)
    return np.abs(phi) ** 2


def harmonic_probability_maximum(state: int, omega: float, coordinate_limit: float):
    """Find the density maximum using bracketed, normalized recurrences.

    The zeros of H_v bracket the stationary points of the wavefunction.
    No monomial polynomial coefficients or companion-matrix roots are used.
    """
    from scipy.optimize import brentq
    from scipy.special import roots_hermite

    if state < 0 or int(state) != state:
        raise ValueError("The vibrational state must be a nonnegative integer.")
    if not np.isfinite(omega) or omega <= 0.0:
        raise ValueError("The oscillator frequency must be positive and finite.")
    if not np.isfinite(coordinate_limit) or coordinate_limit <= 0.0:
        raise ValueError("The coordinate limit must be positive and finite.")
    state = int(state)
    alpha = omega * AMU_ANGSTROM_SQUARED / HBAR
    chi_limit = float(np.sqrt(alpha) * coordinate_limit)

    def recurrence(x):
        # H_k(x)/sqrt(2**k k!), with common rescaling to avoid overflow.
        previous, current = 0.0, 1.0
        log_scale = 0.0
        for k in range(1, state + 1):
            following = (
                np.sqrt(2.0 / k) * x * current
                - np.sqrt((k - 1.0) / k) * previous
            )
            previous, current = current, following
            scale = max(abs(previous), abs(current))
            if scale > 1.0e100:
                previous /= scale
                current /= scale
                log_scale += np.log(scale)
        return previous, current, log_scale

    def stationary(x):
        previous, current, _ = recurrence(x)
        return np.sqrt(2.0 * state) * previous - x * current

    def density(x):
        _, current, log_scale = recurrence(x)
        if current == 0.0:
            return 0.0
        log_density = (
            2.0 * (np.log(abs(current)) + log_scale)
            - x * x - 0.5 * np.log(np.pi)
        )
        return float(np.exp(log_density))

    candidates = [-chi_limit, chi_limit]
    if state == 0:
        candidates.append(0.0)
    else:
        # All stationary points lie within the classical turning points.
        turning_point = float(np.sqrt(2.0 * state + 1.0))
        zeros, _ = roots_hermite(state)
        brackets = np.concatenate(([-turning_point], zeros, [turning_point]))
        for left, right in zip(brackets[:-1], brackets[1:]):
            left = max(float(left), -chi_limit)
            right = min(float(right), chi_limit)
            if left > right:
                continue
            f_left, f_right = stationary(left), stationary(right)
            if f_left == 0.0:
                candidates.append(left)
            elif f_right == 0.0:
                candidates.append(right)
            elif np.signbit(f_left) != np.signbit(f_right):
                candidates.append(brentq(stationary, left, right, xtol=1.0e-13))

    maximum = np.sqrt(alpha) * max(density(x) for x in candidates)
    if not np.isfinite(maximum) or maximum <= 0.0:
        raise RuntimeError("Could not determine the oscillator-density maximum.")
    # Round upward slightly so numerical roundoff cannot lower the envelope.
    return float(maximum * (1.0 + 1.0e-10))


def sample_normal_coordinate(
    state: int,
    omega: float,
    rng,
    sigma_cutoff: float,
    maximum_attempts: int,
):
    alpha = omega * AMU_ANGSTROM_SQUARED / HBAR
    sigma = np.sqrt((state + 0.5) / alpha)
    coordinate_limit = sigma_cutoff * sigma
    probability_maximum = harmonic_probability_maximum(
        state, omega, coordinate_limit
    )
    trials = []
    for attempt in range(1, maximum_attempts + 1):
        coordinate = float(rng.uniform(-coordinate_limit, coordinate_limit))
        probability = float(
            np.abs(harmonic_wavefunction(coordinate, state, omega)) ** 2
        )
        random_height = float(rng.uniform(0.0, probability_maximum))
        sqrt_alpha = np.sqrt(alpha)
        accepted = random_height <= probability
        trials.append({
            "Q": coordinate,
            "p_Q": probability,
            "random_height": random_height,
            "chi": sqrt_alpha * coordinate,
            "dimensionless_p_Q": probability / sqrt_alpha,
            "dimensionless_random_height": random_height / sqrt_alpha,
            "accepted": accepted,
        })
        if accepted:
            return coordinate, attempt - 1, trials
    raise RuntimeError(
        f"No coordinate was accepted after {maximum_attempts} attempts "
        f"for state {state}."
    )


def create_sampling_diagnostics(
    sampling_records,
    number_of_samples: int,
    plotted_states,
    frame_interval_ms: int,
    embed_limit_mb: float,
    log: DebugLog,
) -> list[Path]:
    """Create the accumulating HTML animation and final PNG/PDF figure."""
    plotted_states = tuple(dict.fromkeys(int(state) for state in plotted_states))
    if not plotted_states:
        raise ValueError("At least one plotted vibrational state is required.")
    if len(plotted_states) > 12:
        raise ValueError("At most 12 vibrational states may be plotted.")
    if any(state < 0 for state in plotted_states):
        raise ValueError("Plotted vibrational states cannot be negative.")
    if frame_interval_ms < 1:
        raise ValueError("Animation frame interval must be positive.")
    if embed_limit_mb <= 0.0:
        raise ValueError("Animation embed limit must be positive.")

    animation_events = []
    omitted_state_counts = {}
    plotted_state_set = set(plotted_states)
    for record in sampling_records:
        state = record["ivib"]
        if state in plotted_state_set:
            for trial in record["trials"]:
                animation_events.append({
                    "sample": record["sample"],
                    "mode": record["mode"],
                    "ivib": state,
                    "trial": trial,
                })
        else:
            omitted_state_counts[state] = (
                omitted_state_counts.get(state, 0) + len(record["trials"])
            )

    all_chi = [event["trial"]["chi"] for event in animation_events]
    chi_limit = max(4.5, 1.05 * max(map(abs, all_chi))) if all_chi else 4.5
    chi_grid = np.linspace(-chi_limit, chi_limit, 2400)

    number_of_columns = 2 if len(plotted_states) > 1 else 1
    number_of_rows = int(np.ceil(len(plotted_states) / number_of_columns))
    figure, axes = plt.subplots(
        number_of_rows,
        number_of_columns,
        figsize=(11.0, 4.45 * number_of_rows),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    flat_axes = axes.ravel()
    for unused_axis in flat_axes[len(plotted_states):]:
        unused_axis.set_visible(False)

    accepted_artists = {}
    rejected_artists = {}
    accepted_points = {state: [] for state in plotted_states}
    rejected_points = {state: [] for state in plotted_states}

    for axis, state in zip(flat_axes, plotted_states):
        density = dimensionless_harmonic_probability(chi_grid, state)
        axis.plot(chi_grid, density, color="black", linewidth=2.4)
        axis.fill_between(chi_grid, density, color="#4C78A8", alpha=0.28)
        accepted_artists[state] = axis.scatter(
            [], [], s=24, color="#169B62", edgecolor="black",
            linewidth=0.35, alpha=0.75, zorder=4, label="Accepted",
        )
        rejected_artists[state] = axis.scatter(
            [], [], s=24, color="#D62728", edgecolor="black",
            linewidth=0.35, alpha=0.75, zorder=4, label="Rejected",
        )
        axis.set_xlim(-chi_limit, chi_limit)
        axis.set_ylim(0.0, 0.61)
        axis.set_xlabel(r"Dimensionless coordinate $\chi$")
        axis.set_ylabel(r"Dimensionless height $r_2/\sqrt{\alpha}$")
        axis.grid(alpha=0.18)
        axis.legend(fontsize=8)

    figure_title = figure.suptitle(
        "Accumulated sampling — geometry 0/"
        f"{number_of_samples} — plotted trials 0/{len(animation_events)}"
    )

    def point_array(points):
        if not points:
            return np.empty((0, 2))
        return np.asarray(points, dtype=float).reshape(-1, 2)

    def update_animation(frame_index):
        current_sample = frame_index + 1
        while (
            update_animation.next_event < len(animation_events)
            and animation_events[update_animation.next_event]["sample"]
            <= current_sample
        ):
            event = animation_events[update_animation.next_event]
            state = event["ivib"]
            trial = event["trial"]
            point = (trial["chi"], trial["dimensionless_random_height"])
            target = (
                accepted_points[state]
                if trial["accepted"]
                else rejected_points[state]
            )
            target.append(point)
            update_animation.next_event += 1

        artists = []
        for axis, state in zip(flat_axes, plotted_states):
            accepted_artists[state].set_offsets(point_array(accepted_points[state]))
            rejected_artists[state].set_offsets(point_array(rejected_points[state]))
            accepted_count = len(accepted_points[state])
            rejected_count = len(rejected_points[state])
            axis.set_title(
                f"v={state} — accepted={accepted_count}, rejected={rejected_count}"
            )
            artists.extend([accepted_artists[state], rejected_artists[state]])
        figure_title.set_text(
            f"Accumulated sampling — geometry {current_sample}/"
            f"{number_of_samples} — plotted trials "
            f"{update_animation.next_event}/{len(animation_events)}"
        )
        return artists + [figure_title]

    update_animation.next_event = 0
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.95), pad=1.3)
    animation = FuncAnimation(
        figure,
        update_animation,
        frames=number_of_samples,
        interval=frame_interval_ms,
        repeat=False,
        blit=False,
    )
    with plt.rc_context({"animation.embed_limit": embed_limit_mb}):
        animation_html = animation.to_jshtml(
            fps=max(1, round(1000 / frame_interval_ms)),
            default_mode="once",
        )

    output_stem = f"harmonic_sampling_{number_of_samples}_geometries"
    html_path = Path(f"{output_stem}.html")
    png_path = Path(f"{output_stem}.png")
    pdf_path = Path(f"{output_stem}.pdf")
    html_path.write_text(animation_html, encoding="utf-8")

    update_animation(number_of_samples - 1)
    figure.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    figure.savefig(pdf_path, bbox_inches="tight")
    plt.close(figure)

    for state in plotted_states:
        accepted_count = len(accepted_points[state])
        rejected_count = len(rejected_points[state])
        log.write(
            f"diagnostic_state={state} trials={accepted_count + rejected_count} "
            f"accepted={accepted_count} rejected={rejected_count}"
        )
    log.write(f"diagnostic_omitted_states={omitted_state_counts}")
    log.write(
        f"diagnostic_frames={number_of_samples} "
        f"plotted_events={len(animation_events)} chi_limit={chi_limit:.10e}"
    )
    return [html_path, png_path, pdf_path]


def ensure_output_is_safe(output_directory: Path) -> None:
    if not output_directory.exists():
        output_directory.mkdir(parents=True)
        return
    existing = [
        child
        for child in output_directory.iterdir()
        if child.is_dir() and re.fullmatch(r"Geom\d+", child.name)
    ]
    if existing:
        raise FileExistsError(
            f"'{output_directory}' already contains Geom directories. "
            "Move or remove them before generating a new ensemble."
        )


def save_poscar(structure, positions, path: Path) -> None:
    displaced = structure.copy()
    displaced.set_positions(positions)
    path.parent.mkdir(parents=True, exist_ok=True)
    write(
        path, displaced, format="vasp", direct=False, sort=False, vasp5=True,
        symbol_count=structure.info.get("vasp_symbol_count"),
    )


def run(arguments: argparse.Namespace) -> None:
    if arguments.samples < 1:
        raise ValueError("The number of samples must be at least one.")
    if arguments.normal_coordinate_sigma_cutoff <= 0.0:
        raise ValueError("The normal-coordinate sigma cutoff must be positive.")
    if arguments.maximum_rejection_attempts < 1:
        raise ValueError("Maximum rejection attempts must be at least one.")
    if arguments.animation_frame_interval_ms < 1:
        raise ValueError("Animation frame interval must be positive.")
    if arguments.animation_embed_limit_mb <= 0.0:
        raise ValueError("Animation embed limit must be positive.")

    log = DebugLog(arguments.debug_file)
    rng = np.random.default_rng(arguments.seed)
    structure = read_structure(Path(arguments.poscar))
    equilibrium = structure.get_positions()
    masses = structure.get_masses()
    vectors, frequencies = read_vasp_modes(Path(arguments.outcar), len(structure))

    acoustic_modes = set(np.argsort(np.abs(frequencies))[:3].astype(int).tolist())
    unstable_modes = [
        index
        for index, omega in enumerate(frequencies)
        if index not in acoustic_modes and omega <= 0.0
    ]
    if unstable_modes:
        raise RuntimeError(
            "Imaginary non-acoustic modes cannot be sampled harmonically: "
            f"{unstable_modes}."
        )
    eligible_modes = np.asarray(
        [
            index
            for index, omega in enumerate(frequencies)
            if index not in acoustic_modes and omega > 0.0
        ],
        dtype=int,
    )
    if eligible_modes.size == 0:
        raise RuntimeError("No positive non-acoustic mode is available.")

    state_distributions = {}
    for mode in eligible_modes:
        state_distributions[int(mode)] = vibrational_state_distribution(
            arguments.temperature,
            frequencies[mode],
            arguments.maximum_vibrational_state,
            arguments.boltzmann_tail_tolerance,
        )
        states, probabilities = state_distributions[int(mode)]
        log.write(
            f"mode={int(mode)} omega={frequencies[mode]:.10e} "
            f"retained_states={states.tolist()} "
            f"probabilities={probabilities.tolist()}"
        )

    output_directory = Path(arguments.output_directory)
    ensure_output_is_safe(output_directory)
    save_poscar(structure, equilibrium, output_directory / "Geom0" / "POSCAR.vasp")

    mass_factors = np.sqrt(masses)[:, np.newaxis]
    rejected_proposals = 0
    sampling_records = []
    log.write(
        f"temperature={arguments.temperature} samples={arguments.samples} "
        f"seed={arguments.seed} acoustic_modes={sorted(acoustic_modes)} "
        f"eligible_modes={eligible_modes.tolist()}"
    )

    for sample_index in tqdm(range(1, arguments.samples + 1), desc="Geometries"):
        total_displacement = np.zeros_like(equilibrium)
        sampled_states = []
        sampled_coordinates = []
        for mode in eligible_modes:
            states, probabilities = state_distributions[int(mode)]
            state = int(rng.choice(states, p=probabilities))
            coordinate, rejected, trials = sample_normal_coordinate(
                state,
                frequencies[mode],
                rng,
                arguments.normal_coordinate_sigma_cutoff,
                arguments.maximum_rejection_attempts,
            )
            total_displacement += coordinate * vectors[mode] / mass_factors
            sampled_states.append(state)
            sampled_coordinates.append(coordinate)
            rejected_proposals += rejected
            sampling_records.append({
                "sample": sample_index,
                "mode": int(mode),
                "ivib": state,
                "omega": float(frequencies[mode]),
                "accepted_Q": coordinate,
                "attempts": len(trials),
                "trials": trials,
            })

        save_poscar(
            structure,
            equilibrium + total_displacement,
            output_directory / f"Geom{sample_index}" / "POSCAR.vasp",
        )
        log.write(
            f"sample={sample_index} states={sampled_states} "
            f"Q={sampled_coordinates} max_displacement_A="
            f"{np.linalg.norm(total_displacement, axis=1).max():.8e}"
        )

    diagnostic_paths = []
    if not arguments.skip_diagnostics:
        print("Creating harmonic-sampling diagnostics...")
        diagnostic_paths = create_sampling_diagnostics(
            sampling_records=sampling_records,
            number_of_samples=arguments.samples,
            plotted_states=arguments.plotted_vibrational_states,
            frame_interval_ms=arguments.animation_frame_interval_ms,
            embed_limit_mb=arguments.animation_embed_limit_mb,
            log=log,
        )

    print("\nInitial conditions generated successfully.")
    print(f"Temperature: {arguments.temperature:g} K")
    print(f"Sampled geometries: {arguments.samples}")
    print(f"Modes sampled in every geometry: {eligible_modes.size}")
    print(f"Excluded acoustic modes: {sorted(acoustic_modes)}")
    print(
        "Discarded Boltzmann tail per mode: "
        f"<= {arguments.boltzmann_tail_tolerance:.1e}"
    )
    print(f"Rejected coordinate proposals: {rejected_proposals}")
    print(f"Output directory: {output_directory.resolve()}")
    if log.path is not None:
        print(f"Debug log: {log.path.resolve()}")
    for diagnostic_path in diagnostic_paths:
        print(f"Sampling diagnostic: {diagnostic_path.resolve()}")


def main() -> int:
    try:
        arguments = parse_arguments()
        load_dependencies()
        run(arguments)
    except KeyboardInterrupt:
        print("\nOperation cancelled by the user.", file=sys.stderr)
        return 130
    except Exception as error:
        if Path.cwd().joinpath(".vcmc-debug").exists():
            raise
        print(f"Error: {error}", file=sys.stderr)
        print("Create .vcmc-debug to display the complete traceback.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
