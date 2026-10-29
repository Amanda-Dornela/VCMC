#!/usr/bin/env python3
"""Compare cluster selection, the complete ensemble, and repeated random selections."""

import os as _terminal_os
import sys as _terminal_sys

def run() -> None:
    ######################################
    ####### GENERAL CONFIGURATIONS #######
    ######################################

    # INPUT AND OUTPUT
    selected_directory = "AcopVib"
    ensemble_directory = "GeomInit"
    output_directory = "SpectralValidation"
    job_name = "Si"
    mapping_filename = f"ClusterMapping_{job_name}.csv"
    spectrum_filename = "imag.dat"

    # EXPECTED DATASET AND FIXED BUDGET
    expected_ensemble_size = 500
    expected_selection_budget = 100

    # RANDOM BASELINE: 20 INDEPENDENT SUBSETS OF THE SAME SIZE
    random_seeds = [
        1, 7, 21, 42, 84,
        101, 137, 173, 211, 251,
        293, 337, 383, 431, 487,
        547, 613, 683, 757, 839,
    ]
    random_sampling_with_replacement = False
    random_band_standard_deviations = 1.0

    # SPECTRUM COLUMNS
    energy_column = 0
    intensity_column = 1

    # PLOT RANGES
    comparison_x_limits = (0.0, 10.0)
    comparison_y_limits = (0.0, 60.0)
    create_zoom_plot = True
    zoom_x_limits = (0.0, 3.0)
    zoom_y_limits = (0.0, 1.0)

    # FIGURE STYLE
    use_latex = _terminal_os.environ.get("VCMC_USE_LATEX", "0").lower() in {"1", "true", "yes"}
    figure_size = (10.0, 7.2)
    axis_label_size = 28
    tick_label_size = 21
    legend_size = 16
    line_width = 2.5
    random_fill_alpha = 0.20
    grid_alpha = 0.20
    figure_dpi = 600

    cluster_color = "#D55E00"
    full_ensemble_color = "#0072B2"
    random_color = "#009E73"

    import csv
    import shutil
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FormatStrFormatter


    latex_available = shutil.which("latex") is not None
    if use_latex and not latex_available:
        print(
            "LaTeX was requested but was not found. "
            "Matplotlib math text will be used instead."
        )

    plt.rcParams.update({
        "text.usetex": bool(use_latex and latex_available),
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "DejaVu Serif"],
        "font.size": 12,
    })

    Path(output_directory).mkdir(parents=True, exist_ok=True)

    def parse_boolean(value):
        normalized = str(value).strip().lower()
        if normalized in {"true", "1", "yes"}:
            return True
        if normalized in {"false", "0", "no"}:
            return False
        raise ValueError(f"Invalid boolean value: '{value}'.")


    def read_spectrum(file_path):
        file_path = Path(file_path)
        if not file_path.is_file():
            raise FileNotFoundError(f"Spectrum not found: '{file_path}'.")

        try:
            data = np.asarray(np.loadtxt(file_path), dtype=float)
        except Exception as error:
            raise ValueError(f"Could not read '{file_path}'.") from error

        if data.ndim != 2:
            raise ValueError(f"'{file_path}' is not a two-dimensional table.")

        required_columns = max(energy_column, intensity_column) + 1
        if data.shape[1] < required_columns:
            raise ValueError(
                f"'{file_path}' has {data.shape[1]} columns; "
                f"at least {required_columns} are required."
            )

        energy = data[:, energy_column]
        intensity = data[:, intensity_column]

        if energy.size < 2:
            raise ValueError(f"'{file_path}' has fewer than two points.")
        if not np.all(np.isfinite(data)):
            raise ValueError(f"'{file_path}' contains non-finite values.")
        if not np.all(np.diff(energy) > 0.0):
            raise ValueError(f"Energy grid in '{file_path}' is not increasing.")

        return energy, intensity


    def align_spectra_to_common_grid(energy_grids, spectra):
        """Interpolate spectra onto the first grid inside their shared range."""
        if not energy_grids:
            raise ValueError("No spectra were provided for grid alignment.")

        common_minimum = max(float(energy[0]) for energy in energy_grids)
        common_maximum = min(float(energy[-1]) for energy in energy_grids)
        if common_minimum >= common_maximum:
            raise ValueError("The spectra have no common energy interval.")

        first_grid = energy_grids[0]
        common_mask = (
            (first_grid >= common_minimum)
            & (first_grid <= common_maximum)
        )
        common_grid = first_grid[common_mask]
        if common_grid.size < 2:
            raise ValueError(
                "The common energy interval contains fewer than two points."
            )

        aligned = np.stack(
            [
                np.interp(common_grid, energy, intensity)
                for energy, intensity in zip(energy_grids, spectra)
            ],
            axis=0,
        )

        grids_differ = any(
            energy.shape != common_grid.shape
            or not np.array_equal(energy, common_grid)
            for energy in energy_grids
        )
        if grids_differ:
            print(
                "Energy grids differ slightly; spectra were interpolated "
                f"without extrapolation from {common_grid[0]:g} to "
                f"{common_grid[-1]:g} eV."
            )

        return common_grid, aligned


    def read_mapping(mapping_file):
        mapping_file = Path(mapping_file)
        if not mapping_file.is_file():
            raise FileNotFoundError(f"Mapping not found: '{mapping_file}'.")

        with mapping_file.open("r", newline="") as file:
            reader = csv.DictReader(file)
            required = {
                "geometry_index", "cluster", "selected",
                "representative_weight",
            }
            if reader.fieldnames is None:
                raise ValueError("The mapping has no header.")
            missing = required - set(reader.fieldnames)
            if missing:
                raise ValueError(
                    "Missing mapping columns: " + ", ".join(sorted(missing))
                )

            records = []
            for row_number, row in enumerate(reader, start=2):
                try:
                    records.append({
                        "geometry_index": int(row["geometry_index"]),
                        "cluster": int(row["cluster"]),
                        "selected": parse_boolean(row["selected"]),
                        "representative_weight": float(
                            row["representative_weight"]
                        ),
                    })
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"Invalid mapping value on row {row_number}."
                    ) from error

        if not records:
            raise ValueError("The mapping contains no geometries.")

        records.sort(key=lambda item: item["geometry_index"])
        indices = [item["geometry_index"] for item in records]
        if len(indices) != len(set(indices)):
            raise ValueError("The mapping contains duplicated geometries.")

        selected = [item for item in records if item["selected"]]
        if not selected:
            raise ValueError("The mapping contains no selected geometries.")

        weights = np.asarray(
            [item["representative_weight"] for item in selected], dtype=float
        )
        if np.any(weights <= 0.0):
            raise ValueError("Selected geometries must have positive weights.")
        if not np.isclose(weights.sum(), 1.0, rtol=1e-8, atol=1e-10):
            raise ValueError(
                f"Representative weights sum to {weights.sum():.12f}, not 1."
            )

        return records, selected, weights


    def read_collection(directory, records):
        directory = Path(directory)
        energy_grids = []
        spectra = []

        for record in records:
            index = record["geometry_index"]
            path = directory / f"Geom{index}" / spectrum_filename
            energy, intensity = read_spectrum(path)
            energy_grids.append(energy)
            spectra.append(intensity)

        return align_spectra_to_common_grid(energy_grids, spectra)


    def format_axis(axis, x_limits=None, y_limits=None):
        if x_limits is not None:
            axis.set_xlim(*x_limits)
        if y_limits is not None:
            axis.set_ylim(*y_limits)
        axis.set_xlabel("Energy (eV)", fontsize=axis_label_size)
        axis.set_ylabel(r"$\mathrm{Im}\,\epsilon$", fontsize=axis_label_size)
        axis.tick_params(axis="both", labelsize=tick_label_size)
        axis.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        axis.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        axis.grid(alpha=grid_alpha)


    def save_figure(figure, filename):
        path = Path(output_directory) / filename
        figure.savefig(path, dpi=figure_dpi, bbox_inches="tight")
        plt.close(figure)
        print(f"Plot saved to: {path}")

    ############################################
    ####### READS MAPPING AND SPECTRA ##########
    ############################################

    mapping_file = Path(selected_directory) / mapping_filename
    all_records, selected_records, weights = read_mapping(mapping_file)

    if len(all_records) != expected_ensemble_size:
        raise ValueError(
            f"Mapping contains {len(all_records)} geometries; "
            f"expected {expected_ensemble_size}."
        )

    if len(selected_records) != expected_selection_budget:
        raise ValueError(
            f"Mapping selects {len(selected_records)} geometries; "
            f"expected the fixed budget {expected_selection_budget}."
        )

    selected_energy, selected_spectra = read_collection(
        selected_directory,
        selected_records,
    )

    ensemble_energy, all_spectra = read_collection(
        ensemble_directory,
        all_records,
    )

    number_of_selected_spectra = selected_spectra.shape[0]
    reference_energy, combined_spectra = align_spectra_to_common_grid(
        (
            [selected_energy] * number_of_selected_spectra
            + [ensemble_energy] * all_spectra.shape[0]
        ),
        [*selected_spectra, *all_spectra],
    )
    selected_spectra = combined_spectra[:number_of_selected_spectra]
    all_spectra = combined_spectra[number_of_selected_spectra:]

    # Each selected spectrum carries its share of the original population.
    cluster_selected_average = np.sum(
        selected_spectra * weights[:, np.newaxis],
        axis=0,
    )

    # Every member of the sampled thermal ensemble has equal statistical weight.
    full_ensemble_average = np.mean(all_spectra, axis=0)

    print(f"Complete-ensemble spectra: {all_spectra.shape[0]}")
    print(f"Cluster-selected spectra: {selected_spectra.shape[0]}")
    print(f"Representative weight sum: {weights.sum():.12f}")

    ############################################
    ####### REPEATED RANDOM SELECTIONS #########
    ############################################

    selection_budget = len(selected_records)
    number_of_geometries = all_spectra.shape[0]

    if (
        not random_sampling_with_replacement
        and selection_budget > number_of_geometries
    ):
        raise ValueError(
            "The fixed budget exceeds the ensemble size for sampling "
            "without replacement."
        )

    if len(random_seeds) < 2:
        raise ValueError("At least two random seeds are required.")
    if len(random_seeds) != len(set(random_seeds)):
        raise ValueError("The random seed list contains duplicates.")

    random_subset_averages = []
    random_selection_positions = []

    for seed in random_seeds:
        generator = np.random.default_rng(seed)
        positions = generator.choice(
            number_of_geometries,
            size=selection_budget,
            replace=random_sampling_with_replacement,
        )
        random_selection_positions.append(np.asarray(positions, dtype=int))
        random_subset_averages.append(
            np.mean(all_spectra[positions], axis=0)
        )

    random_subset_averages = np.stack(random_subset_averages, axis=0)
    random_average_mean = np.mean(random_subset_averages, axis=0)
    random_average_std = np.std(random_subset_averages, axis=0, ddof=1)

    random_band_lower = (
        random_average_mean
        - random_band_standard_deviations * random_average_std
    )
    random_band_upper = (
        random_average_mean
        + random_band_standard_deviations * random_average_std
    )

    print(f"Independent random selections: {len(random_seeds)}")
    print(f"Geometries in each random selection: {selection_budget}")

    ############################################
    ####### ERROR METRICS AND CSV OUTPUT #######
    ############################################

    def spectral_errors(estimate, reference):
        difference = np.asarray(estimate) - np.asarray(reference)
        reference_norm = float(np.sum(np.asarray(reference) ** 2))
        if np.isclose(reference_norm, 0.0):
            raise ValueError("The reference spectrum has zero squared norm.")

        return {
            "mae": float(np.mean(np.abs(difference))),
            "rmse": float(np.sqrt(np.mean(difference ** 2))),
            "relative_rmse": float(
                np.sqrt(np.sum(difference ** 2) / reference_norm)
            ),
            "maximum_absolute_error": float(np.max(np.abs(difference))),
        }


    cluster_errors = spectral_errors(
        cluster_selected_average,
        full_ensemble_average,
    )

    random_error_records = []
    for repetition, (seed, random_average) in enumerate(
        zip(random_seeds, random_subset_averages), start=1
    ):
        random_error_records.append({
            "repetition": repetition,
            "seed": seed,
            **spectral_errors(random_average, full_ensemble_average),
        })

    metric_names = list(cluster_errors)
    random_error_summary = {
        metric: {
            "mean": float(np.mean([row[metric] for row in random_error_records])),
            "std": float(
                np.std([row[metric] for row in random_error_records], ddof=1)
            ),
        }
        for metric in metric_names
    }

    curve_output = (
        Path(output_directory) / f"SpectralComparisonCurves_{job_name}.csv"
    )
    np.savetxt(
        curve_output,
        np.column_stack((
            reference_energy,
            cluster_selected_average,
            full_ensemble_average,
            random_average_mean,
            random_average_std,
        )),
        delimiter=",",
        header=(
            "energy_eV,cluster_selected_average,full_ensemble_average,"
            "random_average_mean,random_average_std"
        ),
        comments="",
    )

    random_metrics_output = (
        Path(output_directory) / f"RandomSelectionErrors_{job_name}.csv"
    )
    with random_metrics_output.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["repetition", "seed", *metric_names],
        )
        writer.writeheader()
        writer.writerows(random_error_records)

    summary_output = (
        Path(output_directory) / f"SamplingMethodErrorSummary_{job_name}.csv"
    )
    with summary_output.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "metric", "mean", "std"])
        for metric in metric_names:
            writer.writerow([
                "cluster_selected", metric, cluster_errors[metric], 0.0
            ])
            writer.writerow([
                "random_selection",
                metric,
                random_error_summary[metric]["mean"],
                random_error_summary[metric]["std"],
            ])

    print()
    print("Errors relative to the complete-ensemble spectrum")
    print("================================================")
    print(
        "Cluster selection: "
        f"MAE={cluster_errors['mae']:.6e}, "
        f"RMSE={cluster_errors['rmse']:.6e}"
    )
    print(
        "Random selection:  "
        f"MAE={random_error_summary['mae']['mean']:.6e} "
        f"+/- {random_error_summary['mae']['std']:.6e}, "
        f"RMSE={random_error_summary['rmse']['mean']:.6e} "
        f"+/- {random_error_summary['rmse']['std']:.6e}"
    )

    ############################################
    ####### COMPARISON PLOT FUNCTION ###########
    ############################################

    def plot_sampling_comparison(filename, x_limits, y_limits):
        figure, axis = plt.subplots(figsize=figure_size, layout="constrained")

        axis.fill_between(
            reference_energy,
            random_band_lower,
            random_band_upper,
            color=random_color,
            alpha=random_fill_alpha,
            linewidth=0.0,
            label=(
                f"Random selection: $\\pm$"
                f"{random_band_standard_deviations:g} SD"
            ),
        )
        axis.plot(
            reference_energy,
            random_average_mean,
            color=random_color,
            linewidth=line_width,
            label=f"Random mean ({len(random_seeds)} selections)",
        )
        axis.plot(
            reference_energy,
            cluster_selected_average,
            color=cluster_color,
            linewidth=line_width,
            label=f"Cluster-selected ({selection_budget} geometries)",
        )
        axis.plot(
            reference_energy,
            full_ensemble_average,
            color=full_ensemble_color,
            linestyle="--",
            linewidth=line_width,
            label=f"Complete ensemble ({number_of_geometries} geometries)",
        )

        format_axis(axis, x_limits, y_limits)
        axis.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.16),
            ncol=2,
            fontsize=legend_size,
            frameon=False,
        )
        save_figure(figure, filename)

    plot_sampling_comparison(
        f"SpectralSamplingComparison_{job_name}.pdf",
        comparison_x_limits,
        comparison_y_limits,
    )

    if create_zoom_plot:
        plot_sampling_comparison(
            f"SpectralSamplingComparisonZoom_{job_name}.pdf",
            zoom_x_limits,
            zoom_y_limits,
        )

    ############################################
    ####### SAVES RANDOM GEOMETRY LISTS ########
    ############################################

    selection_output = (
        Path(output_directory) / f"RandomSelections_{job_name}.csv"
    )
    with selection_output.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["repetition", "seed", "geometry_index"])
        for repetition, (seed, positions) in enumerate(
            zip(random_seeds, random_selection_positions), start=1
        ):
            for position in positions:
                writer.writerow([
                    repetition,
                    seed,
                    all_records[position]["geometry_index"],
                ])

    print()
    print("Comparative spectral analysis completed")
    print("=======================================")
    print(f"Curves: {curve_output}")
    print(f"Random errors: {random_metrics_output}")
    print(f"Error summary: {summary_output}")
    print(f"Random selections: {selection_output}")


def main() -> int:
    try:
        run()
    except KeyboardInterrupt:
        print("\nOperation cancelled by the user.", file=_terminal_sys.stderr)
        return 130
    except ModuleNotFoundError as error:
        print(f"Error: missing Python package '{error.name}'.", file=_terminal_sys.stderr)
        print("Install the dependencies with 'python3 -m pip install -r requirements.txt'.", file=_terminal_sys.stderr)
        return 1
    except Exception as error:
        if _terminal_os.environ.get("VCMC_DEBUG") == "1":
            raise
        print(f"Error: {error}", file=_terminal_sys.stderr)
        print("Set VCMC_DEBUG=1 to display the complete traceback.", file=_terminal_sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
