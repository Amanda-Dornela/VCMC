#!/usr/bin/env python3
"""Plot weighted imaginary dielectric and absorption spectra for selected geometries.

Each geometry needs imag.dat or real.dat. Absorption is computed per
geometry before weighting only when both parts from the SAME calculation
are available.
"""

import os as _terminal_os
import sys as _terminal_sys

def run() -> None:
    ######################################
    ####### GENERAL CONFIGURATIONS #######
    ######################################

    # INPUT AND OUTPUT
    selected_directory = "AcopVib"
    output_directory = selected_directory
    job_name = "Si"
    mapping_filename = f"ClusterMapping_{job_name}.csv"
    spectrum_filename = "imag.dat"
    real_spectrum_filename = "real.dat"
    vasprun_filename = "vasprun.xml"
    dielectric_comment = "density-density"
    hbar_c_ev_cm = 1.973269804e-5

    # SPECTRUM COLUMNS
    energy_column = 0
    intensity_column = 1

    # PLOT LIMITS ARE REQUESTED INTERACTIVELY. Pressing Enter uses the
    # complete range present in the spectral data.

    # FIGURE STYLE
    use_latex = _terminal_os.environ.get("VCMC_USE_LATEX", "0").lower() in {"1", "true", "yes"}
    figure_size = (9.0, 7.0)
    axis_label_size = 28
    tick_label_size = 21
    legend_size = 16
    line_width = 2.5
    individual_line_width = 1.0
    individual_alpha = 0.30
    grid_alpha = 0.20
    figure_dpi = 600
    cluster_colormap = "turbo"

    import csv
    import shutil
    import xml.etree.ElementTree as ET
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


    def read_real_from_vasprun(file_path, energy_imag, intensity_imag):
        """Use real and imaginary parts from the same density-density block."""
        root = ET.parse(file_path).getroot()
        dielectric = root.find(
            f".//dielectricfunction[@comment='{dielectric_comment}']"
        )
        if dielectric is None:
            raise ValueError(
                f"No '{dielectric_comment}' dielectric function in '{file_path}'."
            )

        def get_isotropic(part):
            rows = dielectric.findall(f"./{part}/array/set/r")
            if not rows:
                raise ValueError(f"No {part} dielectric spectrum in '{file_path}'.")
            table = np.array(
                [[float(value) for value in row.text.split()] for row in rows],
                dtype=float,
            )
            if table.ndim != 2 or table.shape[1] < 4:
                raise ValueError(f"Malformed {part} spectrum in '{file_path}'.")
            return table[:, 0], np.mean(table[:, 1:4], axis=1)

        real_energy, epsilon1 = get_isotropic("real")
        imag_energy, epsilon2_xml = get_isotropic("imag")
        if not np.array_equal(real_energy, imag_energy):
            if not np.allclose(real_energy, imag_energy, rtol=0, atol=1e-5):
                raise ValueError(f"Real and imag grids disagree in '{file_path}'.")
        if energy_imag[0] < real_energy[0] or energy_imag[-1] > real_energy[-1]:
            raise ValueError(f"imag.dat exceeds the XML energy grid in '{file_path}'.")

        epsilon2_check = np.interp(energy_imag, imag_energy, epsilon2_xml)
        if not np.allclose(intensity_imag, epsilon2_check, rtol=1e-3, atol=1e-4):
            raise ValueError(
                f"imag.dat and '{file_path}' are inconsistent. "
                "Use matching data from the same geometry and density-density calculation."
            )
        return np.interp(energy_imag, real_energy, epsilon1)


    def read_geometry_spectra(directory, record):
        index = record["geometry_index"]
        geometry_dir = Path(directory) / f"Geom{index}"
        imag_file = geometry_dir / spectrum_filename
        real_file = geometry_dir / real_spectrum_filename
        xml_file = geometry_dir / vasprun_filename

        if not imag_file.is_file():
            energy, epsilon1 = read_spectrum(real_file)
            return energy, epsilon1, None, "real"

        energy, epsilon2 = read_spectrum(imag_file)
        if real_file.is_file():
            real_energy, epsilon1_data = read_spectrum(real_file)
            if energy[0] < real_energy[0] or energy[-1] > real_energy[-1]:
                raise ValueError(f"real.dat does not cover imag.dat in '{geometry_dir}'.")
            epsilon1 = np.interp(energy, real_energy, epsilon1_data)
        elif xml_file.is_file():
            epsilon1 = read_real_from_vasprun(xml_file, energy, epsilon2)
        else:
            return energy, epsilon2, None, "imag"

        if np.any(epsilon2 < -1e-4):
            raise ValueError(f"Significant negative epsilon2 in '{geometry_dir}'.")
        # epsilon = (n + i*k)^2. alpha = 2 E k / (hbar*c), in cm^-1.
        # Algebraically alpha = E*epsilon2/(hbar*c*n) for n > 0.
        epsilon_modulus = np.hypot(epsilon1, epsilon2)
        extinction_k = np.sqrt(np.maximum((epsilon_modulus - epsilon1) / 2, 0))
        absorption = 2 * energy * extinction_k / hbar_c_ev_cm
        return energy, epsilon2, absorption, "imag"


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


    def prompt_energy_limits(energy):
        available_minimum = float(energy[0])
        available_maximum = float(energy[-1])

        print()
        print(
            "Available energy range: "
            f"{available_minimum:g} to {available_maximum:g} eV"
        )

        while True:
            try:
                minimum_text = input(
                    "Minimum energy to plot in eV "
                    f"[{available_minimum:g}]: "
                ).strip()
                maximum_text = input(
                    "Maximum energy to plot in eV "
                    f"[{available_maximum:g}]: "
                ).strip()
            except EOFError:
                print(
                    "No interactive input detected; using the default "
                    "energy range."
                )
                return available_minimum, available_maximum

            try:
                minimum = (
                    available_minimum
                    if minimum_text == ""
                    else float(minimum_text)
                )
                maximum = (
                    available_maximum
                    if maximum_text == ""
                    else float(maximum_text)
                )
            except ValueError:
                print("Invalid value. Enter energy limits as numbers.")
                continue

            if not np.isfinite(minimum) or not np.isfinite(maximum):
                print("Energy limits must be finite numbers.")
                continue
            if minimum >= maximum:
                print("The minimum energy must be smaller than the maximum.")
                continue
            if minimum < available_minimum or maximum > available_maximum:
                print(
                    "The plot range must remain within the available data: "
                    f"{available_minimum:g} to {available_maximum:g} eV."
                )
                continue

            return minimum, maximum


    def prompt_intensity_limits(spectra):
        available_minimum = float(np.min(spectra))
        available_maximum = float(np.max(spectra))

        print()
        print(
            "Available intensity range: "
            f"{available_minimum:g} to {available_maximum:g}"
        )

        while True:
            try:
                minimum_text = input(
                    "Minimum intensity to plot "
                    f"[{available_minimum:g}]: "
                ).strip()
                maximum_text = input(
                    "Maximum intensity to plot "
                    f"[{available_maximum:g}]: "
                ).strip()
            except EOFError:
                print(
                    "No interactive input detected; using the complete "
                    "intensity range."
                )
                return available_minimum, available_maximum

            try:
                minimum = (
                    available_minimum
                    if minimum_text == ""
                    else float(minimum_text)
                )
                maximum = (
                    available_maximum
                    if maximum_text == ""
                    else float(maximum_text)
                )
            except ValueError:
                print("Invalid value. Enter intensity limits as numbers.")
                continue

            if not np.isfinite(minimum) or not np.isfinite(maximum):
                print("Intensity limits must be finite numbers.")
                continue
            if minimum >= maximum:
                print(
                    "The minimum intensity must be smaller than the maximum."
                )
                continue

            return minimum, maximum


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
        absorption_spectra = []
        spectrum_parts = []

        for record in records:
            energy, intensity, absorption, part = read_geometry_spectra(
                directory, record
            )
            energy_grids.append(energy)
            spectra.append(intensity)
            absorption_spectra.append(absorption)
            spectrum_parts.append(part)

        if len(set(spectrum_parts)) != 1:
            raise ValueError(
                "Selected geometries must provide the same dielectric part "
                "(imag.dat for all or real.dat for all); real and imaginary "
                "parts cannot be mixed in a weighted average."
            )
        common_grid, aligned_imag = align_spectra_to_common_grid(
            energy_grids, spectra
        )
        aligned_absorption = None
        if all(spectrum is not None for spectrum in absorption_spectra):
            _, aligned_absorption = align_spectra_to_common_grid(
                energy_grids, absorption_spectra
            )
        return common_grid, aligned_imag, aligned_absorption, spectrum_parts[0]


    def format_axis(axis, x_limits=None, y_limits=None):
        if x_limits is not None:
            axis.set_xlim(*x_limits)
        if y_limits is not None:
            axis.set_ylim(*y_limits)
        axis.set_xlabel("Energy (eV)", fontsize=axis_label_size)
        axis.set_ylabel(
            r"$\mathrm{Im}\,\epsilon$" if spectrum_part == "imag"
            else r"$\mathrm{Re}\,\epsilon$", fontsize=axis_label_size
        )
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
    ####### READS SELECTED SPECTRA #############
    ############################################

    mapping_file = Path(selected_directory) / mapping_filename
    _, selected_records, weights = read_mapping(mapping_file)

    reference_energy, selected_spectra, selected_absorption, spectrum_part = read_collection(
        selected_directory,
        selected_records,
    )

    selected_clusters = np.asarray(
        [record["cluster"] for record in selected_records], dtype=int
    )

    weighted_average = np.sum(
        selected_spectra * weights[:, np.newaxis],
        axis=0,
    )
    weighted_absorption = None
    if selected_absorption is not None:
        weighted_absorption = np.sum(
            selected_absorption * weights[:, np.newaxis],
            axis=0,
        )
    plot_x_limits = prompt_energy_limits(reference_energy)
    plot_y_limits = prompt_intensity_limits(selected_spectra)
    energy_mask = (
        (reference_energy >= plot_x_limits[0])
        & (reference_energy <= plot_x_limits[1])
    )
    if selected_absorption is not None:
        positive_absorption = selected_absorption[:, energy_mask]
        positive_absorption = positive_absorption[positive_absorption > 0]
        if positive_absorption.size == 0:
            raise ValueError("No positive absorption in the requested energy range.")
        absorption_y_limits = (
            max(1.0, float(np.min(positive_absorption))),
            float(np.max(positive_absorption)) * 1.15,
        )
    weighted_output = (
        Path(output_directory) / f"WeightedAverageSpectrum_{job_name}.csv"
    )

    np.savetxt(
        weighted_output,
        np.column_stack((reference_energy, weighted_average)),
        delimiter=",",
        header=(
            "energy_eV," +
            ("population_weighted_average_imaginary_dielectric_function"
             if spectrum_part == "imag"
             else "population_weighted_average_real_dielectric_function")
        ),
        comments="",
    )

    if weighted_absorption is not None:
        absorption_output = (
            Path(output_directory) / f"WeightedAverageAbsorption_{job_name}.csv"
        )
        np.savetxt(
            absorption_output,
            np.column_stack((reference_energy, weighted_absorption)),
            delimiter=",",
            header="energy_eV,population_weighted_absorption_cm-1",
            comments="",
        )
    print(f"Selected spectra read: {len(selected_records)}")
    print(f"Representative weight sum: {weights.sum():.12f}")
    print(f"Numerical weighted spectrum: {weighted_output}")
    if weighted_absorption is not None:
        print(f"Numerical weighted absorption: {absorption_output}")
    else:
        print("Absorption skipped: both dielectric parts are required for every geometry.")
    print(
        "Plot energy range: "
        f"{plot_x_limits[0]:g} to {plot_x_limits[1]:g} eV"
    )
    print(
        "Plot intensity range: "
        f"{plot_y_limits[0]:g} to {plot_y_limits[1]:g}"
    )

    ############################################
    ####### PLOT: SELECTED SPECTRA #############
    ############################################

    figure, axis = plt.subplots(figsize=figure_size, layout="constrained")

    unique_clusters = np.unique(selected_clusters)
    color_map = plt.get_cmap(cluster_colormap, len(unique_clusters))
    cluster_colors = {
        cluster: color_map(position)
        for position, cluster in enumerate(unique_clusters)
    }

    for spectrum, cluster in zip(selected_spectra, selected_clusters):
        axis.plot(
            reference_energy,
            spectrum,
            color=cluster_colors[cluster],
            linewidth=individual_line_width,
            alpha=individual_alpha,
        )

    format_axis(axis, plot_x_limits, plot_y_limits)

    legend_handles = [
        Line2D(
            [0], [0],
            color=cluster_colors[cluster],
            linewidth=2,
            label=f"Cluster {cluster}",
        )
        for cluster in unique_clusters
    ]

    axis.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=min(4, len(unique_clusters)),
        fontsize=legend_size,
        frameon=False,
    )

    save_figure(figure, f"SelectedSpectra_{job_name}.pdf")

    ############################################
    ####### PLOT: WEIGHTED AVERAGE #############
    ############################################

    figure, axis = plt.subplots(figsize=figure_size, layout="constrained")

    axis.plot(
        reference_energy,
        weighted_average,
        color="#0072B2",
        linewidth=line_width,
    )

    format_axis(axis, plot_x_limits, plot_y_limits)
    save_figure(figure, f"WeightedAverage_{job_name}.pdf")

    ############################################
    ####### PLOT: WEIGHTED ABSORPTION ##########
    ############################################

    if weighted_absorption is not None:
        figure, axis = plt.subplots(figsize=figure_size, layout="constrained")
        visible = (weighted_absorption > 0) & energy_mask
        axis.plot(
            reference_energy[visible],
            weighted_absorption[visible],
            color="#0072B2",
            linewidth=line_width,
        )
        axis.set_xlim(*plot_x_limits)
        axis.set_ylim(*absorption_y_limits)
        axis.set_yscale("log")
        axis.set_xlabel("Energy (eV)", fontsize=axis_label_size)
        axis.set_ylabel(
            r"Absorption coefficient $\alpha$ (cm$^{-1}$)",
            fontsize=axis_label_size,
        )
        axis.tick_params(axis="both", labelsize=tick_label_size)
        axis.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        axis.grid(alpha=grid_alpha, which="both")
        save_figure(figure, f"WeightedAverageAbsorption_{job_name}.pdf")
    ####################################################
    ####### PLOT: SELECTED AND WEIGHTED AVERAGE ########
    ####################################################

    figure, axis = plt.subplots(figsize=figure_size, layout="constrained")

    for spectrum in selected_spectra:
        axis.plot(
            reference_energy,
            spectrum,
            color="0.65",
            linewidth=individual_line_width,
            alpha=individual_alpha,
        )

    axis.plot(
        reference_energy,
        weighted_average,
        color="#0072B2",
        linewidth=line_width,
        label="Population-weighted average",
    )

    format_axis(axis, plot_x_limits, plot_y_limits)
    axis.legend(fontsize=legend_size, frameon=False)
    save_figure(figure, f"SelectedSpectraAndAverage_{job_name}.pdf")

    print()
    print("Selected-spectrum analysis completed")
    print("====================================")
    print(f"Selected spectra: {len(selected_records)}")
    print(f"Clusters represented: {len(np.unique(selected_clusters))}")
    print(f"Output directory: {Path(output_directory).resolve()}")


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
