#!/usr/bin/env python3
"""Apply the validated SOAP/KPCA recursive clustering workflow."""

import argparse
import os as _terminal_os
import sys as _terminal_sys

DEFAULT_CLUSTERING_PARAMETERS = {
    "scaling": "None",
    "gamma_factor": 1.0,
    "pca_components": 5,
    "r_cut": 5.0,
    "l_max": 4,
    "n_max": 8,
    "sigma": 0.5,
    "budget": 100,
}


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply SOAP/KPCA recursive clustering to VCMC geometries."
    )
    parser.add_argument(
        "--scaling",
        choices=("None", "MinMax", "Standard", "L2"),
        default=DEFAULT_CLUSTERING_PARAMETERS["scaling"],
    )
    parser.add_argument(
        "--gamma-factor",
        type=float,
        default=DEFAULT_CLUSTERING_PARAMETERS["gamma_factor"],
    )
    parser.add_argument(
        "--pca-components",
        type=int,
        default=DEFAULT_CLUSTERING_PARAMETERS["pca_components"],
    )
    parser.add_argument(
        "--r-cut",
        type=float,
        default=DEFAULT_CLUSTERING_PARAMETERS["r_cut"],
    )
    parser.add_argument(
        "--l-max",
        type=int,
        default=DEFAULT_CLUSTERING_PARAMETERS["l_max"],
    )
    parser.add_argument(
        "--n-max",
        type=int,
        default=DEFAULT_CLUSTERING_PARAMETERS["n_max"],
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=DEFAULT_CLUSTERING_PARAMETERS["sigma"],
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=DEFAULT_CLUSTERING_PARAMETERS["budget"],
    )
    return parser.parse_args()


def validate_arguments(arguments: argparse.Namespace) -> None:
    if arguments.gamma_factor <= 0.0:
        raise ValueError("gamma factor must be positive.")
    if arguments.pca_components < 1:
        raise ValueError("PCA components must be a positive integer.")
    if arguments.r_cut <= 0.0:
        raise ValueError("r_cut must be positive.")
    if arguments.l_max < 0:
        raise ValueError("l_max must be a non-negative integer.")
    if arguments.n_max < 1:
        raise ValueError("n_max must be a positive integer.")
    if arguments.sigma <= 0.0:
        raise ValueError("sigma must be positive.")
    if arguments.budget < 1:
        raise ValueError("budget must be a positive integer.")


def run(arguments: argparse.Namespace) -> None:
    ######################################
    ####### GENERAL CONFIGURATIONS #######
    ######################################

    validate_arguments(arguments)

    # GENERAL SETTINGS
    input_directory = "GeomInit"
    structure_input_filenames = ("POSCAR.vasp", "POSCAR")
    output_directory = "AcopVib"
    job_name = "Si"
    random_seed = 1

    # USER-SELECTABLE DESCRIPTOR / REDUCTION PARAMETERS
    scaling_method = arguments.scaling

    # SOAP PARAMETERS
    soap_r_cut = arguments.r_cut
    soap_n_max = arguments.n_max
    soap_l_max = arguments.l_max
    soap_sigma = arguments.sigma
    soap_average = "outer"
    soap_compression = {"mode": "off"}
    soap_rbf = "gto"
    soap_periodic = True
    soap_n_jobs = 1

    # KERNEL PCA PARAMETERS
    kpca_n_components = arguments.pca_components
    kpca_kernel = "rbf"
    kpca_gamma_factor = arguments.gamma_factor

    # K-MEANS PARAMETERS
    recursive_base_n_clusters = 12
    kmeans_n_init = 20

    # RECURSIVE CLUSTERING PARAMETERS
    structural_silhouette_threshold = 0.35
    minimum_child_cluster_size = 10
    minimum_inertia_reduction = 0.10
    minimum_stability_ari = 0.95
    local_cluster_candidates = [2, 3, 4, 5]
    recursive_max_depth = 10
    stability_seeds = [1, 7, 21, 42, 84]

    # GEOMETRY SELECTION
    selection_budget = arguments.budget

    # CLUSTERING FIGURE
    clustering_figure_size = (16, 7)
    clustering_point_size = 35
    clustering_selected_point_size = 110
    clustering_plot_dpi = 1000

    print("VCMC clustering parameters")
    print("==========================")
    print(f"Scaling:          {scaling_method}")
    print(f"Gamma factor:     {kpca_gamma_factor}")
    print(f"PCA components:   {kpca_n_components}")
    print(f"SOAP r_cut:       {soap_r_cut}")
    print(f"SOAP l_max:       {soap_l_max}")
    print(f"SOAP n_max:       {soap_n_max}")
    print(f"SOAP sigma:       {soap_sigma}")
    print(f"Selection budget: {selection_budget}")
    print()

    #############################
    ####### READING FILES #######
    #############################

    import os
    import re

    import matplotlib.pyplot as plt
    import numpy as np

    from ase.io import read


    # ACTIVATES LATEX TEXT RENDERING
    plt.rcParams.update({
        "text.usetex": _terminal_os.environ.get("VCMC_USE_LATEX", "0").lower() in {"1", "true", "yes"},
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "DejaVu Serif"],
        "font.size": 12
    })


    # CHECKS THE INPUT DIRECTORY
    if not os.path.isdir(input_directory):
        raise FileNotFoundError(
            f"The directory '{input_directory}' does not exist."
        )


    # IDENTIFIES AND NUMERICALLY SORTS THE FOLDERS
    indexed_directories = []

    for directory_name in os.listdir(input_directory):

        directory_path = os.path.join(
            input_directory,
            directory_name
        )

        if not os.path.isdir(directory_path):
            continue

        match = re.fullmatch(
            r"Geom(\d+)",
            directory_name
        )

        if match is None:
            continue

        geometry_index = int(
            match.group(1)
        )

        # Geom0 is the equilibrium geometry and is not
        # included in the clustering ensemble.
        if geometry_index == 0:
            continue

        indexed_directories.append(
            (
                geometry_index,
                directory_path
            )
        )


    # NUMERICAL SORTING: Geom1, Geom2, ..., Geom10
    indexed_directories.sort(
        key=lambda item: item[0]
    )

    if not indexed_directories:
        raise FileNotFoundError(
            f"No directories named Geom1, Geom2, ... "
            f"were found inside '{input_directory}'."
        )


    # CHECKS WHETHER THE NUMBERING IS CONTINUOUS
    geometry_indices = [
        index
        for index, _ in indexed_directories
    ]

    expected_indices = list(
        range(
            1,
            max(geometry_indices) + 1
        )
    )

    if geometry_indices != expected_indices:

        missing_indices = sorted(
            set(expected_indices)
            - set(geometry_indices)
        )

        missing_directories = ", ".join(
            f"Geom{index}"
            for index in missing_indices
        )

        raise FileNotFoundError(
            "The geometry numbering is not continuous. "
            f"Missing directories: {missing_directories}"
        )


    # KEEPS DIRECTORIES AND POSCAR FILES
    # IN EXACTLY THE SAME ORDER
    dirs = []
    geometry_files = []

    for geometry_index, directory_path in indexed_directories:

        poscar_path = None

        for structure_filename in structure_input_filenames:

            candidate_path = os.path.join(
                directory_path,
                structure_filename
            )

            if os.path.isfile(candidate_path):
                poscar_path = candidate_path
                break

        if poscar_path is None:
            expected_names = ", ".join(
                structure_input_filenames
            )

            raise FileNotFoundError(
                f"None of the expected structure files "
                f"({expected_names}) was found in "
                f"'{directory_path}'."
            )

        dirs.append(directory_path)
        geometry_files.append(poscar_path)


    num_folders = len(geometry_files)


    # READS THE POSCAR FILES
    geometry = []
    cell_matrix_list = []
    structures = []

    reference_symbols = None

    for poscar_path in geometry_files:

        try:
            structure = read(
                poscar_path,
                format="vasp"
            )

        except Exception as error:
            raise ValueError(
                f"Could not read the POSCAR file "
                f"'{poscar_path}'."
            ) from error

        if len(structure) == 0:
            raise ValueError(
                f"The POSCAR file '{poscar_path}' "
                f"contains no atoms."
            )

        current_symbols = (
            structure.get_chemical_symbols()
        )

        # All structures must contain the same atoms
        # in exactly the same order.
        if reference_symbols is None:
            reference_symbols = current_symbols

        elif current_symbols != reference_symbols:
            raise ValueError(
                f"The atoms in '{poscar_path}' differ "
                f"from those in '{geometry_files[0]}'. "
                "Check the species, quantities and "
                "ordering of the atoms."
            )

        # ASE applies the POSCAR scale factor
        # automatically.
        cell_matrix = (
            structure.get_cell().array.copy()
        )

        # ASE returns Cartesian positions in angstroms.
        cartesian_positions = (
            structure.get_positions().copy()
        )

        # CHECKS FOR INVALID NUMERICAL VALUES
        if not np.all(np.isfinite(cell_matrix)):
            raise ValueError(
                f"The cell matrix in '{poscar_path}' "
                "contains non-finite values."
            )

        if not np.all(np.isfinite(cartesian_positions)):
            raise ValueError(
                f"The atomic positions in "
                f"'{poscar_path}' contain "
                "non-finite values."
            )

        # A singular cell has zero volume and cannot
        # represent a valid periodic structure.
        cell_volume = abs(
            np.linalg.det(cell_matrix)
        )

        if np.isclose(cell_volume, 0.0):
            raise ValueError(
                f"The cell matrix in '{poscar_path}' "
                "is singular."
            )

        structures.append(structure)
        cell_matrix_list.append(cell_matrix)
        geometry.append(cartesian_positions)


    # ALL GEOMETRIES MUST HAVE THE SAME SHAPE
    try:
        geometry = np.stack(
            geometry,
            axis=0
        )

    except ValueError as error:
        raise ValueError(
            "The POSCAR files do not contain "
            "the same number of atoms."
        ) from error


    cell_matrix_list = np.stack(
        cell_matrix_list,
        axis=0
    )


    # ATOMIC INFORMATION
    atoms = reference_symbols.copy()

    # Unique elements preserving first-occurrence order
    elements = list(
        dict.fromkeys(atoms)
    )

    # Number of atoms of each element
    quantities = [
        atoms.count(element)
        for element in elements
    ]

    num_atoms = len(atoms)


    print("Elements:", elements)
    print("Quantities:", quantities)
    print("Atoms:", atoms)
    print("Number of atoms:", num_atoms)
    print(
        f"Number of configurations: "
        f"{num_folders}"
    )
    print("All files were read correctly.")

    ################################
    ####### SOAP DESCRIPTORS #######
    ################################

    from dscribe.descriptors import SOAP


    # CREATES THE SOAP DESCRIPTOR
    soap = SOAP(
        species=elements,
        periodic=soap_periodic,
        r_cut=soap_r_cut,
        n_max=soap_n_max,
        l_max=soap_l_max,
        sigma=soap_sigma,
        average=soap_average,
        compression=soap_compression,
        rbf=soap_rbf
    )


    # CREATES ONE GLOBAL SOAP VECTOR
    # FOR EACH GEOMETRY
    features_soap = soap.create(
        structures,
        n_jobs=soap_n_jobs
    )

    features_soap = np.asarray(
        features_soap,
        dtype=float
    )


    # CHECKS THE DESCRIPTOR ARRAY
    if features_soap.ndim != 2:
        raise ValueError(
            "The SOAP calculation did not produce "
            "one feature vector per geometry. "
            "Check the SOAP averaging configuration."
        )

    if features_soap.shape[0] != len(structures):
        raise ValueError(
            f"The SOAP calculation returned "
            f"{features_soap.shape[0]} vectors for "
            f"{len(structures)} geometries."
        )

    if not np.all(np.isfinite(features_soap)):
        raise ValueError(
            "The SOAP descriptor array contains "
            "non-finite values."
        )


    print(
        "Number of geometries:",
        features_soap.shape[0]
    )

    print(
        "Length of the SOAP feature vector:",
        features_soap.shape[1]
    )

    ###############################
    ####### FEATURE SCALING #######
    ###############################

    from sklearn.preprocessing import (
        MinMaxScaler,
        Normalizer,
        StandardScaler
    )

    if scaling_method == "None":
        scaled_features_soap = features_soap.copy()
    elif scaling_method == "MinMax":
        scaled_features_soap = MinMaxScaler().fit_transform(features_soap)
    elif scaling_method == "Standard":
        scaled_features_soap = StandardScaler().fit_transform(features_soap)
    elif scaling_method == "L2":
        scaled_features_soap = Normalizer(norm="l2").fit_transform(features_soap)
    else:
        raise ValueError(f"Unknown scaling method: '{scaling_method}'.")

    if not np.all(np.isfinite(scaled_features_soap)):
        raise ValueError("The scaled SOAP descriptor array contains non-finite values.")

    print("Scaling method:", scaling_method)

    ################################
    ####### KERNEL PCA #############
    ################################

    from scipy.spatial.distance import pdist
    from sklearn.decomposition import KernelPCA


    # CALCULATES THE SQUARED DISTANCES BETWEEN
    # ALL PAIRS OF SOAP DESCRIPTORS
    squared_distances = pdist(
        scaled_features_soap,
        metric="sqeuclidean"
    )


    # REMOVES ZERO DISTANCES
    positive_squared_distances = (
        squared_distances[
            squared_distances > 0.0
        ]
    )

    if positive_squared_distances.size == 0:
        raise ValueError(
            "All SOAP descriptors are identical. "
            "Kernel PCA cannot determine a "
            "meaningful gamma."
        )


    # REFERENCE GAMMA FROM THE MEDIAN
    # SQUARED DISTANCE
    median_squared_distance = np.median(
        positive_squared_distances
    )

    kpca_gamma_reference = (
        1.0 / median_squared_distance
    )

    kpca_gamma = (
        kpca_gamma_factor
        * kpca_gamma_reference
    )


    if not np.isfinite(kpca_gamma):
        raise ValueError(
            "The calculated Kernel PCA gamma "
            "is not finite."
        )

    if kpca_gamma <= 0.0:
        raise ValueError(
            "The calculated Kernel PCA gamma "
            "must be positive."
        )


    print(
        f"Median squared SOAP distance: "
        f"{median_squared_distance:.6e}"
    )

    print(
        f"Reference gamma: "
        f"{kpca_gamma_reference:.6e}"
    )

    print(
        f"Gamma factor: "
        f"{kpca_gamma_factor:.2f}"
    )

    print(
        f"Kernel PCA gamma: "
        f"{kpca_gamma:.6e}"
    )


    # CHECKS THE NUMBER OF COMPONENTS
    maximum_kpca_components = (
        len(structures) - 1
    )

    if kpca_n_components > maximum_kpca_components:
        raise ValueError(
            f"kpca_n_components={kpca_n_components} "
            f"is invalid for {len(structures)} "
            "geometries."
        )


    # FITS THE SOAP DESCRIPTORS INTO KERNEL PCA
    kernel_pca = KernelPCA(
        n_components=kpca_n_components,
        kernel=kpca_kernel,
        gamma=kpca_gamma,
        random_state=random_seed
    )

    soap_feats_kpca = kernel_pca.fit_transform(
        scaled_features_soap
    )

    soap_feats_kpca = np.asarray(
        soap_feats_kpca,
        dtype=float
    )


    # CHECKS THE REDUCED FEATURE ARRAY
    expected_kpca_shape = (
        len(structures),
        kpca_n_components
    )

    if soap_feats_kpca.shape != expected_kpca_shape:
        raise ValueError(
            f"Kernel PCA returned shape "
            f"{soap_feats_kpca.shape}; expected "
            f"{expected_kpca_shape}."
        )

    if not np.all(np.isfinite(soap_feats_kpca)):
        raise ValueError(
            "The Kernel PCA feature array contains "
            "non-finite values."
        )


    print(
        "Kernel PCA feature shape:",
        soap_feats_kpca.shape
    )

    print(
        "SOAP descriptors and Kernel PCA "
        "were calculated correctly."
    )

    ######################################
    ####### RECURSIVE CLUSTERING #########
    ######################################

    import csv
    import shutil

    from itertools import combinations
    from sklearn.cluster import KMeans
    from sklearn.metrics import (
        adjusted_rand_score,
        silhouette_score
    )


    # ============================================================
    # CALCULATES THE MEAN STABILITY BETWEEN K-MEANS RUNS
    # ============================================================

    def calculate_mean_ari(label_sets):

        if len(label_sets) < 2:
            return 1.0

        ari_values = [
            adjusted_rand_score(
                labels_a,
                labels_b
            )
            for labels_a, labels_b in combinations(
                label_sets,
                2
            )
        ]

        return float(
            np.mean(ari_values)
        )


    # ============================================================
    # CALCULATES THE INERTIA OF A SINGLE CLUSTER
    # ============================================================

    def calculate_single_cluster_inertia(features):

        centroid = np.mean(
            features,
            axis=0
        )

        squared_distances = np.sum(
            (features - centroid) ** 2,
            axis=1
        )

        return float(
            np.sum(squared_distances)
        )


    # ============================================================
    # RECURSIVELY SPLITS A CLUSTER
    # ============================================================

    def structurally_split_cluster(
        member_indices,
        features,
        silhouette_threshold,
        base_seed,
        split_log,
        depth=0,
        path="cluster"
    ):

        member_indices = np.asarray(
            member_indices,
            dtype=int
        )

        number_of_members = len(
            member_indices
        )

        # Stops at the maximum recursion depth
        if depth >= recursive_max_depth:

            split_log.append({
                "path": path,
                "depth": depth,
                "parent_size": number_of_members,
                "accepted": False,
                "reason": "maximum_depth",
                "n_children": 1,
                "local_silhouette": np.nan,
                "local_stability_ari": np.nan,
                "inertia_reduction": np.nan
            })

            return [member_indices]

        # At least two valid child clusters must be possible
        if number_of_members < (
            2 * minimum_child_cluster_size
        ):

            split_log.append({
                "path": path,
                "depth": depth,
                "parent_size": number_of_members,
                "accepted": False,
                "reason": "cluster_too_small",
                "n_children": 1,
                "local_silhouette": np.nan,
                "local_stability_ari": np.nan,
                "inertia_reduction": np.nan
            })

            return [member_indices]

        local_features = features[
            member_indices
        ]

        parent_inertia = (
            calculate_single_cluster_inertia(
                local_features
            )
        )

        if np.isclose(parent_inertia, 0.0):

            split_log.append({
                "path": path,
                "depth": depth,
                "parent_size": number_of_members,
                "accepted": False,
                "reason": "zero_parent_inertia",
                "n_children": 1,
                "local_silhouette": np.nan,
                "local_stability_ari": np.nan,
                "inertia_reduction": 0.0
            })

            return [member_indices]

        accepted_candidates = []

        for number_of_children in (
            local_cluster_candidates
        ):

            # The candidate must allow the minimum
            # number of members in every child cluster.
            if (
                number_of_children
                * minimum_child_cluster_size
                > number_of_members
            ):
                continue

            candidate_labels = []
            candidate_silhouettes = []
            candidate_inertia_reductions = []
            valid_in_all_runs = True

            for stability_seed in stability_seeds:

                # Combines the fixed validation seed with the
                # recursion path deterministically.
                current_seed = int(
                    np.random.SeedSequence([
                        base_seed,
                        number_of_children,
                        stability_seed
                    ]).generate_state(1)[0]
                )

                candidate_model = KMeans(
                    n_clusters=number_of_children,
                    random_state=current_seed,
                    n_init=kmeans_n_init
                )

                labels = candidate_model.fit_predict(
                    local_features
                )

                # A split is admissible only if every run
                # produces all requested clusters and every
                # child satisfies the minimum-size criterion.
                if np.unique(labels).size != number_of_children:
                    valid_in_all_runs = False
                    break

                child_sizes = np.bincount(
                    labels,
                    minlength=number_of_children
                )

                if np.any(
                    child_sizes
                    < minimum_child_cluster_size
                ):
                    valid_in_all_runs = False
                    break

                candidate_labels.append(labels)

                candidate_silhouettes.append(
                    silhouette_score(
                        local_features,
                        labels
                    )
                )

                candidate_inertia_reductions.append(
                    (
                        parent_inertia
                        - candidate_model.inertia_
                    ) / parent_inertia
                )

            if not valid_in_all_runs:
                continue

            stability_ari = calculate_mean_ari(
                candidate_labels
            )

            mean_silhouette = float(
                np.mean(candidate_silhouettes)
            )

            mean_inertia_reduction = float(
                np.mean(
                    candidate_inertia_reductions
                )
            )

            # After the candidate passes the criteria using
            # five-run means, retain the most clearly separated
            # stable realization to define the child membership.
            representative_run = int(
                np.argmax(candidate_silhouettes)
            )

            representative_labels = candidate_labels[
                representative_run
            ]

            if (
                mean_silhouette >= silhouette_threshold
                and stability_ari >= minimum_stability_ari
                and mean_inertia_reduction
                >= minimum_inertia_reduction
            ):

                accepted_candidates.append({
                    "n_children":
                        number_of_children,

                    "labels":
                        representative_labels,

                    "silhouette":
                        mean_silhouette,

                    "stability_ari":
                        stability_ari,

                    "inertia_reduction":
                        mean_inertia_reduction
                })

        # Stops if no valid subdivision was found
        if not accepted_candidates:

            split_log.append({
                "path": path,
                "depth": depth,
                "parent_size": number_of_members,
                "accepted": False,
                "reason": "converged",
                "n_children": 1,
                "local_silhouette": np.nan,
                "local_stability_ari": np.nan,
                "inertia_reduction": np.nan
            })

            return [member_indices]

        # Chooses the valid subdivision with the
        # highest local silhouette
        best_candidate = max(
            accepted_candidates,
            key=lambda candidate:
                candidate["silhouette"]
        )

        number_of_children = (
            best_candidate["n_children"]
        )

        best_labels = (
            best_candidate["labels"]
        )

        split_log.append({
            "path": path,
            "depth": depth,
            "parent_size": number_of_members,
            "accepted": True,
            "reason": "stable_substructure",
            "n_children": number_of_children,
            "local_silhouette":
                best_candidate["silhouette"],
            "local_stability_ari":
                best_candidate["stability_ari"],
            "inertia_reduction":
                best_candidate["inertia_reduction"]
        })

        final_groups = []

        for child_id in range(
            number_of_children
        ):

            child_indices = member_indices[
                best_labels == child_id
            ]

            child_path = (
                f"{path}.{child_id + 1}"
            )

            child_seed = (
                base_seed
                + 1000 * (child_id + 1)
                + 10000 * (depth + 1)
            )

            final_groups.extend(
                structurally_split_cluster(
                    member_indices=child_indices,
                    features=features,
                    silhouette_threshold=(
                        silhouette_threshold
                    ),
                    base_seed=child_seed,
                    split_log=split_log,
                    depth=depth + 1,
                    path=child_path
                )
            )

        return final_groups


    # ============================================================
    # CREATES THE INITIAL K-MEANS PARTITION
    # ============================================================

    number_of_geometries = len(
        structures
    )

    if recursive_base_n_clusters >= number_of_geometries:
        raise ValueError(
            "recursive_base_n_clusters must be smaller "
            "than the number of geometries."
        )

    base_model = KMeans(
        n_clusters=recursive_base_n_clusters,
        random_state=random_seed,
        n_init=kmeans_n_init
    )

    base_labels = base_model.fit_predict(
        soap_feats_kpca
    )

    base_groups = [
        np.where(
            base_labels == cluster_id
        )[0]
        for cluster_id in range(
            recursive_base_n_clusters
        )
    ]


    # ============================================================
    # APPLIES RECURSIVE CLUSTERING
    # ============================================================

    recursive_log = []
    final_groups = []

    for cluster_id, group in enumerate(
        base_groups
    ):

        final_groups.extend(
            structurally_split_cluster(
                member_indices=group,
                features=soap_feats_kpca,
                silhouette_threshold=(
                    structural_silhouette_threshold
                ),
                base_seed=(
                    random_seed
                    + cluster_id * 100
                ),
                split_log=recursive_log,
                depth=0,
                path=f"base_{cluster_id + 1}"
            )
        )


    # SORTS FINAL CLUSTERS FROM LARGEST TO SMALLEST
    final_groups = sorted(
        final_groups,
        key=len,
        reverse=True
    )

    number_of_final_clusters = len(
        final_groups
    )


    # CREATES ZERO-BASED LABELS
    final_labels = np.empty(
        number_of_geometries,
        dtype=int
    )

    for cluster_id, group in enumerate(
        final_groups
    ):
        final_labels[group] = cluster_id


    final_cluster_sizes = np.bincount(
        final_labels,
        minlength=number_of_final_clusters
    )


    # CALCULATES THE GLOBAL SILHOUETTE
    final_silhouette = silhouette_score(
        soap_feats_kpca,
        final_labels
    )


    print()
    print("Recursive clustering results")
    print("============================")

    print(
        f"Number of clusters: "
        f"{number_of_final_clusters}"
    )

    print(
        f"Cluster sizes: "
        f"{final_cluster_sizes.tolist()}"
    )

    print(
        f"Smallest cluster: "
        f"{final_cluster_sizes.min()} geometries"
    )

    print(
        f"Largest cluster: "
        f"{final_cluster_sizes.max()} geometries"
    )

    print(
        f"Global silhouette score: "
        f"{final_silhouette:.6f}"
    )


    # %%
    ######################################
    ####### FIXED-BUDGET SELECTION #######
    ######################################

    def allocate_selection_budget(
        cluster_sizes,
        total_budget
    ):

        cluster_sizes = np.asarray(
            cluster_sizes,
            dtype=int
        )

        number_of_clusters = len(
            cluster_sizes
        )

        number_of_geometries = int(
            cluster_sizes.sum()
        )

        if total_budget < number_of_clusters:
            raise ValueError(
                f"selection_budget={total_budget} is smaller "
                f"than the number of clusters "
                f"({number_of_clusters})."
            )

        if total_budget > number_of_geometries:
            raise ValueError(
                f"selection_budget={total_budget} exceeds "
                f"the number of geometries "
                f"({number_of_geometries})."
            )

        # Guarantees at least one geometry per cluster
        allocation = np.ones(
            number_of_clusters,
            dtype=int
        )

        proportional_target = (
            total_budget
            * cluster_sizes
            / number_of_geometries
        )

        while allocation.sum() < total_budget:

            available_clusters = np.where(
                allocation < cluster_sizes
            )[0]

            if available_clusters.size == 0:
                raise RuntimeError(
                    "The complete selection budget could "
                    "not be allocated."
                )

            deficits = (
                proportional_target[
                    available_clusters
                ]
                - allocation[
                    available_clusters
                ]
            )

            selected_cluster = (
                available_clusters[
                    np.argmax(deficits)
                ]
            )

            allocation[selected_cluster] += 1

        return allocation


    selection_allocation = (
        allocate_selection_budget(
            final_cluster_sizes,
            selection_budget
        )
    )


    # CALCULATES CENTROIDS AND SELECTS
    # THE CLOSEST GEOMETRIES
    selected_by_cluster = {}
    distance_to_centroid = np.empty(
        number_of_geometries,
        dtype=float
    )

    selection_rank = np.zeros(
        number_of_geometries,
        dtype=int
    )

    for cluster_id in range(
        number_of_final_clusters
    ):

        member_indices = np.where(
            final_labels == cluster_id
        )[0]

        cluster_features = soap_feats_kpca[
            member_indices
        ]

        centroid = np.mean(
            cluster_features,
            axis=0
        )

        distances = np.linalg.norm(
            cluster_features - centroid,
            axis=1
        )

        sorted_local_indices = np.argsort(
            distances
        )

        number_to_select = int(
            selection_allocation[
                cluster_id
            ]
        )

        selected_local_indices = (
            sorted_local_indices[
                :number_to_select
            ]
        )

        selected_indices = member_indices[
            selected_local_indices
        ]

        selected_by_cluster[
            cluster_id
        ] = selected_indices

        distance_to_centroid[
            member_indices
        ] = distances

        for rank, geometry_index in enumerate(
            selected_indices,
            start=1
        ):
            selection_rank[
                geometry_index
            ] = rank


    selected_indices = np.sort(
        np.concatenate(
            list(
                selected_by_cluster.values()
            )
        )
    )

    selected_index_set = set(
        selected_indices.tolist()
    )

    if len(selected_indices) != selection_budget:
        raise RuntimeError(
            f"The selection produced "
            f"{len(selected_indices)} geometries; "
            f"expected {selection_budget}."
        )


    print()
    print("Geometry selection")
    print("==================")

    print(
        f"Selection budget: "
        f"{selection_budget}"
    )

    print(
        f"Selected geometries: "
        f"{len(selected_indices)}"
    )

    print(
        f"Allocation by cluster: "
        f"{selection_allocation.tolist()}"
    )


    # %%
    ######################################
    ####### OUTPUT FILES #################
    ######################################

    os.makedirs(
        output_directory,
        exist_ok=True
    )


    # PREVENTS OLD GEOMETRY DIRECTORIES FROM
    # BEING SILENTLY MIXED WITH THE NEW SELECTION
    existing_geometry_directories = [
        directory_name
        for directory_name in os.listdir(
            output_directory
        )
        if (
            re.fullmatch(
                r"Geom\d+",
                directory_name
            )
            and os.path.isdir(
                os.path.join(
                    output_directory,
                    directory_name
                )
            )
        )
    ]

    if existing_geometry_directories:
        raise FileExistsError(
            f"The output directory '{output_directory}' "
            "already contains geometry directories. "
            "Move or remove them before creating a "
            "new selection."
        )


    # SAVES THE COMPLETE CLUSTER MAPPING
    mapping_file = os.path.join(
        output_directory,
        f"ClusterMapping_{job_name}.csv"
    )

    with open(
        mapping_file,
        "w",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "geometry_index",
            "directory",
            "cluster",
            "cluster_size",
            "cluster_weight",
            "distance_to_centroid",
            "selected",
            "selection_rank",
            "representative_weight"
        ])

        for array_index in range(
            number_of_geometries
        ):

            cluster_id = int(
                final_labels[array_index]
            )

            cluster_size = int(
                final_cluster_sizes[
                    cluster_id
                ]
            )

            number_selected_in_cluster = int(
                selection_allocation[
                    cluster_id
                ]
            )

            is_selected = (
                array_index
                in selected_index_set
            )

            cluster_weight = (
                cluster_size
                / number_of_geometries
            )

            if is_selected:
                representative_weight = (
                    cluster_weight
                    / number_selected_in_cluster
                )
            else:
                representative_weight = 0.0

            writer.writerow([
                geometry_indices[array_index],
                dirs[array_index],
                cluster_id + 1,
                cluster_size,
                cluster_weight,
                distance_to_centroid[array_index],
                is_selected,
                (
                    selection_rank[array_index]
                    if is_selected
                    else ""
                ),
                representative_weight
            ])


    # SAVES THE RECURSION LOG
    recursive_log_file = os.path.join(
        output_directory,
        f"RecursiveClusteringLog_{job_name}.csv"
    )

    if recursive_log:

        log_columns = list(
            recursive_log[0].keys()
        )

        with open(
            recursive_log_file,
            "w",
            newline=""
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=log_columns
            )

            writer.writeheader()
            writer.writerows(
                recursive_log
            )


    # COPIES ONLY THE SELECTED GEOMETRY DIRECTORIES
    for array_index in selected_indices:

        source_directory = dirs[
            array_index
        ]

        destination_directory = os.path.join(
            output_directory,
            os.path.basename(
                source_directory
            )
        )

        shutil.copytree(
            source_directory,
            destination_directory
        )


    print()
    print(
        f"Cluster mapping saved to: "
        f"{mapping_file}"
    )

    print(
        f"Recursion log saved to: "
        f"{recursive_log_file}"
    )

    print(
        f"Selected directories copied to: "
        f"{output_directory}"
    )


    # %%
    ######################################
    ####### CLUSTERING PLOT ##############
    ######################################

    figure, axes = plt.subplots(
        1,
        2,
        figsize=clustering_figure_size,
        layout="constrained"
    )


    # ORIGINAL KPCA PROJECTION
    axes[0].scatter(
        soap_feats_kpca[:, 0],
        soap_feats_kpca[:, 1],
        color="black",
        alpha=0.55,
        s=clustering_point_size
    )

    axes[0].set_xlabel(
        "Kernel principal component 1",
        fontsize=24
    )

    axes[0].set_ylabel(
        "Kernel principal component 2",
        fontsize=24
    )

    axes[0].set_title(
        "SOAP representation",
        fontsize=24
    )

    axes[0].tick_params(
        axis="both",
        labelsize=18
    )


    # FINAL CLUSTERS
    cluster_plot = axes[1].scatter(
        soap_feats_kpca[:, 0],
        soap_feats_kpca[:, 1],
        c=final_labels + 1,
        cmap="turbo",
        s=35,
        alpha=0.70,
        vmin=0.5,
        vmax=number_of_final_clusters + 0.5
    )


    # HIGHLIGHTS THE SELECTED GEOMETRIES
    axes[1].scatter(
        soap_feats_kpca[
            selected_indices,
            0
        ],
        soap_feats_kpca[
            selected_indices,
            1
        ],
        facecolors="none",
        edgecolors="black",
        linewidths=1.5,
        s=clustering_selected_point_size,
        marker="o",
        label="Selected geometries"
    )

    axes[1].set_xlabel(
        "Kernel principal component 1",
        fontsize=24
    )

    axes[1].set_ylabel(
        "Kernel principal component 2",
        fontsize=24
    )

    axes[1].set_title(
        "Recursive clustering\n"
        f"Silhouette score: "
        f"{final_silhouette:.3f}",
        fontsize=24
    )

    axes[1].tick_params(
        axis="both",
        labelsize=18
    )

    axes[1].legend(
        fontsize=16,
        loc="best"
    )


    colorbar = figure.colorbar(
        cluster_plot,
        ax=axes[1]
    )

    colorbar.set_label(
        "Cluster",
        fontsize=20
    )

    colorbar.ax.tick_params(
        labelsize=14
    )



    clustering_plot_file = os.path.join(
        output_directory,
        f"Clustering_{job_name}.pdf"
    )

    figure.savefig(
        clustering_plot_file,
        dpi=clustering_plot_dpi,
        bbox_inches="tight"
    )

    plt.show()


    print(
        f"Clustering plot saved to: "
        f"{clustering_plot_file}"
    )


def main() -> int:
    try:
        arguments = parse_arguments()
        run(arguments)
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
