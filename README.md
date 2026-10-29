# VCMC terminal workflow

This directory contains terminal versions of the VCMC workflow:

- `generate_sampling.py`: generates a complete finite-temperature harmonic
  ensemble from a VASP `POSCAR` and phonons `OUTCAR`; every positive
  non-acoustic mode is sampled independently in every geometry;
 
- `cluster_geometries.py`: applies SOAP/KPCA recursive clustering and selects some representative geometries;

- `plot_spectra.py`: final average spectra plotter; reads only the selected spectra;

- `validate_spectra.py`: compares the clustered average spectra, all
   sampled geometries spectra, and 20 random selections with the same fixed budget;
  
- `parameter_tests.ipynb`: optional, editable notebook containing the complete
  clustering-parameter validation suite;
  
- `parameter_tests.py`: terminal runner for the complete optional parameters test;

- `vcmc`: opens the interactive menu or runs one stage directly.



## Installation

Use Python 3.10 or newer. From this directory, install the dependencies:

```
$ python3 -m pip install -r requirements.txt
```

From the program folder, you can open the menu with:

```
$ python3 vcmc
```

To make `vcmc` available as a command for the current user:

```
$ python3 install_vcmc.py
```

If the installer reports that `~/.local/bin` is not in `PATH`, add this line to the shell configuration file:

```
$ export PATH="$HOME/.local/bin:$PATH"
```

Once installed, you can call the program by simply typing:

```
$ vcmc
```

## Usage

The interactive menu is:

```
VCMC
====
1. Generate sampling
2. Apply clustering
3. Plot spectra
4. Validate spectral sampling
5. Run full parameter-test suite (slow)
6. Help
0. Exit
```

Every stage can also be called directly:

```
$ vcmc sample
$ vcmc cluster
$ vcmc plot
$ vcmc validate
$ vcmc tests
$ vcmc help
```

The interactive `Help` option and the `vcmc help` command describe the working
directory and required files for every stage.

When `vcmc sample` starts, it asks for the number of geometries and the random
seed. Press Enter at the geometry prompt to use 500. Press Enter at the seed
prompt to generate a new seed automatically; VCMC prints the generated seed so
the same sampling can be reproduced later.

VCMC uses the directory from which it is invoked as the working directory. To use another directory:

```
$ vcmc cluster --working-directory /path/to/calculation
```

The scientific parameters remain at the beginning of each corresponding Python file. The clustering program contains the parameter combination selected by the validation workflow.



## Expected files

- Sampling: `POSCAR` and a VASP phonon `OUTCAR` in the working directory.
  The interactive default is 500 geometries at 300 K, with a newly generated
  random seed when none is entered, a discarded Boltzmann tail below
  `1e-6` per mode, and a six-sigma normal-coordinate interval. The equilibrium
  and distorted structures are written as `POSCAR.vasp`. As in the reference
  notebook, the program also writes `DEBUG.txt` and the accumulating sampling
  diagnostic as `harmonic_sampling_500_geometries.html`, `.png`, and `.pdf`.
  If a different number of samples is requested, that number is used in the
  three diagnostic filenames. Advanced users may pass `--skip-diagnostics` to
  `generate_sampling.py` directly when these files are not needed.

- Clustering: the same `GeomInit/GeomN/POSCAR` or `POSCAR.vasp` hierarchy.

- Final plotting:`AcopVib/ClusterMapping_<job_name>.csv` plus `imag.dat` only for 
  each selected geometry copied into `AcopVib/GeomN`. The program asks for the minimum 
  and maximum energy and intensity shown in the plots. Pressing Enter without
  supplying values uses the complete ranges present in the spectral data, so
  the complete spectrum is plotted.

- Spectrum preparation: every spectrum read by VCMC must be named `imag.dat`
  and placed inside its corresponding `GeomN` directory. The auxiliary optional
  `plot.sh` script converts the spectral output to the `imag.dat` format
  required by VCMC. 

- \validation (`vcmc validate`): the same selected files plus all
  `GeomInit/GeomN/imag.dat` files. By default it checks for all spectra 
  and a fixed selection budget.

- Parameter testing (`vcmc tests`): `GeomInit/GeomN/POSCAR` for every
  structural test and `GeomInit/GeomN/imag.dat` for the spectral-validation
  stages. It runs the complete suite and can therefore be substantially more
  expensive than `vcmc cluster`. Its CSV results are written in the working
  directory and its figures in `AcopVib/ParameterTestFigures`. Advanced users
  can edit and run `parameter_tests.ipynb` directly instead.

All programs use Matplotlib's portable math text by default, so a LaTeX
installation is not required. Set `VCMC_USE_LATEX=1` to enable LaTeX rendering
when a complete TeX installation is available. Set `VCMC_DEBUG=1` to display a
complete traceback from the converted analysis programs.



## Spectral averages

`vcmc plot` calculates the population-weighted spectrum from the selected
geometries using the `representative_weight` column written by the clustering
stage. The complete numerical average is written to

`AcopVib/WeightedAverageSpectrum_<job_name>.csv`, with energy in the first
column and the averaged imaginary dielectric function in the second. This file
always contains the complete calculated energy grid, independently of the
energy interval chosen for the figures.

`vcmc validate` uses the average of all spectra as its reference. It repeats
the random selection 20 times without replacement. The random line is the mean
of the 20 subset-average spectra, and the shaded region is one standard
deviation between those 20 averages. It also writes the sampled geometry lists
and the MAE, RMSE, relative RMSE, and maximum absolute error to CSV files.
