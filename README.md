# MALDI Deconvolution

Richardson-Lucy deconvolution of oversampled MALDI imaging mass spectrometry
data, using a point spread function simulated from the laser beam profile and
the signal decay over repeated laser passes. The repository also contains
notebooks for registering MALDI images to microscopy (H&E, fluorescence) and
for evaluating the result.

Everything runs as [marimo](https://marimo.io/) notebooks; the shared code
lives in the `maldi_deconv` package under `src/`.

## Prerequisites

- **[uv](https://docs.astral.sh/uv/getting-started/installation/)**. It
  installs the right Python (3.13) and all dependencies from `uv.lock`.

  ```bash
  # macOS / Linux
  curl -LsSf https://astral.sh/uv/install.sh | sh
  # Windows
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```

- **Internet access on the first run of `nb_registration.py`.** Microscopy
  images are read with Bio-Formats (`bioio-bioformats`), which runs on the JVM.
  You do not need to install Java or Maven: on first use `bioio-bioformats`
  downloads a Java runtime and the Bio-Formats jars into a local cache, and
  later runs reuse them.

## Installation

```bash
git clone https://github.com/MMV-Lab/maldi-deconvolution.git
cd maldi-deconvolution
uv sync
```

`uv sync` creates `.venv/` and installs the dependencies together with the
`maldi_deconv` package (editable), so the notebooks work from any directory.

### Without uv

If you would rather use plain pip, you need Python 3.13 or newer.
`requirements.txt` pins the same versions as `uv.lock`. Run these from the
repository root:

```bash
python3.13 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt  # also installs maldi_deconv (editable)
```

After that, leave out the `uv run` prefix in the commands below (for example
`marimo edit notebooks`). To update `requirements.txt` after changing
dependencies, run `uv export --no-dev --no-hashes -o requirements.txt`.

## Running the notebooks

```bash
uv run marimo edit notebooks            # open the notebook browser (edit mode)
uv run marimo run notebooks/nb_deconvolve.py   # run one notebook as an app
```

All inputs are picked through file browsers inside the notebooks; nothing is
hardcoded to a particular machine.

## Workflow

### Core pipeline

| Step | Notebook | Input | Output |
|---|---|---|---|
| 1 | `nb_extract_data.py` | `.imzML` (+ `.ibd`), m/z list | `<name>_original.ome.zarr` |
| 2 | `nb_extract_decay_profile.py` | one `.imzML` per laser pass | `Decay_Profile.csv`, `multiple_passes_filtered.ome.zarr` |
| 3 | `nb_deconvolve.py` | original `.ome.zarr`, `Decay_Profile.csv`, instrument parameters | `<name>_deconvolved.ome.zarr`, `<name>_simulation_data.json` |
| 4 | `nb_visualize.py` | any `.ome.zarr` from steps 1–3 | SVG/PNG/TIFF exports, multichannel composites |

1. **Extract ion images** (`nb_extract_data.py`). Load an imzML file and
   extract ion images for one m/z value or for a list from a CSV (one value
   per line, no header, `.` as decimal separator), with a chosen tolerance.
   If the imzML has no pixel size you are asked for it.
2. **Decay profile** (`nb_extract_decay_profile.py`). Select the imzML files of
   repeated passes over the same region (file names must contain the pass
   number, e.g. `..._3pass.imzML` or `..._3p.imzML`). The notebook picks the
   strongest peaks, masks the tissue, and reports how intensity decays from
   pass to pass, plus how stable the relative intensities are.
3. **Deconvolve** (`nb_deconvolve.py`). Enter the laser diameter (1/e²), step
   size, kernel size, scan direction, decay CSV and number of iterations. The
   PSF is simulated on a fine grid and integrated onto the pixel grid, then
   Richardson-Lucy deconvolution is run on every ion image. All iterations are
   stored so you can choose the stopping point afterwards.
4. **Visualize** (`nb_visualize.py`). Browse m/z values and iterations, adjust
   contrast and colormap, export single images (SVG/PNG/TIFF with calibrated
   resolution for ImageJ/Fiji) or the whole cube, and build multichannel
   composites. Static images can be saved with right-click → *Save image as…*.

### Registration and analysis

| Notebook | Purpose |
|---|---|
| `nb_registration.py` | Landmark + intensity-based registration of a MALDI store to a microscopy image (RGB H&E or fluorescence). Landmarks can be saved to / loaded from JSON. Writes the registered MALDI and reference stores. |
| `nb_post_reg.py` | Evaluates a registration from `nb_registration.py`: m/z–reference correlation, mask/ROI-based metrics (ROC/PR, boundary F1, Hausdorff), radial and edge profiles, LSF FWHM — raw vs. deconvolved. |
| `nb_metrics.py` | No-reference and comparison metrics for deconvolution quality (sharpness, Gini, FRC, decorrelation, residuals, iteration sweep). |

### Instrument characterisation and figures

| Notebook | Purpose |
|---|---|
| `nb_beamprofile.py` | Fits a 2-D Gaussian to beam-profile camera images (`.cma`) to measure the laser diameter. |
| `nb_figures.py` | Figures used in the manuscript (decay curves for different laser energies, tissues, matrices and ion modes). Needs the corresponding data under a `DATA_DIR`. |

## Input formats

- **imzML**: continuous or processed imzML with its `.ibd` file.
- **Decay profile CSV**, with or without header: one column (mean intensity per
  pass), two columns (pass number, intensity) or three columns (pass number,
  intensity normalised to 1 at the first pass, error). `nb_extract_decay_profile.py`
  writes the three-column form, and the error column is used to weight the fit.
- **Landmarks JSON**: `[{"x": [...], "y": [...]}, {"x": [...], "y": [...]}]`,
  reference points first and MALDI points second, in µm.
- **Data stores**: everything intermediate is OME-Zarr (`.ome.zarr`), read and
  written with [bioio](https://github.com/bioio-devs/bioio).

## Project structure

```
├── notebooks/            marimo notebooks (see Workflow)
├── src/maldi_deconv/
│   ├── imzml_io.py             imzML → xarray, OME-Zarr read/write
│   ├── psf_generator.py        PSF simulation (beam profile / geometric, decay models)
│   ├── deconvolution.py        decay CSV loading, Richardson-Lucy on xarray (dask)
│   ├── decay_profile.py        tissue masks, per-pass statistics, decay fits
│   ├── beam_profile.py         .cma loading and 2-D Gaussian fit
│   ├── registration.py         SimpleITK registration helpers, masks
│   ├── registration_metrics.py metrics used after registration
│   ├── plotting.py             HoloViews helpers
│   └── visualization.py        colormaps, TIFF export
├── pyproject.toml
└── uv.lock
```

### PSF models

| Beam model | Description |
|---|---|
| `beam_profile` | Gaussian beam, $I(r) = e^{-2r^2/w_0^2}$. |
| `geometric` | Binary circular aperture; counts overlapping shots. Faster, useful as a baseline. |

| Decay model | Description |
|---|---|
| `exponential` | Fits $f(n) = a \cdot e^{-b n} + c$ to the measured per-pass intensities. |
| `interpolation` | Linear interpolation between measured points. |

## Data availability

The datasets used during development are not public yet and are available on
request.

## Development

```bash
uv run ruff check          # lint
uv run marimo check notebooks/*.py
```

## Citation

TBD

## License

BSD 3-Clause, see [LICENSE.md](LICENSE.md).
