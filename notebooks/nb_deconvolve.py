import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")

with app.setup:
    import datetime
    from pathlib import Path

    import holoviews as hv
    import hvplot.xarray  # noqa: F401
    import marimo as mo

    from maldi_deconv.deconvolution import (
        deconvolute_dataset,
        load_decay_profile,
    )
    from maldi_deconv.imzml_io import (
        DATAARRAY_EXTENSIONS,
        load_dataarray,
        pixel_sizes,
        save_dataarray,
    )
    from maldi_deconv.plotting import image_comparison_layout
    from maldi_deconv.psf_generator import MaldiPSFGenerator


@app.cell
def _():
    mo.md(r"""
    # Welcome!

    ## This notebook serves the purpose of simulating the beam profile and performing deconvolution.
    """)
    return


@app.cell
def _():
    parameters_form = (
        mo.md(r"""
        ## please insert the setup parameters below:

        | Parameter | Value |
        | ---: | :--- |
        | **Laser Diameter size** (measured at $1/e^2$): | `{laser_diameter}` $μm$ |
        | **Scanning Step Size:** | `{step_size}` $μm$ |
        | **Decay Profile** over multiple passes: | {decay_csv} *the file should contain either 2 columns (\#pass, average intensity) or 1 column (avg intensity). With or without headers can be accepted.*|
        | PSF Kernel Size: | `{kernel_size}` $px$ |
        | Scanning Direction: | `{scan_dir}` |
        | Simulation method: | `{sim_method}` |
        | Decay model: | `{decay_model}` |
        | Richardson-Lucy iterations: | `{num_iterations}` |


    """)
        .batch(
            laser_diameter=mo.ui.text(value="4"),
            step_size=mo.ui.text(value="1.3"),
            kernel_size=mo.ui.text(value="3"),
            num_iterations=mo.ui.number(value=25, start=1, step=1),
            decay_csv=mo.ui.file(filetypes=[".csv"], kind="button"),
            scan_dir=mo.ui.dropdown(
                options={
                    "Top-Left → Bottom-Right": "tl_br",
                    "Bottom-Left → Top-Right": "bl_tr",
                },
                value="Top-Left → Bottom-Right",
            ),
            decay_model=mo.ui.dropdown(
                options={
                    "Exponential": "exponential",
                    "Linear Interpolation": "interpolation",
                },
                value="Exponential",
            ),
            sim_method=mo.ui.dropdown(
                options={
                    "Beam Profile Reconstruction": "beam_profile",
                    "Geometric Approximation": "geometric",
                },
                value="Beam Profile Reconstruction",
            ),
        )
        .form(show_clear_button=True)
    )

    parameters_form
    return (parameters_form,)


@app.cell
def _(parameters_form):
    mo.stop(not parameters_form.value)

    # Build straight from the form; MaldiPSFGenerator's own __post_init__
    # validation (and the CSV loader) report whatever is wrong.
    try:
        if not parameters_form.value["decay_csv"]:
            raise ValueError("Please upload a Decay Profile CSV file.")

        decay_df, csv_error = load_decay_profile(
            parameters_form.value["decay_csv"][0]
        )
        if csv_error:
            raise ValueError(f"CSV Error: {csv_error}")

        decay_errors = (
            decay_df["error"].to_list()
            if "error" in decay_df.columns
            else None
        )
        maldi_psf = MaldiPSFGenerator(
            laser_diameter_um=float(parameters_form.value["laser_diameter"]),
            step_size_um=float(parameters_form.value["step_size"]),
            kernel_size=int(parameters_form.value["kernel_size"]),
            scan_direction=parameters_form.value["scan_dir"],
            decay_factors=decay_df["intensity"].to_list(),
            decay_errors=decay_errors,
            decay_model=parameters_form.value["decay_model"],
            method=parameters_form.value["sim_method"],
            sim_res_um=0.01,
        )
        maldi_psf_ds = maldi_psf.to_xarray(fov_only=False)
    except (ValueError, TypeError) as e:
        mo.stop(True, mo.callout(str(e), kind="danger"))

    mo.callout("Ok!", kind="success")
    return maldi_psf, maldi_psf_ds


@app.cell
def _(maldi_psf_ds):
    decay_plot = maldi_psf_ds.decay_measured.hvplot.scatter(
        x="PASS_IDX", label="Measured", color="black", size=50
    )

    if "decay_errors" in maldi_psf_ds:
        _err_data = {
            "PASS_IDX": maldi_psf_ds.PASS_IDX.values,
            "intensity": maldi_psf_ds.decay_measured.values,
            "error": maldi_psf_ds.decay_errors.values,
        }
        _err_bars = hv.ErrorBars(
            _err_data, kdims="PASS_IDX", vdims=["intensity", "error"]
        ).opts(color="black", line_width=1.5)
        decay_plot = decay_plot * _err_bars

    if "decay_fit" in maldi_psf_ds:
        fit_line = maldi_psf_ds.decay_fit.hvplot.line(
            x="PASS_IDX_FIT", color="red", label="Fit", line_width=2
        )
        decay_plot = decay_plot * fit_line

    decay_plot.opts(
        title="Signal Decay Profile",
        width=600,
        height=400,
        legend_position="top_right",
        show_grid=True,
    )
    return


@app.cell
def _(maldi_psf_ds):
    _plot_configs = {
        "spatial_profile": ("1. Beam Spatial Profile", "Blues"),
        "dose_map": ("2. Accumulated Dose", "Oranges"),
        "decay_map": ("3. Decay Map (Damage)", "Viridis"),
        "final_signal": ("4. Final Emitted Signal", "Greens"),
    }

    _plots = []

    for _var, (_title, _cmap) in _plot_configs.items():
        _tmp = maldi_psf_ds[_var].hvplot.image(
            title=_title,
            cmap=_cmap,
            aspect="square",
            data_aspect=1,
            frame_height=250,
            rasterize=True,
            hover=True,
            hover_tooltips=[_var],
            toolbar=None,
        )
        _plots.append(_tmp)

    image_comparison_layout(
        _plots,
        cols=2,
        opts_group="Image",
        invert_yaxis=True,
        shared_axes=True,
        title="Simulation Maps (Fine Grid)",
    )
    return


@app.cell
def _(maldi_psf_ds):
    _plot_configs = {
        "spatial_kernel": ("A. Spatial Component", "Blues"),
        "pass_map": ("B. Exposure (Pass Map)", "Oranges"),
        "final_signal_kernel": ("C. Final PSF Kernel", "Greens"),
    }

    _plots = []

    for _var, (_title, _cmap) in _plot_configs.items():
        _da = maldi_psf_ds[_var].rename("val")

        _img = _da.hvplot.image(
            x="X_KERNEL",
            y="Y_KERNEL",
            title=_title,
            cmap=_cmap,
            frame_width=250,
            frame_height=250,
            colorbar=True,
            hover=True,
            hover_tooltips=["val"],
        )

        _lbl = _da.round(2).hvplot.labels(
            x="X_KERNEL", y="Y_KERNEL", hover=False
        )

        _plots.append(_img * _lbl)

    image_comparison_layout(
        _plots,
        cols=3,
        opts_group="Overlay",
        invert_yaxis=True,
        shared_axes=False,
        title="Output Kernels (Coarse Grid)",
    )
    return


@app.cell
def _():
    widget_selected_dir = mo.ui.file_browser(
        multiple=False,
        selection_mode="all",
        filetypes=DATAARRAY_EXTENSIONS,
        initial_path=mo.notebook_dir().parent,
        restrict_navigation=False,
    )
    mo.vstack(
        [
            mo.md("# Select the original data (`.ome.zarr` store):"),
            widget_selected_dir,
        ]
    )
    return (widget_selected_dir,)


@app.cell
def _(parameters_form, widget_selected_dir):
    mo.stop(
        not parameters_form.value,
        mo.md("Submit the setup parameters above first.").callout(kind="warn"),
    )
    mo.stop(
        len(widget_selected_dir.value) != 1,
        mo.md("Select an `.ome.zarr` store above.").callout(kind="warn"),
    )

    input_store = Path(widget_selected_dir.value[0].path)
    original_xr = load_dataarray(input_store).chunk({"M_Z": 1, "Y": -1, "X": -1})

    _sim_pixel_size = float(parameters_form.value["step_size"])
    _image_pixel_size = pixel_sizes(original_xr)[1]
    mo.stop(
        abs(_image_pixel_size - _sim_pixel_size) > 1e-6,
        mo.md(
            f"""The pixel sizes do *not* match, so deconvolution is skipped.

            **Image**: {_image_pixel_size} µm

            **Simulation (step size)**: {_sim_pixel_size} µm
            """
        ).callout(kind="danger"),
    )

    mo.md(f"Loaded `{input_store.name}`.").callout(kind="success")
    return input_store, original_xr


@app.cell
def _(maldi_psf_ds, original_xr, parameters_form):
    result_xr = deconvolute_dataset(
        original_xr,
        kernel=maldi_psf_ds.final_signal_kernel.values,
        num_iterations=int(parameters_form.value["num_iterations"]),
    )
    return (result_xr,)


@app.cell
def _(result_xr):
    _preview = result_xr.hvplot.image(
        x="X",
        y="Y",
        data_aspect=1,
        cmap="magma",
        flip_yaxis=True,
        responsive=True,
        min_height=300,
        widget_location="top_left",
    )

    mo.output.append(mo.md("## Preview"))
    mo.output.append(_preview)
    return


@app.cell
def _(result_xr):
    mo.stop(result_xr is None)

    export_button = mo.ui.run_button(label="Export")

    mo.vstack(
        [
            mo.md(
                "### Press the following button to save the deconvolved results"
            ),
            export_button,
        ]
    )
    return (export_button,)


@app.cell
def _(export_button, input_store, maldi_psf, result_xr):
    mo.stop(not export_button.value)

    with mo.status.spinner(
        title="Saving...", subtitle="This should take 1-2 minutes"
    ):
        out_dir = input_store.parent.parent / (
            "deconvolved_"
            + datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        )
        out_dir.mkdir(exist_ok=True, parents=True)

        # Base output name: the input store's name minus the suffixes the
        # extract notebook appended (e.g. "X.imzml_original.ome.zarr" -> "X.imzml").
        _base_name = input_store.name.removesuffix(".ome.zarr").removesuffix(
            "_original"
        )

        # Only the (tiny) constructor params + coarse kernels are persisted
        # -- MaldiPSFGenerator.save (see its docstring) skips the fine-grid
        # simulation arrays entirely since they're deterministically
        # re-derivable from these params alone.
        maldi_psf.save(
            out_dir / f"{_base_name}_simulation_data.json",
        )

        save_dataarray(
            result_xr,
            out_dir / f"{_base_name}_deconvolved.ome.zarr",
        )

    mo.output.append(
        mo.md(f"""
            Congratulations! 🎉

            All your files are saved in:

            `{out_dir}`

        """).callout(kind="success")
    )
    return


if __name__ == "__main__":
    app.run()
