import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")

with app.setup:
    import datetime

    import hvplot.xarray  # noqa: F401
    import marimo as mo
    import numpy as np
    from bioio import BioImage

    from maldi_deconv.imzml_io import (
        parse_mz_csv,
        pixel_sizes,
        read_imzml_to_xarray,
        save_dataarray,
    )


@app.cell
def _():
    mo.md(r"""
    # Welcome!

    ## This notebook serves the purpose of extracting data from a `imzML` file to an OME-Zarr (`.ome.zarr`) file which can be processed later (deconvolution or visualization)
    """)
    return


@app.cell
def _():
    widget_selected_file = mo.ui.file_browser(
        initial_path=mo.notebook_dir().parent,
        filetypes=[".imzml"],
        multiple=False,
        restrict_navigation=False,
    )
    mo.vstack([mo.md("# Select `imzml` file"), widget_selected_file])
    return (widget_selected_file,)


@app.cell
def _(widget_selected_file):
    filepath = None
    if len(widget_selected_file.value) == 1:
        filepath = widget_selected_file.value[0].path

    if filepath:
        mo.output.append(
            mo.md(
                f"""Correctly loaded `{filepath}` from

            `{filepath.parent}` """
            ).callout(kind="success")
        )
    return (filepath,)


@app.cell
def _(filepath):
    mo.stop(not filepath)

    mo.md("# Select m/z values to export")
    return


@app.cell
def _():
    _tol_steps = np.round(
        np.r_[
            1e-3:1e-2:1e-3, 1e-2:1e-1:1e-2, 1e-1:1.1:1e-1, 1:11:1, 10:110:10
        ],
        decimals=3,
    )

    text_single_mz = mo.ui.text(kind="text", label="Single m/z:")

    slider_tol = mo.ui.slider(
        steps=_tol_steps, value=0.0050, show_value=True, label="Tolerance"
    )

    widget_csv_upload = mo.ui.file(
        filetypes=[".csv"],
        kind="button",
        multiple=False,
    )

    widget_use_folder_csv = mo.ui.run_button(
        label="Use CSV from selected file folder"
    )

    _instructions = mo.md(
        """

        ---

        Click the button below and select a single .csv file.

        The file must contain m/z values in a single column, have no header, and use a dot (`.`) as the decimal separator.


        """
    )

    widget_tab_mz = mo.ui.tabs(
        tabs={
            "Multiple m/z": mo.vstack(
                [
                    slider_tol,
                    _instructions,
                    widget_csv_upload,
                    mo.md(
                        "--- \n Or automatically use the only `.csv` in the same folder as the selected `.imzml` file:"
                    ),
                    widget_use_folder_csv,
                ],
                heights="equal",
            ),
            "Single m/z": mo.vstack([slider_tol, text_single_mz]),
        }
    )

    widget_tab_mz
    return (
        slider_tol,
        text_single_mz,
        widget_csv_upload,
        widget_tab_mz,
        widget_use_folder_csv,
    )


@app.cell
def _(filepath):
    _pps = BioImage(filepath).physical_pixel_sizes if filepath else None
    pixel_size_missing = _pps is not None and (
        _pps.X is None or _pps.Y is None
    )
    return (pixel_size_missing,)


@app.cell
def _(pixel_size_missing):
    pixel_size_input = mo.ui.text(
        label="Pixel size (µm)", placeholder="e.g. 10"
    )

    mo.vstack(
        [
            mo.md(
                "**No pixel size found in the imzML metadata.** "
                "Enter it below (µm; square pixels assumed)."
            ).callout(kind="warn"),
            pixel_size_input,
        ]
    ) if pixel_size_missing else None
    return (pixel_size_input,)


@app.cell
def _(filepath, widget_csv_upload, widget_use_folder_csv):
    mz_list_from_csv = None
    mz_csv_source = None

    if widget_use_folder_csv.value:
        if filepath is None:
            mo.output.append(
                mo.md("Select an `.imzml` file first.").callout(kind="warn")
            )
        else:
            _csv_candidates = sorted(filepath.parent.glob("*.csv"))

            if len(_csv_candidates) == 1:
                try:
                    mz_list_from_csv = parse_mz_csv(_csv_candidates[0])
                    mz_csv_source = _csv_candidates[0].name
                    mo.output.append(
                        mo.md(
                            f"Using CSV from folder: `{mz_csv_source}`"
                        ).callout(kind="success")
                    )
                except Exception as e:  # noqa: BLE001 - shown to the user
                    mo.output.append(
                        mo.md(
                            f"Error reading CSV `{_csv_candidates[0].name}`: `{e}`"
                        ).callout(kind="danger")
                    )
            elif len(_csv_candidates) == 0:
                mo.output.append(
                    mo.md(
                        f"No `.csv` file found in `{filepath.parent}`."
                    ).callout(kind="warn")
                )
            else:
                _names = ", ".join(_p.name for _p in _csv_candidates)
                mo.output.append(
                    mo.md(
                        "Expected exactly one `.csv` in the selected file folder, "
                        f"but found `{len(_csv_candidates)}`: `{_names}`"
                    ).callout(kind="warn")
                )

    if len(widget_csv_upload.value) == 1:
        try:
            mz_list_from_csv = parse_mz_csv(
                widget_csv_upload.value[0].contents
            )
            mz_csv_source = widget_csv_upload.value[0].name

        except Exception as e:  # noqa: BLE001 - shown to the user
            mo.output.append(
                mo.md(f"Error reading CSV: `{e}`").callout(kind="danger")
            )
            mz_list_from_csv = None
            mz_csv_source = None
    return mz_csv_source, mz_list_from_csv


@app.cell
def _(
    mz_csv_source,
    mz_list_from_csv,
    slider_tol,
    text_single_mz,
    widget_tab_mz,
):
    m_z_values = []
    tolerance = slider_tol.value

    if widget_tab_mz.value == "Single m/z":
        try:
            m_z_values = [float(text_single_mz.value)]
            mo.output.append(
                mo.md(
                    f"**Single m/z mode selected.** Processing: `{m_z_values[0]:.4f}`"
                ).callout(kind="success")
            )
        except ValueError:
            mo.output.append(
                mo.md(
                    "**Single m/z mode selected.** Enter a numeric m/z value "
                    "(dot as decimal separator)."
                ).callout(kind="warn")
            )

    elif widget_tab_mz.value == "Multiple m/z":
        if mz_list_from_csv:
            m_z_values = mz_list_from_csv
            _src = mz_csv_source or "uploaded CSV"
            mo.output.append(
                mo.md(
                    f"**Multiple m/z mode selected.** Found `{len(m_z_values)}` m/z values in `{_src}`."
                ).callout(kind="success")
            )
        else:
            mo.output.append(
                mo.md(
                    "**Multiple m/z mode selected, but no valid CSV file loaded.**"
                ).callout(kind="warn")
            )

    m_z_values = sorted(m_z_values)
    return m_z_values, tolerance


@app.cell
def _(filepath, m_z_values, pixel_size_input, pixel_size_missing, tolerance):
    mo.stop(
        not m_z_values,
        mo.md("**Waiting for valid m/z input...**").callout(kind="warn"),
    )

    _pixel_size = None
    if pixel_size_missing:
        mo.stop(
            not pixel_size_input.value.strip(),
            mo.md("**Enter the pixel size (µm) above.**").callout(kind="warn"),
        )
        _v = float(pixel_size_input.value)
        _pixel_size = (_v, _v)

    with mo.status.spinner(
        title="Loading...", subtitle="This will take 1-2 minutes"
    ):
        ion_image_xr = read_imzml_to_xarray(
            filepath, m_z_values, tolerance, pixel_size=_pixel_size
        )

    mo.md("# Preview")
    return (ion_image_xr,)


@app.cell
def _(ion_image_xr):
    _pixel_size_y, _pixel_size_x = pixel_sizes(ion_image_xr)

    ion_image_xr.hvplot.image(
        x="X",
        y="Y",
        aspect="equal",
        data_aspect=_pixel_size_y / _pixel_size_x,
        hover=True,
        robust=True,
        cmap="viridis",
    ).opts(toolbar=None)
    return


@app.cell
def _(ion_image_xr):
    _pixel_size_y, _pixel_size_x = pixel_sizes(ion_image_xr)

    if _pixel_size_x != _pixel_size_y:
        mo.output.append(mo.md("Pixels are not square").callout(kind="warn"))

    mo.output.append(
        mo.vstack(
            [
                mo.md("Please ***check*** the extracted parameters:"),
                mo.md(
                    f"""
            | Parameter | Value |
            | ---: | :--- |
            | $x$ pixel size: | ${_pixel_size_x} \\ μm$  |
            | $y$ pixel size: | ${_pixel_size_y} \\ μm$  |
            | min m/z : | {ion_image_xr.M_Z.values.min()} |
            | max m/z : | {ion_image_xr.M_Z.values.max()} |
        """
                ).center(),
            ],
            align="center",
            justify="center",
        ).callout(kind="warn")
    )
    return


@app.cell
def _(ion_image_xr):
    mo.stop(ion_image_xr is None)  # only offer export once data is loaded

    export_button = mo.ui.run_button(label="Export")
    mo.vstack([mo.md("### Press the following button to save"), export_button])
    return (export_button,)


@app.cell
def _(export_button, filepath, ion_image_xr):
    mo.stop(not export_button.value)

    out_dir = filepath.parent / (
        "original_" + datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    )
    out_dir.mkdir(exist_ok=True, parents=True)

    with mo.status.spinner(
        title="Saving...", subtitle="This should take 1-2 minutes"
    ):
        save_dataarray(
            ion_image_xr,
            out_dir / f"{filepath.name}_original.ome.zarr",
        )

    mo.md(f"""Saved original `{filepath.name}_original.ome.zarr` to:

    `{out_dir}`

    """).callout(kind="success")
    return


if __name__ == "__main__":
    app.run()
