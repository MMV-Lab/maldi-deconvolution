import marimo

__generated_with = "0.23.14"
app = marimo.App(width="columns")

with app.setup:
    import holoviews as hv
    import marimo as mo
    import numpy as np
    from holoviews import opts

    from maldi_deconv.beam_profile import (
        beam_diameter_stats,
        crop_around_peak,
        fit_gaussian2d,
        load_cma_images,
    )

    hv.extension("matplotlib")


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Welcome!

    ## This notebook serves the purpose of extracting the beam profile

    Select one or more `.cma` beam-camera images of the laser spot. Each image
    is cropped around its peak, the images are averaged, and a 2-D Gaussian is
    fitted to give the $1/e^2$ beam diameter.
    """)
    return


@app.cell
def _():
    widget_selected_file = mo.ui.file_browser(
        initial_path=mo.notebook_dir().parent,
        filetypes=[".cma"],
        multiple=True,
        restrict_navigation=False,
    )
    mo.vstack([mo.md("# Select `cma` files"), widget_selected_file])
    return (widget_selected_file,)


@app.cell
def _():
    x_pixel_size_input = mo.ui.number(
        value=0.230, start=0.001, step=0.001, label="Camera x pixel size (µm)"
    )
    y_pixel_size_input = mo.ui.number(
        value=0.540, start=0.001, step=0.001, label="Camera y pixel size (µm)"
    )
    mo.hstack([x_pixel_size_input, y_pixel_size_input], justify="start")
    return x_pixel_size_input, y_pixel_size_input


@app.cell
def _(widget_selected_file):
    path_list = sorted(i.path for i in widget_selected_file.value)
    mo.stop(
        not path_list,
        mo.md("Select at least one `.cma` file above.").callout(kind="warn"),
    )
    return (path_list,)


@app.cell
def _(path_list, x_pixel_size_input, y_pixel_size_input):
    xy_profiles_full = load_cma_images(
        path_list, x_pixel_size_input.value, y_pixel_size_input.value
    )
    xy_profiles = crop_around_peak(xy_profiles_full, window=20)
    return (xy_profiles,)


@app.cell
def _(xy_profiles):
    x_coords = xy_profiles.X.values
    y_coords = xy_profiles.Y.values
    X, Y = np.meshgrid(x_coords, y_coords)

    avg_img = xy_profiles.mean(dim="SAMPLE")
    std_img = xy_profiles.std(dim="SAMPLE")
    return X, Y, avg_img, std_img, x_coords, y_coords


@app.cell(column=1)
def _(avg_img, x_coords, y_coords):
    global_best_fit = fit_gaussian2d(x_coords, y_coords, avg_img.values)
    return (global_best_fit,)


@app.cell
def _(X, Y, avg_img, global_best_fit, std_img):
    _x_dim = hv.Dimension("x", label=r"x ($\mu$m)")
    _y_dim = hv.Dimension("y", label=r"y ($\mu$m)")

    # Peak location (the "maximum") in the original coordinate system
    _x_center = global_best_fit.x_mean.value
    _y_center = global_best_fit.y_mean.value

    # Original coordinate arrays (needed for indexing / evaluating the fit)
    _x_vals_orig = avg_img.X.values
    _y_vals_orig = avg_img.Y.values

    # Index of the slice through the peak
    _idx_x = np.abs(_x_vals_orig - _x_center).argmin()
    _idx_y = np.abs(_y_vals_orig - _y_center).argmin()

    # Shifted coordinates so the peak sits at (0, 0)
    _x_vals = _x_vals_orig - _x_center
    _y_vals = _y_vals_orig - _y_center

    # X-profile data (horizontal slice at y_center)
    _x_data_prof = avg_img.values[_idx_y, :]
    _x_err_prof = std_img.values[_idx_y, :]
    _x_fit_prof = global_best_fit(_x_vals_orig, _y_center)

    # Y-profile data (vertical slice at x_center)
    _y_data_prof = avg_img.values[:, _idx_x]
    _y_err_prof = std_img.values[:, _idx_x]
    _y_fit_prof = global_best_fit(_x_center, _y_vals_orig)

    # Main plot: averaged image + fit contours (peak-centred coordinates)
    _img = hv.Image(
        (_x_vals, _y_vals, avg_img.values),
        kdims=[_x_dim, _y_dim],
        vdims=["Intensity"],
    )
    _fit_img = hv.Image(
        (_x_vals, _y_vals, global_best_fit(X, Y)),
        kdims=[_x_dim, _y_dim],
        vdims=["Intensity"],
    )
    _contours = hv.operation.contours(_fit_img, levels=6)
    _main_plot = _img * _contours

    # Top pane: X-profile (data + errors + fit)
    _top_plot = (
        hv.Scatter((_x_vals, _x_data_prof), kdims=[_x_dim], vdims=["Intensity"])
        * hv.ErrorBars(
            (_x_vals, _x_data_prof, _x_err_prof),
            kdims=[_x_dim],
            vdims=["Intensity", "Error"],
        )
        * hv.Curve((_x_vals, _x_fit_prof), kdims=[_x_dim], vdims=["Intensity"])
    )

    # Right pane: Y-profile (data + errors + fit)
    _right_plot = (
        hv.Scatter((_y_vals, _y_data_prof), kdims=[_y_dim], vdims=["Intensity"])
        * hv.ErrorBars(
            (_y_vals, _y_data_prof, _y_err_prof),
            kdims=[_y_dim],
            vdims=["Intensity", "Error"],
        )
        * hv.Curve((_y_vals, _y_fit_prof), kdims=[_y_dim], vdims=["Intensity"])
    )

    layout = (_main_plot << _right_plot << _top_plot).opts(
        opts.Image(cmap="viridis"),
        opts.Contours(color="white", linewidth=1.5),
        opts.Scatter(color="black", marker="o"),
        opts.ErrorBars(color="black", linewidth=1),
        opts.Curve(color="red", linewidth=2),
        opts.AdjointLayout(),
    )

    hv.render(layout)
    return (layout,)


@app.cell
def _(layout):
    mo.stop(layout is None)

    export_button = mo.ui.run_button(label="Export beam profile (SVG)")
    export_button
    return (export_button,)


@app.cell
def _(export_button, layout, path_list):
    mo.stop(not export_button.value)

    _out_path = path_list[0].parent / "beam_profile.svg"
    hv.save(layout, _out_path, fmt="svg", dpi=1200)
    mo.md(f"Saved `{_out_path}`").callout(kind="success")
    return


@app.cell
def _(global_best_fit):
    _sig_x = global_best_fit.x_stddev.value
    _sig_y = global_best_fit.y_stddev.value

    mo.md(f"""
    ### Fit of the averaged beam image

    | Quantity | Value |
    | ---: | :--- |
    | x-direction $1/e^2$ diameter | {4 * _sig_x:.4f} µm |
    | y-direction $1/e^2$ diameter | {4 * _sig_y:.4f} µm |
    | Beam ellipticity (min σ / max σ) | {min(_sig_x, _sig_y) / max(_sig_x, _sig_y):.4f} |
    | Geometric-mean $1/e^2$ diameter | {4 * np.sqrt(_sig_x * _sig_y):.4f} µm |
    | Arithmetic-mean $1/e^2$ diameter | {2 * (_sig_x + _sig_y):.4f} µm |
    """)
    return


@app.cell(column=2)
def _(x_coords, xy_profiles, y_coords):
    fit_results = []

    for _sample_val in xy_profiles.SAMPLE.values:
        _fit = fit_gaussian2d(
            x_coords, y_coords, xy_profiles.sel(SAMPLE=_sample_val).values
        )

        fit_results.append(
            {
                "sample": _sample_val,
                "amplitude": _fit.amplitude.value,
                "x_mean": _fit.x_mean.value,
                "y_mean": _fit.y_mean.value,
                "x_stddev": _fit.x_stddev.value,
                "y_stddev": _fit.y_stddev.value,
            }
        )
    return (fit_results,)


@app.cell
def _(fit_results):
    df_sample_fits, beam_diameter_summary = beam_diameter_stats(fit_results)

    df_sample_fits
    return (beam_diameter_summary,)


@app.cell
def _(beam_diameter_summary):
    mo.md(f"""
    ### Per-image fits ($1/e^2$ diameter)

    - Value ± std = {beam_diameter_summary["mean"]:.4f} ± {beam_diameter_summary["std"]:.4f} µm
    - Value ± sem = {beam_diameter_summary["mean"]:.4f} ± {beam_diameter_summary["sem"]:.4f} µm
    """)
    return


if __name__ == "__main__":
    app.run()
