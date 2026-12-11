import marimo

__generated_with = "0.26.0"
app = marimo.App(width="full")

with app.setup:
    import marimo as mo

    import numpy as np

    import tifffile

    import panel as pn
    import holoviews as hv
    import hvplot.xarray  # noqa: F401
    from datashader.transfer_functions import stack

    from maldi_deconv.visualization import (
        DEFAULT_COLORMAP_NAMES,
        CMAP_DICT,
        export_xarray_to_tiff,
        render_shaded_tiff,
        shade_slice,
    )
    from maldi_deconv.imzml_io import (
        DATAARRAY_EXTENSIONS,
        load_dataarray,
        pixel_sizes,
    )


@app.cell
def _():
    mo.md(r"""
    # Welcome!

    ## This notebook serves the purpose of exporting useful visualizations and raw image data from an already processed `ome.zarr` store.
    """)


@app.cell
def _():
    widget_selected_file = mo.ui.file_browser(
        filetypes=DATAARRAY_EXTENSIONS, selection_mode="all", multiple=False, restrict_navigation=False
    )
    mo.vstack(
        [
            mo.md(
                "## Select an `ome.zarr` store. Both deconvolved and original data are accepted"
            ),
            widget_selected_file,
        ]
    )
    return (widget_selected_file,)


@app.cell
def _(widget_selected_file):
    mo.stop(
        len(widget_selected_file.value) != 1,
        mo.md("Select a store above to start.").callout(kind="info"),
    )

    input_file = widget_selected_file.value[0].path
    out_dir = input_file.parent
    data_xr = load_dataarray(input_file)
    mo.md(
        f"""Correctly loaded `{input_file.name}` from

    `{input_file.parent}` """
    ).callout(kind="success")
    return data_xr, input_file, out_dir


@app.cell
def _():
    colormap_names = DEFAULT_COLORMAP_NAMES
    cmap_dict = CMAP_DICT
    return cmap_dict, colormap_names


@app.cell
def _(cmap_dict, data_xr, input_file, out_dir):
    mz_vals = data_xr.M_Z.values
    mz_options = {f"{val:.4f}": val for val in mz_vals}

    m_z_widget = pn.widgets.DiscreteSlider(
        name="m/z", options=mz_options, value=mz_vals[0], width=400
    )

    # Check for iteration dimension
    has_iteration = "ITERATION" in data_xr.dims
    if has_iteration:
        iteration_vals = list(data_xr.ITERATION.values)
        iteration_widget = pn.widgets.DiscreteSlider(
            name="Iteration",
            options=iteration_vals,
            value=int(iteration_vals[0]),
        )
    else:
        iteration_widget = None

    low_perc_slider = pn.widgets.FloatSlider(
        name="Lower %", start=0, end=99, value=0
    )
    high_perc_slider = pn.widgets.FloatSlider(
        name="Upper %", start=80, end=100.0, value=99.8
    )
    cmap_widget = pn.widgets.Select(
        name="Colormap", options=list(cmap_dict), value="viridis"
    )

    save_button = pn.widgets.Button(
        name="💾 Save High-Res plots", button_type="primary"
    )

    export_tiff_button = pn.widgets.Button(
        name="📦 Export Full Datacube (TIFF)",
        button_type="warning",  # Distinguish it from the plot save
        width=250,
    )

    status_text = pn.widgets.StaticText(value="")

    def get_image_plot(m_z, iteration, low_p, high_p, cmap_name):

        if has_iteration and iteration is not None:
            slice_data = data_xr.sel(M_Z=m_z, ITERATION=iteration)
            title = f"m/z = {m_z:.4f} , iteration = {iteration}"
        else:
            slice_data = data_xr.sel(M_Z=m_z)
            title = f"m/z = {m_z:.4f}"

        v_min, v_max = np.nanpercentile(slice_data.values, [low_p, high_p])

        if v_max <= v_min:
            v_max = v_min + 1e-6

        _pixel_size_y, _pixel_size_x = pixel_sizes(data_xr)
        _aspect = _pixel_size_y / _pixel_size_x

        return slice_data.hvplot.image(
            x="X",
            y="Y",
            data_aspect=_aspect,
            width=700,
            clim=(v_min, v_max),
            cmap=cmap_name,
            colorbar=True,
            responsive=False,
            title=title,
        ).opts(invert_yaxis=True)

    def export_datacube_tiff(event):
        status_text.value = "⏳ Exporting TIFFs... please wait."
        export_tiff_button.disabled = True

        try:
            tiff_dir = out_dir / f"{input_file.name}_exported_datacube"

            export_xarray_to_tiff(
                data_xr,
                tiff_dir,
                base_name=input_file.name,
                status_callback=lambda msg: setattr(
                    status_text, "value", f"⏳ {msg}"
                ),
            )

            status_text.value = (
                f"✅ Success! Saved {len(mz_vals)} files to {tiff_dir}"
            )

        except Exception as e:
            status_text.value = f"❌ Error: {str(e)}"

        finally:
            export_tiff_button.disabled = False

    def save_plot(event):
        save_button.disabled = True
        status_text.value = "⏳ Saving high-res plots (SVG/PNG), RGB TIFF, and raw slice TIFF..."

        try:
            # ============= PLOTS

            iter_val = iteration_widget.value if iteration_widget else None

            current_plot = get_image_plot(
                m_z_widget.value,
                iter_val,
                low_perc_slider.value,
                high_perc_slider.value,
                cmap_widget.value,
            )

            base_name = f"plot_mz_{m_z_widget.value:.4f}"
            if iter_val is not None:
                base_name += f"_iter_{iter_val}"

            base_name += (
                f"_low_{low_perc_slider.value}_high_{high_perc_slider.value}"
                f"_cmap_{cmap_widget.value}"
            )

            svg_path = out_dir / f"{base_name}.svg"
            png_path = out_dir / f"{base_name}.png"

            hv.save(current_plot, svg_path, backend="matplotlib", dpi=600)

            hv.save(current_plot, png_path, backend="matplotlib", dpi=600)

            # ============= TIFF

            data_2d = current_plot.data[list(current_plot.data.data_vars)[0]]
            pixel_size_y, pixel_size_x = pixel_sizes(data_xr)

            v_min, v_max = np.nanpercentile(
                data_2d.values, [low_perc_slider.value, high_perc_slider.value]
            )

            tiff_path = out_dir / f"{base_name}_render.tiff"
            render_shaded_tiff(
                data_2d,
                cmap=cmap_dict[cmap_widget.value],
                span=(v_min, v_max),
                output_path=tiff_path,
                pixel_size_x=pixel_size_x,
                pixel_size_y=pixel_size_y,
            )

            # Save the raw numeric slice (float32), similar to the datacube export.
            raw_slice = (
                data_xr.sel(M_Z=m_z_widget.value, ITERATION=iter_val)
                if iter_val is not None
                else data_xr.sel(M_Z=m_z_widget.value)
            )
            raw_tiff_path = out_dir / f"{base_name}_raw.tiff"
            tifffile.imwrite(
                raw_tiff_path,
                raw_slice.values.astype(np.float32),
                imagej=True,
                compression="zlib",
                photometric="minisblack",
                resolution=(1 / pixel_size_x, 1 / pixel_size_y),
                metadata={
                    "axes": "YX",
                    "unit": "um",
                },
            )

            status_text.value = "✅ Successfully saved SVG, PNG, RGB-TIFF, and raw slice TIFF to output folder."

        except Exception as e:
            status_text.value = f"❌ Error saving plot: {str(e)}"

        finally:
            save_button.disabled = False

    return (
        cmap_widget,
        export_datacube_tiff,
        export_tiff_button,
        get_image_plot,
        high_perc_slider,
        iteration_widget,
        low_perc_slider,
        m_z_widget,
        mz_options,
        save_button,
        save_plot,
        status_text,
    )


@app.cell
def _(
    cmap_widget,
    export_datacube_tiff,
    export_tiff_button,
    get_image_plot,
    high_perc_slider,
    iteration_widget,
    low_perc_slider,
    m_z_widget,
    save_button,
    save_plot,
    status_text,
):
    pn.extension(
        throttled=True,
        defer_load=True,
        global_loading_spinner=True,
        loading_indicator=True,
    )
    hv.extension("matplotlib")

    status_text.value = ""

    save_button.on_click(save_plot)
    export_tiff_button.on_click(export_datacube_tiff)

    interactive_fn = pn.bind(
        get_image_plot,
        m_z=m_z_widget,
        iteration=iteration_widget if iteration_widget else None,
        low_p=low_perc_slider,
        high_p=high_perc_slider,
        cmap_name=cmap_widget,
    )

    # Adapt layout based on widget presence
    control_widgets = [m_z_widget]
    if iteration_widget:
        control_widgets.append(iteration_widget)

    layout = pn.Column(
        pn.Row(
            pn.Column(*control_widgets),
            pn.Column(low_perc_slider, high_perc_slider, cmap_widget),
        ),
        pn.Row(
            save_button,
            export_tiff_button,
            status_text,
        ),
        interactive_fn,
    )
    return (layout,)


@app.cell
def _(layout):
    layout


@app.cell
def _():
    static_render_button = mo.ui.run_button(label="Render current view")
    return (static_render_button,)


@app.cell(hide_code=True)
def _(
    cmap_dict,
    cmap_widget,
    data_xr,
    high_perc_slider,
    iteration_widget,
    low_perc_slider,
    m_z_widget,
    static_render_button,
):
    # Panel widgets don't trigger marimo re-runs, so this static copy of the viewer
    # is refreshed on demand: it reads the panel controls' current values whenever
    # "Render current view" is pressed.
    static_render_button

    _iter = iteration_widget.value if iteration_widget else None
    _slice = (
        data_xr.sel(M_Z=m_z_widget.value, ITERATION=_iter)
        if _iter is not None
        else data_xr.sel(M_Z=m_z_widget.value)
    )
    _img = shade_slice(
        _slice,
        cmap_dict[cmap_widget.value],
        low_perc_slider.value,
        high_perc_slider.value,
    ).to_pil()

    _caption = (
        f"m/z {m_z_widget.value:.4f}"
        + (f", iteration {_iter}" if _iter is not None else "")
        + (
            f", {cmap_widget.value}, {low_perc_slider.value}-{high_perc_slider.value} %"
        )
    )

    mo.accordion(
        {
            "Static image (right-click → Save image as…)": mo.vstack(
                [
                    mo.md(
                        "One image pixel per data pixel, using the viewer's m/z, "
                        "iteration, colormap and percentiles. Change them above, "
                        "then press the button to refresh."
                    ),
                    static_render_button,
                    mo.image(
                        _img,
                        caption=_caption,
                        style={"image-rendering": "pixelated"},
                    ),
                ]
            )
        }
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ---
    # Multichannel composite

    Overlay several ion images in one RGB picture:

    1. Pick the **m/z channels** (the 3 most intense are preselected) and, for
       deconvolved data, the **iteration**.
    2. Choose a **colormap per channel**. Black-to-colour maps (`Linear Red`,
       `Linear Green`, …) work best, because channels are added together.
    3. Set the **min / max percentiles** per channel to adjust contrast.
    4. Press **Composite**.
    5. **Right-click** any image below and choose *Save image as…* to save it.
    """)


@app.cell
def _(data_xr, mz_options):
    _has_iter = "ITERATION" in data_xr.dims
    _ref = data_xr.isel(ITERATION=-1) if _has_iter else data_xr
    _median = _ref.median(dim=["X", "Y"])
    _mz_intensity_map = dict(zip(_median.M_Z.values, _median.values))
    _top_3_keys = sorted(
        mz_options.keys(),
        key=lambda k: _mz_intensity_map.get(mz_options[k], 0),
        reverse=True,
    )[:3]

    m_z_multichannel = mo.ui.multiselect(
        mz_options, value=_top_3_keys, label="m/z:"
    )

    iteration_multichannel = (
        mo.ui.slider(
            steps=data_xr.ITERATION.values,
            show_value=True,
            label="Iteration",
            value=max(data_xr.ITERATION.values),
        )
        if _has_iter
        else None
    )

    mo.vstack(
        [m_z_multichannel]
        + (
            [iteration_multichannel]
            if iteration_multichannel is not None
            else []
        )
    )
    return iteration_multichannel, m_z_multichannel


@app.cell
def _(cmap_dict, m_z_multichannel):
    _default_cmaps = [
        "Linear Red",
        "Linear Green",
        "Linear Blue",
        "Linear Magenta",
        "Linear Cyan",
        "Linear Yellow",
    ]

    colormap_multichannel = mo.ui.array(
        [
            mo.ui.dropdown(
                options=cmap_dict,
                value=_default_cmaps[_i % len(_default_cmaps)],
                searchable=True,
                label=f"Ch{_i} (m/z {_mz:.4f})",
            )
            for _i, _mz in enumerate(m_z_multichannel.value)
        ]
    )

    low_perc_multichannel = mo.ui.array(
        [
            mo.ui.slider(
                steps=np.arange(start=0, stop=99),
                value=0,
                show_value=True,
                label="min %",
            )
            for _ in m_z_multichannel.value
        ]
    )

    high_perc_multichannel = mo.ui.array(
        [
            mo.ui.slider(
                steps=np.round(np.arange(95, 100.1, 0.1), 2),
                value=99.8,
                show_value=True,
                label="max %",
            )
            for _ in m_z_multichannel.value
        ]
    )

    run_multichannel = mo.ui.run_button(label="Composite")

    mo.vstack(
        [
            mo.hstack(
                [
                    colormap_multichannel.vstack(),
                    low_perc_multichannel.vstack(),
                    high_perc_multichannel.vstack(),
                ]
            ),
            run_multichannel,
        ]
    )
    return (
        colormap_multichannel,
        high_perc_multichannel,
        low_perc_multichannel,
        run_multichannel,
    )


@app.cell
def _(
    colormap_multichannel,
    data_xr,
    high_perc_multichannel,
    iteration_multichannel,
    low_perc_multichannel,
    m_z_multichannel,
    run_multichannel,
):
    mo.stop(
        not run_multichannel.value,
        mo.md("Press **Composite** to render.").callout(kind="info"),
    )
    mo.stop(
        not m_z_multichannel.value,
        mo.md("Select at least one m/z.").callout(kind="warn"),
    )

    _channels = []
    for _i, _mz in enumerate(m_z_multichannel.value):
        _data = (
            data_xr.sel(M_Z=_mz, ITERATION=iteration_multichannel.value)
            if iteration_multichannel is not None
            else data_xr.sel(M_Z=_mz)
        )
        _channels.append(
            shade_slice(
                _data,
                colormap_multichannel.value[_i],
                low_perc_multichannel.value[_i],
                high_perc_multichannel.value[_i],
            )
        )

    _composite = stack(*_channels, how="add")
    _iter_note = (
        f", iteration {iteration_multichannel.value}"
        if iteration_multichannel is not None
        else ""
    )

    mo.vstack(
        [
            mo.md("### Channels"),
            mo.hstack(
                [
                    mo.image(_ch.to_pil(), caption=f"m/z {_mz:.4f}")
                    for _ch, _mz in zip(_channels, m_z_multichannel.value)
                ],
                justify="start",
                wrap=True,
            ),
            mo.md("### Composite"),
            mo.image(
                _composite.to_pil(),
                caption="m/z "
                + " + ".join(f"{_mz:.4f}" for _mz in m_z_multichannel.value)
                + _iter_note,
            ),
        ]
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ---
    # Colormap swatches

    Renders the current viewer slice with every available colormap, to help pick one.
    """)


@app.cell
def _():
    swatch_button = mo.ui.run_button(label="Generate Colormap Swatches")
    swatch_button
    return (swatch_button,)


@app.cell
def _(
    colormap_names,
    get_image_plot,
    high_perc_slider,
    iteration_widget,
    low_perc_slider,
    m_z_widget,
    swatch_button,
):
    mo.stop(not swatch_button.value)

    _swatches = []
    for _cmap in colormap_names:
        _plot = get_image_plot(
            m_z=m_z_widget.value,
            iteration=iteration_widget.value if iteration_widget else None,
            low_p=low_perc_slider.value,
            high_p=high_perc_slider.value,
            cmap_name=_cmap,
        )
        # Fixed width so the swatches tile nicely in the FlexBox.
        _swatches.append(
            pn.Column(
                f"**{_cmap}**",
                pn.pane.HoloViews(_plot, backend="matplotlib", width=250),
                margin=0,
            )
        )

    pn.FlexBox(*_swatches, justify_content="center")


if __name__ == "__main__":
    app.run()
