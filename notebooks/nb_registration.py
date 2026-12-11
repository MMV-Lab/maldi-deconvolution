import marimo

__generated_with = "0.26.0"
app = marimo.App(width="full")

with app.setup:
    import marimo as mo

    import json
    import numpy as np
    import xarray as xr

    from pathlib import Path
    from bioio import BioImage

    import holoviews as hv
    import hvplot.xarray

    import SimpleITK as sitk

    from maldi_deconv.registration import (
        rgb_to_grayscale,
        build_sitk_image,
        register_images,
        apply_transform_resample,
        crop_to_transformed_bbox,
    )
    from maldi_deconv.visualization import build_colormap_dict
    from maldi_deconv.imzml_io import (
        DATAARRAY_EXTENSIONS,
        load_dataarray,
        pixel_sizes,
        save_dataarray,
    )

    hv.extension("bokeh")


@app.cell
def _():
    ref_select_widget = mo.ui.file_browser(
        multiple=False,
        selection_mode="file",
        filetypes=[".tif"],
        restrict_navigation=False,
    )
    maldi_select_widget = mo.ui.file_browser(
        multiple=False,
        selection_mode="all",
        filetypes=DATAARRAY_EXTENSIONS,
        restrict_navigation=False,
    )

    mo.hstack(
        [
            mo.vstack(
                [
                    mo.md(
                        "# Select the **tif** file containing the **reference microscopy image** (H&E/RGB or fluorescence):"
                    ),
                    ref_select_widget,
                ]
            ),
            mo.vstack(
                [
                    mo.md(
                        "# Select the **ome.zarr** store containing the **deconvolved MALDI** data:"
                    ),
                    maldi_select_widget,
                ]
            ),
        ]
    )
    return maldi_select_widget, ref_select_widget


@app.cell
def _(maldi_select_widget, ref_select_widget):
    mo.stop(
        len(ref_select_widget.value) != 1
        or len(maldi_select_widget.value) != 1,
        mo.md("Select a reference image and a MALDI store above.").callout(
            kind="info"
        ),
    )

    REF_image_path = ref_select_widget.value[0].path
    REF_image = BioImage(REF_image_path)

    try:
        _x_size = REF_image.physical_pixel_sizes.X
        _y_size = REF_image.physical_pixel_sizes.Y

        if _x_size is not None and _y_size is not None:
            if _x_size == _y_size:
                _tmp_pixel_size = str(_x_size)
            else:
                # If both exist but are different, take the average
                _tmp_pixel_size = str((_x_size + _y_size) / 2)
        else:
            # Fallback if sizes are None
            _tmp_pixel_size = str(_x_size or _y_size or "")
    except (AttributeError, TypeError):
        # Fallback if physical_pixel_sizes doesn't exist or isn't accessible
        _tmp_pixel_size = ""

    REF_pixel_size_text = mo.ui.text(
        value=_tmp_pixel_size if _tmp_pixel_size else None
    )

    deconv_image_path = maldi_select_widget.value[0].path
    deconv_image = load_dataarray(deconv_image_path, lazy=False)

    _mz = (
        deconv_image.M_Z.values.tolist()
        if "M_Z" in deconv_image.coords or "M_Z" in deconv_image.dims
        else []
    )

    # Safely check if ITERATION exists in the DataArray
    _has_iterations = (
        "ITERATION" in deconv_image.coords or "ITERATION" in deconv_image.dims
    )
    _iter = deconv_image.ITERATION.values.tolist() if _has_iterations else []

    # Modality detection
    REF_image_raw = REF_image.xarray_data.squeeze(drop=True)
    is_rgb = "S" in REF_image_raw.dims
    is_fluorescence = "C" in REF_image_raw.dims

    # Channel selector for fluorescence
    if is_fluorescence:
        _channels = REF_image_raw.coords["C"].values.tolist()
        REF_channel_widget = mo.ui.dropdown(
            options={str(ch): ch for ch in _channels},
            value=str(_channels[0]),
            label="Fluorescence Channel:",
        )
    else:
        REF_channel_widget = None

    MALDI_m_z_registration_widget = mo.ui.multiselect(
        _mz, max_selections=1, label="m/z:"
    )
    MALDI_m_z_transform_widget = mo.ui.multiselect(_mz, label="m/z:")
    MALDI_use_tic_widget = mo.ui.checkbox(
        label="Use pseudo-TIC (sum of all m/z) for registration"
    )

    # Conditionally construct iteration widgets
    if _has_iterations and _iter:
        _default_reg_iter = (
            [str(_iter[0])] if "6" not in map(str, _iter) else ["6"]
        )
        MALDI_iteration_registration_widget = mo.ui.multiselect(
            _iter,
            max_selections=1,
            label="iteration:",
            value=_default_reg_iter,
        )
        MALDI_iteration_transform_widget = mo.ui.multiselect(
            _iter,
            label="iteration:",
            value=[str(_iter[0])],
        )
    else:
        MALDI_iteration_registration_widget = None
        MALDI_iteration_transform_widget = None

    # Build UI elements conditionally
    _ref_ui_elements = [
        mo.md(f"Pixel Size Reference Image: {REF_pixel_size_text} μm / pixel"),
    ]
    if is_fluorescence and REF_channel_widget is not None:
        _ref_ui_elements.append(REF_channel_widget)
        _ref_ui_elements.append(
            mo.md(
                f"**Detected: Fluorescence image** ({len(_channels)} channels)"
            )
        )
    elif is_rgb:
        _ref_ui_elements.append(mo.md("**Detected: RGB/H&E image**"))

    # Build MALDI UI elements conditionally
    _maldi_ui_elements = [
        mo.md(
            "Select the values of m/z"
            + (" and iteration" if _has_iterations else "")
            + " used **during registration**"
        ),
        MALDI_use_tic_widget,
        MALDI_m_z_registration_widget,
    ]
    if MALDI_iteration_registration_widget is not None:
        _maldi_ui_elements.append(MALDI_iteration_registration_widget)

    _maldi_ui_elements.extend(
        [
            mo.md(
                "Select the values you also want to transform **after registration**"
            ),
            MALDI_m_z_transform_widget,
        ]
    )
    if MALDI_iteration_transform_widget is not None:
        _maldi_ui_elements.append(MALDI_iteration_transform_widget)

    mo.hstack(
        [
            mo.vstack(_ref_ui_elements),
            mo.vstack(_maldi_ui_elements),
        ]
    )
    return (
        MALDI_iteration_registration_widget,
        MALDI_iteration_transform_widget,
        MALDI_m_z_registration_widget,
        MALDI_m_z_transform_widget,
        MALDI_use_tic_widget,
        REF_channel_widget,
        REF_image_raw,
        REF_pixel_size_text,
        deconv_image,
        deconv_image_path,
        is_fluorescence,
        is_rgb,
    )


@app.cell
def _(
    REF_channel_widget,
    REF_image_raw,
    REF_pixel_size_text,
    is_fluorescence,
    is_rgb,
):
    REF_pixel_um = float(REF_pixel_size_text.value)

    REF_image_xr = REF_image_raw.copy()

    REF_image_xr = REF_image_xr.astype(
        REF_image_raw.dtype.newbyteorder("<"), casting="equiv"
    )

    # Process based on modality
    if is_fluorescence:
        # Fluorescence: select channel and remove C dimension
        selected_channel = REF_channel_widget.value
        REF_image_xr = REF_image_xr.sel(C=selected_channel)
        REF_image_xr.attrs["modality"] = "fluorescence"
        REF_image_xr.attrs["channel"] = str(selected_channel)
    elif is_rgb:
        # RGB: rename S dimension if it exists
        if "S" not in REF_image_xr.dims and "C" in REF_image_xr.dims:
            REF_image_xr = REF_image_xr.rename({"C": "S"})
        REF_image_xr.attrs["modality"] = "rgb"
    else:
        # Fallback: treat as grayscale
        REF_image_xr.attrs["modality"] = "grayscale"

    # Assign physical coordinates
    _coord_x = np.arange(REF_image_xr.sizes["X"]) * REF_pixel_um
    _coord_y = np.arange(REF_image_xr.sizes["Y"]) * REF_pixel_um

    REF_image_xr = REF_image_xr.assign_coords(X=_coord_x, Y=_coord_y)

    # Add S coordinate for RGB if needed
    if "S" in REF_image_xr.dims:
        REF_image_xr = REF_image_xr.assign_coords(S=["R", "G", "B"])

    REF_image_xr.coords["X"].attrs["units"] = "μm"
    REF_image_xr.coords["Y"].attrs["units"] = "μm"

    # Display based on modality
    if is_rgb and "S" in REF_image_xr.dims:
        _plot = REF_image_xr.hvplot.rgb(
            x="X",
            y="Y",
            bands="S",
            data_aspect=1,
            flip_yaxis=True,
            rasterize=True,
        )
    else:
        # Fluorescence or grayscale
        _plot = REF_image_xr.hvplot.image(
            x="X",
            y="Y",
            data_aspect=1,
            flip_yaxis=True,
            rasterize=True,
            cmap="gray",
        )

    _plot
    return REF_image_xr, REF_pixel_um


@app.cell
def _(
    MALDI_iteration_registration_widget,
    MALDI_iteration_transform_widget,
    MALDI_m_z_registration_widget,
    MALDI_m_z_transform_widget,
    MALDI_use_tic_widget,
    deconv_image,
):
    # Extract m/z values safely ("TIC" = pseudo-TIC, sum over all m/z)
    if MALDI_use_tic_widget.value:
        MALDI_m_z_registration = "TIC"
    elif MALDI_m_z_registration_widget.value:
        MALDI_m_z_registration = MALDI_m_z_registration_widget.value[0]
    else:
        MALDI_m_z_registration = None
    MALDI_m_z_transform = (
        MALDI_m_z_transform_widget.value
        if MALDI_m_z_transform_widget.value
        else []
    )

    # Build selection dictionary dynamically based on whether ITERATION exists
    sel_kwargs = {}

    if MALDI_m_z_registration not in (None, "TIC"):
        sel_kwargs["M_Z"] = MALDI_m_z_registration

    # Extract iteration values conditionally if the widget exists
    if (
        MALDI_iteration_registration_widget is not None
        and MALDI_iteration_registration_widget.value
    ):
        MALDI_iteration_registration = (
            MALDI_iteration_registration_widget.value[0]
        )
        MALDI_iterations_transform = (
            MALDI_iteration_transform_widget.value
            if MALDI_iteration_transform_widget
            else []
        )
        sel_kwargs["ITERATION"] = MALDI_iteration_registration
    else:
        MALDI_iteration_registration = None
        MALDI_iterations_transform = []

    # Select data in xarray using unpacking
    MALDI_image_registration_xr = (
        deconv_image.sel(**sel_kwargs) if sel_kwargs else deconv_image
    )
    if MALDI_m_z_registration == "TIC":
        MALDI_image_registration_xr = MALDI_image_registration_xr.sum(
            "M_Z", keep_attrs=True
        )

    # Plot the selected image
    MALDI_image_registration_xr.hvplot.image(
        x="X",
        y="Y",
        data_aspect=1,
        flip_yaxis=True,
        clim=(0, MALDI_image_registration_xr.quantile(0.98).item()),
        cmap="grey",
    )
    return (
        MALDI_image_registration_xr,
        MALDI_iterations_transform,
        MALDI_m_z_registration,
        MALDI_m_z_transform,
    )


@app.cell
def _(deconv_image_path):
    load_landmarks_browser = mo.ui.file_browser(
        filetypes=[".json"],
        multiple=False,
        initial_path=deconv_image_path.parent,
        restrict_navigation=False,
    )
    mo.accordion(
        {
            "Load landmarks from a JSON file (optional)": mo.vstack(
                [
                    mo.md(
                        "Pick a `landmarks.json` saved with **Save landmarks** below "
                        '(format: `[{"x": [...], "y": [...]}, {"x": [...], "y": [...]}]`, '
                        "reference first, MALDI second, coordinates in µm). "
                        "The points appear in the plots below and can still be edited."
                    ),
                    load_landmarks_browser,
                ]
            )
        }
    )
    return (load_landmarks_browser,)


@app.cell
def _(load_landmarks_browser):
    initial_landmarks = [{"x": [], "y": []}, {"x": [], "y": []}]

    if len(load_landmarks_browser.value) == 1:
        _path = Path(load_landmarks_browser.value[0].path)
        _ref, _maldi = json.loads(_path.read_text())
        initial_landmarks = [
            {
                "x": [float(v) for v in _d["x"]],
                "y": [float(v) for v in _d["y"]],
            }
            for _d in (_ref, _maldi)
        ]
        mo.output.append(
            mo.md(
                f"Loaded **{len(initial_landmarks[0]['x'])}** reference / "
                f"**{len(initial_landmarks[1]['x'])}** MALDI landmarks from `{_path}`."
            ).callout(kind="success")
        )
    return (initial_landmarks,)


@app.cell
def _(MALDI_image_registration_xr, REF_image_xr, initial_landmarks, is_rgb):
    hv.extension("bokeh")

    _vmax = float(MALDI_image_registration_xr.quantile(0.999))

    # Points elements (empty, or pre-filled from a loaded landmarks file) —
    # required by PointDraw as Bokeh renderer source
    _REF_pts = hv.Points(initial_landmarks[0], kdims=["x", "y"]).opts(
        size=10,
        color="green",
        marker="x",
        line_width=2.5,
    )

    _MALDI_pts = hv.Points(initial_landmarks[1], kdims=["x", "y"]).opts(
        size=10,
        color="cyan",
        marker="x",
        line_width=2.5,
    )

    REF_lm_stream = hv.streams.PointDraw(
        source=_REF_pts, data=dict(initial_landmarks[0])
    )
    MALDI_lm_stream = hv.streams.PointDraw(
        source=_MALDI_pts, data=dict(initial_landmarks[1])
    )

    # Build reference image plot based on modality
    if is_rgb and "S" in REF_image_xr.dims:
        _REF_base = REF_image_xr.hvplot.rgb(
            x="X",
            y="Y",
            bands="S",
            data_aspect=1,
            flip_yaxis=True,
            rasterize=True,
            title="Reference Image (RGB)",
            width=650,
            height=550,
            hover=False,
        )
    else:
        _REF_vmax = float(REF_image_xr.quantile(0.99))
        _REF_base = REF_image_xr.hvplot.image(
            x="X",
            y="Y",
            data_aspect=1,
            flip_yaxis=True,
            clim=(0, _REF_vmax),
            rasterize=True,
            cmap="viridis",
            title="Reference Image (Fluorescence)",
            width=650,
            height=550,
            hover=False,
            colorbar=False,
        )

    _REF_combined = (_REF_base * _REF_pts).opts(
        active_tools=["pan", "wheel_zoom"]
    )

    _MALDI_combined = (
        MALDI_image_registration_xr.hvplot.image(
            x="X",
            y="Y",
            data_aspect=1,
            flip_yaxis=True,
            clim=(0, _vmax),
            cmap="viridis",
            title="MALDI",
            width=650,
            height=550,
            hover=False,
            colorbar=False,
        )
        * _MALDI_pts
    ).opts(active_tools=["pan", "wheel_zoom"])

    landmark_selection_plot = (_REF_combined + _MALDI_combined).opts(
        shared_axes=False, framewise=True
    )
    landmark_selection_plot
    return MALDI_lm_stream, REF_lm_stream


@app.cell
def _(deconv_image_path):
    save_landmarks_btn = mo.ui.run_button(label="Save landmarks")
    mo.hstack(
        [
            save_landmarks_btn,
            mo.md(
                f"Writes the current landmark pairs to "
                f"`{deconv_image_path.parent / 'landmarks.json'}`"
            ),
        ],
        justify="start",
    )
    return (save_landmarks_btn,)


@app.cell
def _(MALDI_lm_stream, REF_lm_stream, deconv_image_path, save_landmarks_btn):
    mo.stop(not save_landmarks_btn.value)

    _path = deconv_image_path.parent / "landmarks.json"
    _data = [
        {
            "x": np.asarray(_s.data.get("x", []), dtype=float).tolist(),
            "y": np.asarray(_s.data.get("y", []), dtype=float).tolist(),
        }
        for _s in (REF_lm_stream, MALDI_lm_stream)
    ]
    _path.write_text(json.dumps(_data, indent=2))

    mo.md(
        f"Saved **{len(_data[0]['x'])}** reference / **{len(_data[1]['x'])}** "
        f"MALDI landmarks to `{_path}`."
    ).callout(kind="success")


@app.cell
def _():
    register_btn = mo.ui.run_button(label="Run Registration")
    mo.vstack(
        [
            mo.md(
                "Select **≥ 3 corresponding landmarks** in both images above "
                "(click to add, drag to move, Backspace to delete), then:"
            ),
            register_btn,
        ]
    )
    return (register_btn,)


@app.cell
def _(
    MALDI_image_registration_xr,
    MALDI_lm_stream,
    REF_image_xr,
    REF_lm_stream,
    REF_pixel_um,
    is_rgb,
    register_btn,
):
    mo.stop(not register_btn.value)

    _REF_x = np.array(REF_lm_stream.data.get("x", []), dtype=np.float64)
    _REF_y = np.array(REF_lm_stream.data.get("y", []), dtype=np.float64)
    _MALDI_x = np.array(MALDI_lm_stream.data.get("x", []), dtype=np.float64)
    _MALDI_y = np.array(MALDI_lm_stream.data.get("y", []), dtype=np.float64)

    mo.stop(
        len(_REF_x) < 3 or len(_MALDI_x) < 3 or len(_REF_x) != len(_MALDI_x),
        mo.md(
            f"Need ≥ 3 matching landmark pairs. "
            f"Got Reference = {len(_REF_x)}, MALDI = {len(_MALDI_x)}."
        ).callout(kind="warn"),
    )

    # Reference image → grayscale float32 for registration metric
    if is_rgb and "S" in REF_image_xr.dims:
        # RGB: convert to grayscale using luminosity method
        _REF_gray = rgb_to_grayscale(
            REF_image_xr, method="luminosity"
        ).values.astype(np.float32)
    else:
        # Fluorescence or grayscale: use directly
        _REF_gray = REF_image_xr.values.astype(np.float32)

    REF_sitk = build_sitk_image(_REF_gray, (REF_pixel_um, REF_pixel_um))

    # MALDI 2D array
    _MALDI_pixel_size_y, _MALDI_pixel_size_x = pixel_sizes(
        MALDI_image_registration_xr
    )
    MALDI_sitk = build_sitk_image(
        MALDI_image_registration_xr.values,
        (_MALDI_pixel_size_x, _MALDI_pixel_size_y),
    )

    # Landmark-based affine initialisation (coordinates are already in µm)
    fixed_landmarks = list(zip(_REF_x, _REF_y))
    moving_landmarks = list(zip(_MALDI_x, _MALDI_y))

    mo.md(
        f"Landmark affine transform initialised from **{len(_REF_x)} point pairs**."
    ).callout(kind="success")
    return MALDI_sitk, REF_sitk, fixed_landmarks, moving_landmarks


@app.cell
def _():
    delete_registration_file = mo.ui.run_button(
        label="Remove previous registration file"
    )
    delete_registration_file
    return (delete_registration_file,)


@app.cell
def _(deconv_image_path, delete_registration_file):
    mo.stop(not delete_registration_file.value)

    _transform_file = deconv_image_path.parent / "transform.tfm"

    if _transform_file.is_file():
        _transform_file.unlink()
        mo.output.append(
            mo.md(f"Deleted `{_transform_file}`").callout(kind="success")
        )


@app.cell
def _(
    MALDI_sitk,
    REF_sitk,
    deconv_image_path,
    fixed_landmarks,
    moving_landmarks,
):
    _transform_file = deconv_image_path.parent / "transform.tfm"

    if _transform_file.is_file():
        REF_MALDI_transform = sitk.ReadTransform(_transform_file)
        mo.output.append(
            mo.md(
                f"**Registration transform read from** `{_transform_file}` "
                "(press *Remove previous registration file* to re-register)."
            ).callout(kind="success")
        )
    else:
        REF_MALDI_transform, _metric_value, _stop_condition = register_images(
            REF_sitk,
            MALDI_sitk,
            fixed_landmarks,
            moving_landmarks,
        )

        mo.output.append(
            mo.md(f"""
        **Intensity-based registration complete**
        Final metric value: `{_metric_value:.5f}`
        Stopping condition: `{_stop_condition}`
        """).callout(kind="success")
        )

        # Save the transform to file
        sitk.WriteTransform(REF_MALDI_transform, _transform_file)
    return (REF_MALDI_transform,)


@app.cell
def _(
    MALDI_iterations_transform,
    MALDI_m_z_registration,
    MALDI_m_z_transform,
    REF_MALDI_transform,
    REF_image_xr,
    REF_sitk,
    deconv_image_path,
):
    _deconv_image = load_dataarray(deconv_image_path, lazy=False)

    def register_MALDI(MALDI_raw):
        return apply_transform_resample(
            MALDI_raw, REF_sitk, REF_MALDI_transform
        )

    _n_mz = len(MALDI_m_z_transform)
    _n_iter = len(MALDI_iterations_transform)
    _has_iterations = (
        "ITERATION" in _deconv_image.dims
        or "ITERATION" in _deconv_image.coords
    )

    # Execute transformation if m/z items are selected (and iteration items exist if applicable)
    if _n_mz > 0 and (not _has_iterations or _n_iter > 0):
        if _has_iterations:
            # Branch 1: 4D array processing (M_Z, ITERATION, Y, X)
            _first_sel = {
                "ITERATION": MALDI_iterations_transform[0],
                "M_Z": MALDI_m_z_transform[0],
            }
            _first_maldi = _deconv_image.sel(**_first_sel)
            _first_registered = register_MALDI(_first_maldi)
            _y_size, _x_size = _first_registered.shape

            # Preallocate 4D array
            _all_arrays = np.zeros(
                (_n_mz, _n_iter, _y_size, _x_size), dtype=np.float32
            )

            for i_mz, _mz in enumerate(MALDI_m_z_transform):
                for i_iter, _iter in enumerate(MALDI_iterations_transform):
                    if i_mz == 0 and i_iter == 0:
                        _all_arrays[i_mz, i_iter, :, :] = _first_registered
                    else:
                        _MALDI_raw = _deconv_image.sel(
                            ITERATION=_iter, M_Z=_mz
                        )
                        _registered_arr = register_MALDI(_MALDI_raw)
                        _all_arrays[i_mz, i_iter, :, :] = _registered_arr

            MALDI_image_transformed_xr = xr.DataArray(
                _all_arrays,
                dims=["M_Z", "ITERATION", "Y", "X"],
                coords={
                    "M_Z": MALDI_m_z_transform,
                    "ITERATION": MALDI_iterations_transform,
                    "Y": REF_image_xr.coords["Y"],
                    "X": REF_image_xr.coords["X"],
                },
            )
        else:
            # Branch 2: 3D array processing (M_Z, Y, X) when no ITERATION dimension exists
            _first_maldi = _deconv_image.sel(M_Z=MALDI_m_z_transform[0])
            _first_registered = register_MALDI(_first_maldi)
            _y_size, _x_size = _first_registered.shape

            # Preallocate 3D array
            _all_arrays = np.zeros((_n_mz, _y_size, _x_size), dtype=np.float32)

            for i_mz, _mz in enumerate(MALDI_m_z_transform):
                if i_mz == 0:
                    _all_arrays[i_mz, :, :] = _first_registered
                else:
                    _MALDI_raw = _deconv_image.sel(M_Z=_mz)
                    _registered_arr = register_MALDI(_MALDI_raw)
                    _all_arrays[i_mz, :, :] = _registered_arr

            MALDI_image_transformed_xr = xr.DataArray(
                _all_arrays,
                dims=["M_Z", "Y", "X"],
                coords={
                    "M_Z": MALDI_m_z_transform,
                    "Y": REF_image_xr.coords["Y"],
                    "X": REF_image_xr.coords["X"],
                },
            )
    else:
        MALDI_image_transformed_xr = None

    # --- Crop both REF and MALDI images to the transformed MALDI bounding box ---

    if MALDI_image_transformed_xr is not None:
        x_slice, y_slice = crop_to_transformed_bbox(
            REF_MALDI_transform, _deconv_image, REF_image_xr
        )

        # Crop using standard xarray slicing (WITHOUT method="nearest")
        REF_image_transformed_xr = REF_image_xr.sel(Y=y_slice, X=x_slice)

        MALDI_image_transformed_xr = MALDI_image_transformed_xr.sel(
            Y=y_slice, X=x_slice
        )

    # Pseudo-TIC (sum of all m/z) of the last selected iteration, registered
    # and cropped like the rest, so the overlay can show the channel used
    # during registration
    MALDI_TIC_transformed_xr = None
    if MALDI_m_z_registration == "TIC" and MALDI_image_transformed_xr is not None:
        _tic = _deconv_image.sum("M_Z")
        if _has_iterations:
            _tic = _tic.sel(ITERATION=MALDI_iterations_transform[-1])
        MALDI_TIC_transformed_xr = xr.DataArray(
            register_MALDI(_tic),
            dims=["Y", "X"],
            coords={
                "Y": REF_image_xr.coords["Y"],
                "X": REF_image_xr.coords["X"],
            },
            name="TIC",
        ).sel(Y=y_slice, X=x_slice)
    return (
        MALDI_TIC_transformed_xr,
        MALDI_image_transformed_xr,
        REF_image_transformed_xr,
        x_slice,
        y_slice,
    )


@app.cell
def _(
    MALDI_image_transformed_xr,
    MALDI_m_z_registration,
    REF_image_raw,
    REF_image_xr,
    deconv_image_path,
    is_fluorescence,
    is_rgb,
    x_slice,
    y_slice,
):
    if MALDI_image_transformed_xr is not None:
        save_dataarray(
            MALDI_image_transformed_xr,
            deconv_image_path.parent
            / f"{deconv_image_path.name}_deconvolved_registered_m_z-{MALDI_m_z_registration}.ome.zarr",
        )

        REF_image_transformed_xr_full_channels = REF_image_raw.copy()

        REF_image_transformed_xr_full_channels.attrs.clear()

        REF_image_transformed_xr_full_channels = (
            REF_image_transformed_xr_full_channels.assign_coords(
                X=REF_image_xr.X.values, Y=REF_image_xr.Y.values
            )
        )

        if is_fluorescence:
            REF_image_transformed_xr_full_channels = (
                REF_image_transformed_xr_full_channels.rename({"C": "M_Z"})
            )
        if is_rgb:
            REF_image_transformed_xr_full_channels = (
                REF_image_transformed_xr_full_channels.rename({"S": "M_Z"})
            )

        REF_image_transformed_xr_full_channels = (
            REF_image_transformed_xr_full_channels.assign_coords(
                M_Z=np.arange(len(REF_image_transformed_xr_full_channels.M_Z))
            )
        )

        REF_image_transformed_xr_full_channels = (
            REF_image_transformed_xr_full_channels.sel(X=x_slice, Y=y_slice)
        )

        save_dataarray(
            REF_image_transformed_xr_full_channels,
            deconv_image_path.parent
            / f"{deconv_image_path.name}_REFERENCE_registered.ome.zarr",
        )


@app.cell
def _(
    MALDI_TIC_transformed_xr,
    MALDI_image_transformed_xr,
    MALDI_m_z_registration,
    REF_image_transformed_xr,
    is_rgb,
):
    hv.extension("bokeh")

    cmap_dict = build_colormap_dict(colormap_names=[])

    if MALDI_TIC_transformed_xr is not None:
        # Registration used the pseudo-TIC: show it
        _MALDI_for_overlay = MALDI_TIC_transformed_xr
    elif MALDI_m_z_registration in MALDI_image_transformed_xr.M_Z.values:
        _MALDI_for_overlay = MALDI_image_transformed_xr.sel(
            M_Z=MALDI_m_z_registration
        )
    else:
        # Fallback to first m/z if registration m/z not in transform selection
        _MALDI_for_overlay = MALDI_image_transformed_xr.isel(M_Z=0)

    # Select last iteration to show final deconvolved result if ITERATION dimension exists
    if "ITERATION" in _MALDI_for_overlay.dims:
        _MALDI_for_overlay = _MALDI_for_overlay.isel(ITERATION=-1)

    _vmax = float(_MALDI_for_overlay.quantile(0.99))

    # Build overlays based on modality using cropped images
    if is_rgb and "S" in REF_image_transformed_xr.dims:
        # RGB path
        _REF_rgb = REF_image_transformed_xr.hvplot.rgb(
            x="X",
            y="Y",
            bands="S",
            data_aspect=1,
            flip_yaxis=True,
            rasterize=True,
            width=900,
            height=700,
            alpha=0.8,
        )

        _REF_gray = rgb_to_grayscale(
            REF_image_transformed_xr, method="mean"
        ).hvplot.image(
            x="X",
            y="Y",
            data_aspect=1,
            flip_yaxis=True,
            rasterize=True,
            cmap=cmap_dict["Linear Magenta"],
            width=900,
            height=700,
            alpha=0.5,
        )
    else:
        # Fluorescence path
        _REF_rgb = REF_image_transformed_xr.hvplot.image(
            x="X",
            y="Y",
            data_aspect=1,
            flip_yaxis=True,
            rasterize=True,
            cmap=cmap_dict["Linear Green"],
            width=900,
            height=700,
            alpha=0.8,
            robust=True,
            colorbar=False,
        )

        _REF_gray = REF_image_transformed_xr.hvplot.image(
            x="X",
            y="Y",
            data_aspect=1,
            flip_yaxis=True,
            rasterize=True,
            cmap=cmap_dict["Linear Magenta"],
            width=900,
            height=700,
            alpha=0.5,
            robust=True,
            colorbar=False,
        )

    _MALDI_hot = _MALDI_for_overlay.clip(0, _vmax).hvplot.image(
        x="X",
        y="Y",
        data_aspect=1,
        flip_yaxis=True,
        rasterize=True,
        cmap="hot",
        clim=(0, _vmax),
        colorbar=False,
        width=900,
        height=700,
        alpha=0.2,
    )

    _MALDI_gray = _MALDI_for_overlay.clip(0, _vmax).hvplot.image(
        x="X",
        y="Y",
        data_aspect=1,
        flip_yaxis=True,
        rasterize=True,
        cmap=cmap_dict["Linear Green"],
        clim=(0, _vmax),
        colorbar=False,
        width=900,
        height=700,
        alpha=0.5,
    )

    (_REF_rgb * _MALDI_hot).opts(
        hv.opts.Overlay(
            title="Registration result: Cropped Reference + MALDI overlay (final iteration)"
        )
    ) + (_REF_gray * _MALDI_gray).opts(
        hv.opts.Overlay(
            title="Registration result: Cropped Reference + MALDI overlay (final iteration)"
        )
    )


if __name__ == "__main__":
    app.run()
