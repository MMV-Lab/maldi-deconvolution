import marimo

__generated_with = "0.26.0"
app = marimo.App(width="full")

with app.setup:
    import marimo as mo

    import numpy as np
    import polars as pl

    import holoviews as hv
    import hvplot.polars
    import hvplot.xarray

    from scipy.ndimage import find_objects, label
    from sklearn.metrics import (
        auc,
        average_precision_score,
        normalized_mutual_info_score,
        precision_recall_curve,
        roc_auc_score,
        roc_curve,
    )

    from maldi_deconv.imzml_io import DATAARRAY_EXTENSIONS, load_dataarray, pixel_sizes
    from maldi_deconv.registration import (
        mask_from_polygons,
        mask_from_threshold,
        rgb_to_grayscale,
        smooth_closed_contour,
    )
    from maldi_deconv.registration_metrics import (
        best_threshold_from_pr,
        cohens_d,
        compute_boundary_metrics,
        digitize_for_nmi,
        edge_rise_width,
        inside_outside_ratio,
        lsf_fwhm,
        radial_intensity_profile,
    )

    hv.extension("bokeh")


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Post-registration analysis

    Evaluates a MALDI ↔ reference-microscopy registration produced by
    `nb_registration.py`. That notebook exports two OME-Zarr stores next to the
    deconvolved MALDI data, both cropped to the same grid:

    * `*_deconvolved_registered_m_z-<m/z>.ome.zarr` — registered MALDI ion images
      (`ITERATION × M_Z × Y × X`)
    * `*_REFERENCE_registered.ome.zarr` — the registered reference image (all
      channels)

    This notebook computes:

    1. the Pearson correlation of every registered m/z image with every reference
       channel;
    2. ROI-based metrics comparing two deconvolution iterations (ROC/PR curves,
       enrichment, boundary agreement, radial and knife-edge profiles, LSF FWHM, NMI).
       The ROIs are drawn by hand on the reference image, or found automatically
       with Otsu thresholding when none are drawn.
    """)


@app.cell
def _():
    maldi_registered_widget = mo.ui.file_browser(
        multiple=False,
        selection_mode="all",
        filetypes=DATAARRAY_EXTENSIONS,
        initial_path=mo.notebook_dir().parent,
        restrict_navigation=False,
    )
    ref_registered_widget = mo.ui.file_browser(
        multiple=False,
        selection_mode="all",
        filetypes=DATAARRAY_EXTENSIONS,
        initial_path=mo.notebook_dir().parent,
        restrict_navigation=False,
    )

    mo.hstack(
        [
            mo.vstack(
                [
                    mo.md(
                        "### Registered **MALDI** store (`*_deconvolved_registered_m_z-*.ome.zarr`)"
                    ),
                    maldi_registered_widget,
                ]
            ),
            mo.vstack(
                [
                    mo.md(
                        "### Registered **reference** store (`*_REFERENCE_registered.ome.zarr`)"
                    ),
                    ref_registered_widget,
                ]
            ),
        ]
    )
    return maldi_registered_widget, ref_registered_widget


@app.cell
def _(maldi_registered_widget, ref_registered_widget):
    mo.stop(
        len(maldi_registered_widget.value) != 1
        or len(ref_registered_widget.value) != 1,
        mo.md("Select both registered stores above.").callout(kind="warn"),
    )

    MALDI_image_transformed_xr = load_dataarray(
        maldi_registered_widget.value[0].path, lazy=False
    )
    REF_image_transformed_xr_full_channels = load_dataarray(
        ref_registered_widget.value[0].path, lazy=False
    )

    mo.stop(
        MALDI_image_transformed_xr.sizes["Y"]
        != REF_image_transformed_xr_full_channels.sizes["Y"]
        or MALDI_image_transformed_xr.sizes["X"]
        != REF_image_transformed_xr_full_channels.sizes["X"],
        mo.md(
            "The two stores are not on the same pixel grid — select a MALDI and a "
            "reference store exported by the same `nb_registration` run."
        ).callout(kind="danger"),
    )

    REF_pixel_um = pixel_sizes(REF_image_transformed_xr_full_channels)[1]

    # The reference store keeps the microscopy channels on its M_Z axis (0..n-1).
    # A 3-channel 8-bit image is an RGB (e.g. H&E) image; anything else is a
    # fluorescence / grayscale stack from which one channel is analysed.
    _ref_channels = REF_image_transformed_xr_full_channels.M_Z.values.tolist()
    _looks_rgb = (
        len(_ref_channels) == 3
        and REF_image_transformed_xr_full_channels.dtype == np.uint8
    )
    ref_type_widget = mo.ui.radio(
        options={"RGB (e.g. H&E)": "rgb", "Fluorescence / grayscale": "fluo"},
        value="RGB (e.g. H&E)" if _looks_rgb else "Fluorescence / grayscale",
        label="Reference image type:",
    )
    ref_channel_widget = mo.ui.dropdown(
        options={str(int(_c)): _c for _c in _ref_channels},
        value=str(int(_ref_channels[0])),
        label="Reference channel (fluorescence only):",
    )

    _mz_values = MALDI_image_transformed_xr.M_Z.values.tolist()
    maldi_mz_widget = mo.ui.dropdown(
        options={f"{_mz:.4f}": _mz for _mz in _mz_values},
        value=f"{_mz_values[0]:.4f}",
        label="m/z for the ROI metrics:",
    )

    # Registered stores keep the exported iterations as a plain 0-based index
    # (the original iteration numbers are not persisted).
    _iterations = (
        MALDI_image_transformed_xr.ITERATION.values.tolist()
        if "ITERATION" in MALDI_image_transformed_xr.dims
        else []
    )
    if _iterations:
        iteration_0_widget = mo.ui.dropdown(
            options={str(_i): _i for _i in _iterations},
            value=str(_iterations[0]),
            label="Baseline (raw) iteration index:",
        )
        iteration_1_widget = mo.ui.dropdown(
            options={str(_i): _i for _i in _iterations},
            value=str(_iterations[min(1, len(_iterations) - 1)]),
            label="Compared (deconvolved) iteration index:",
        )
    else:
        iteration_0_widget = None
        iteration_1_widget = None

    mo.vstack(
        [
            mo.md(
                f"Loaded MALDI `{dict(MALDI_image_transformed_xr.sizes)}` and "
                f"reference `{dict(REF_image_transformed_xr_full_channels.sizes)}`, "
                f"pixel size `{REF_pixel_um:.4f}` µm."
            ).callout(kind="success"),
            mo.hstack([ref_type_widget, ref_channel_widget]),
            mo.hstack(
                [maldi_mz_widget]
                + ([iteration_0_widget, iteration_1_widget] if _iterations else [])
            ),
        ]
    )
    return (
        MALDI_image_transformed_xr,
        REF_image_transformed_xr_full_channels,
        REF_pixel_um,
        iteration_0_widget,
        iteration_1_widget,
        maldi_mz_widget,
        ref_channel_widget,
        ref_type_widget,
    )


@app.cell
def _(
    MALDI_image_transformed_xr,
    REF_image_transformed_xr_full_channels,
    iteration_0_widget,
    iteration_1_widget,
    maldi_mz_widget,
    ref_channel_widget,
    ref_type_widget,
):
    is_rgb = ref_type_widget.value == "rgb"

    if is_rgb:
        REF_image_transformed_xr = REF_image_transformed_xr_full_channels.rename(
            {"M_Z": "S"}
        ).assign_coords(S=["R", "G", "B"])
    else:
        REF_image_transformed_xr = REF_image_transformed_xr_full_channels.sel(
            M_Z=ref_channel_widget.value, drop=True
        )

    # The two MALDI images the ROI metrics compare (labelled "Iteration 0" /
    # "Iteration 6" in the plots and tables below): one m/z at the baseline and
    # at the compared iteration. Without an ITERATION axis both are the same image.
    _mz_image = MALDI_image_transformed_xr.sel(M_Z=maldi_mz_widget.value)
    if iteration_0_widget is not None:
        MALDI_transform_0 = _mz_image.sel(ITERATION=iteration_0_widget.value)
        MALDI_transform_1 = _mz_image.sel(ITERATION=iteration_1_widget.value)
        # All m/z at the compared iteration, for the m/z ↔ channel correlation
        MALDI_compared_xr = MALDI_image_transformed_xr.sel(
            ITERATION=iteration_1_widget.value
        )
    else:
        MALDI_transform_0 = _mz_image
        MALDI_transform_1 = _mz_image
        MALDI_compared_xr = MALDI_image_transformed_xr
    return (
        MALDI_compared_xr,
        MALDI_transform_0,
        MALDI_transform_1,
        REF_image_transformed_xr,
        is_rgb,
    )


@app.cell
def _(MALDI_compared_xr, REF_image_transformed_xr_full_channels):
    # Pearson correlation of every registered m/z image (compared iteration)
    # with every reference channel
    _ref_channels = len(REF_image_transformed_xr_full_channels.M_Z)
    _ref_matrix = REF_image_transformed_xr_full_channels.data.reshape(
        _ref_channels, -1
    )

    _maldi_for_corr = MALDI_compared_xr.transpose("M_Z", "Y", "X")
    _maldi_matrix = _maldi_for_corr.data.reshape(_maldi_for_corr.shape[0], -1)

    # 2. Mean-center along spatial pixels for Pearson correlation
    _ref_centered = _ref_matrix - np.mean(_ref_matrix, axis=1, keepdims=True)
    _maldi_centered = _maldi_matrix - np.mean(
        _maldi_matrix, axis=1, keepdims=True
    )

    # 3. Vectorized matrix multiplication to calculate cross-correlation across all pairs
    # Shape: (190, 3) where entry [i, j] is the dot product of m/z slice i and channel j
    _numerators = np.dot(_maldi_centered, _ref_centered.T)

    # Standard deviations (magnitudes)
    _ref_stds = np.sqrt(np.sum(_ref_centered**2, axis=1, keepdims=True)).T
    _maldi_stds = np.sqrt(np.sum(_maldi_centered**2, axis=1, keepdims=True))

    _denominators = np.dot(_maldi_stds, _ref_stds)

    # Correlation matrix (190, 3)
    _corr_matrix = np.where(
        _denominators != 0, _numerators / _denominators, 0.0
    )

    # 4. Extract spatial intensity stats for context
    _mean_intensity = np.mean(_maldi_matrix, axis=1)
    _max_intensity = np.max(_maldi_matrix, axis=1)

    # 5. Extract metadata array coordinates
    _maldi_mz_coords = _maldi_for_corr.coords["M_Z"].values
    _fluo_channel_coords = REF_image_transformed_xr_full_channels.coords[
        "M_Z"
    ].values

    # 6. Build dense pairwise Polars DataFrame (190 m/z * 3 channels = 570 rows)
    df_m_z_correlation = (
        pl.DataFrame(
            {
                "M_Z": np.repeat(_maldi_mz_coords, _ref_channels),
                "fluo_channel": np.tile(
                    _fluo_channel_coords, len(_maldi_mz_coords)
                ),
                "pearson_corr": _corr_matrix.ravel(),
                "mean_intensity": np.repeat(_mean_intensity, _ref_channels),
                "max_intensity": np.repeat(_max_intensity, _ref_channels),
            }
        )
        .sort(["fluo_channel", "pearson_corr"], descending=[False, True])
        .with_columns(
            pl.col("pearson_corr")
            .rank("dense", descending=True)
            .over("fluo_channel")
            .alias("rank_per_channel")
        )
    )
    return (df_m_z_correlation,)


@app.cell
def _(df_m_z_correlation):
    df_m_z_correlation


@app.cell
def _(REF_image_transformed_xr, is_rgb):
    hv.extension("bokeh")

    # 1. Keep your Polygons element as the source of the drawing stream
    _he_polys = hv.Polygons([]).opts(
        fill_alpha=0.0,  # Invisible fill so it doesn't distract
        line_color="green",
    )

    REF_poly_stream = hv.streams.FreehandDraw(source=_he_polys)

    def update_spline(data):
        if not data or "xs" not in data or len(data["xs"]) == 0:
            return hv.Path([])

        paths = []
        for xs, ys in zip(data["xs"], data["ys"]):
            x_smooth, y_smooth = smooth_closed_contour(xs, ys)
            if x_smooth is None:
                continue
            paths.append(hv.Path((x_smooth, y_smooth)))

        return hv.Path(paths).opts(line_color="cyan", line_width=2.5)

    # 3. Wrap the callback function into a DynamicMap bound to your stream
    _smooth_contour_dynamic = hv.DynamicMap(
        update_spline, streams=[REF_poly_stream]
    )

    # 4. Overlay everything together
    _ref_for_drawing = REF_image_transformed_xr

    _plot = (
        _ref_for_drawing.hvplot.rgb(
            x="X",
            y="Y",
            bands="S",
            data_aspect=1,
            flip_yaxis=True,
            rasterize=True,
            title="Reference Image (Live Lasso Contour)",
            width=650,
            height=550,
            hover=False,
        )
        if (is_rgb and "S" in _ref_for_drawing.dims)
        else _ref_for_drawing.hvplot.image(
            x="X",
            y="Y",
            data_aspect=1,
            flip_yaxis=True,
            rasterize=True,
            cmap="viridis",
            width=650,
            height=550,
            robust=True,
            colorbar=False,
            hover=False,
        )
    )

    _he_combined = (_plot * _he_polys).opts(active_tools=["pan", "wheel_zoom"])

    _he_combined
    return (REF_poly_stream,)


@app.cell
def _():
    compute_rois_btn = mo.ui.run_button(label="Compute metrics from drawn ROIs")
    mo.vstack(
        [
            mo.md(
                "Draw closed ROI contours on the reference image above (freehand "
                "tool), then press the button. With no ROIs drawn, the mask is "
                "found automatically with Otsu thresholding. Press again after "
                "editing the ROIs."
            ),
            compute_rois_btn,
        ]
    )
    return (compute_rois_btn,)


@app.cell
def _(
    REF_image_transformed_xr,
    REF_pixel_um,
    REF_poly_stream,
    compute_rois_btn,
    is_rgb,
):
    mo.stop(not compute_rois_btn.value)

    # Check if manual ROI annotations exist
    _xs_list = (REF_poly_stream.data or {}).get("xs", [])
    _ys_list = (REF_poly_stream.data or {}).get("ys", [])

    # Filter out invalid polygons (< 3 points)
    _valid_polygons = [
        (xs, ys) for xs, ys in zip(_xs_list, _ys_list) if len(xs) >= 3
    ]

    if len(_valid_polygons) == 0:
        # No manual annotations - use Otsu thresholding
        _ref_for_mask = REF_image_transformed_xr

        # Convert to grayscale if RGB
        if is_rgb and "S" in _ref_for_mask.dims:
            _gray = rgb_to_grayscale(_ref_for_mask, method="luminosity")
        else:
            _gray = _ref_for_mask

        mask_xr = mask_from_threshold(_gray, method="otsu")

        # No individual ROI centers in automatic mode
        roi_centers = []

        mo.output.append(
            mo.md(
                "**Automatic ROI detection** using Otsu thresholding (no manual annotations provided)"
            ).callout(kind="info")
        )
    else:
        # Manual annotations exist - use polygon drawing
        mask_xr = mask_from_polygons(
            _valid_polygons,
            REF_image_transformed_xr.coords["X"].values,
            REF_image_transformed_xr.coords["Y"].values,
        )

        # Get coordinate offsets (transformed image may not start at 0), for
        # the centroid marker overlay below
        _x_min = float(REF_image_transformed_xr.coords["X"].min())
        _y_min = float(REF_image_transformed_xr.coords["Y"].min())

        roi_centers = []
        for _xs, _ys in _valid_polygons:
            # Convert physical coordinates (μm) to pixel indices
            _pts_physical = np.column_stack((_xs, _ys))
            _pts_px = (
                _pts_physical - np.array([_x_min, _y_min])
            ) / REF_pixel_um
            roi_centers.append(
                (np.mean(_pts_px[:, 0]), np.mean(_pts_px[:, 1]))
            )

    # Visualization
    _mask_plot = mask_xr.hvplot.image(
        x="X",
        y="Y",
        cmap="viridis",
        title="ROI Annotation Mask (Ground Truth)",
        data_aspect=1,
        flip_yaxis=True,
    )

    # Convert pixel centers back to physical coordinates (only if manual annotations)
    if len(roi_centers) > 0:
        _x_min = float(REF_image_transformed_xr.coords["X"].min())
        _y_min = float(REF_image_transformed_xr.coords["Y"].min())
        _phys_centers = [
            (c[0] * REF_pixel_um + _x_min, c[1] * REF_pixel_um + _y_min)
            for c in roi_centers
        ]
        _centers_plot = hv.Points(_phys_centers).opts(color="red", size=5)
        mask_with_centers = _mask_plot * _centers_plot
    else:
        mask_with_centers = _mask_plot

    mask_with_centers
    return (mask_xr,)


@app.cell
def _(MALDI_transform_0, MALDI_transform_1, mask_xr):
    # Flatten arrays
    _y_true = mask_xr.values.flatten().astype(np.uint8)
    _y_scores_0 = (
        MALDI_transform_0.values.flatten()
        if MALDI_transform_0 is not None
        else np.zeros_like(_y_true, dtype=np.float64)
    )
    _y_scores_6 = (
        MALDI_transform_1.values.flatten()
        if MALDI_transform_1 is not None
        else np.zeros_like(_y_true, dtype=np.float64)
    )

    # ROC AUC
    auc_0 = roc_auc_score(_y_true, _y_scores_0)
    auc_6 = roc_auc_score(_y_true, _y_scores_6)

    _fpr_0, _tpr_0, _ = roc_curve(_y_true, _y_scores_0)
    _fpr_6, _tpr_6, _ = roc_curve(_y_true, _y_scores_6)

    _roc_df_0 = pl.DataFrame(
        {"FPR": _fpr_0, "TPR": _tpr_0, "Iteration": f"0 (AUC={auc_0:.3f})"}
    )
    _roc_df_6 = pl.DataFrame(
        {"FPR": _fpr_6, "TPR": _tpr_6, "Iteration": f"6 (AUC={auc_6:.3f})"}
    )
    _roc_df = pl.concat([_roc_df_0, _roc_df_6])

    roc_plot = _roc_df.hvplot.line(
        x="FPR",
        y="TPR",
        by="Iteration",
        title="ROC Curve",
        width=500,
        height=400,
    ) * hv.Curve([[0, 0], [1, 1]]).opts(color="black", line_dash="dashed")

    # Precision-recall metrics
    _precision_0, _recall_0, _thresholds_0 = precision_recall_curve(
        _y_true, _y_scores_0
    )
    _precision_6, _recall_6, _thresholds_6 = precision_recall_curve(
        _y_true, _y_scores_6
    )

    pr_auc_0 = auc(_recall_0[::-1], _precision_0[::-1])
    pr_auc_6 = auc(_recall_6[::-1], _precision_6[::-1])
    average_precision_0 = average_precision_score(_y_true, _y_scores_0)
    average_precision_6 = average_precision_score(_y_true, _y_scores_6)

    best_threshold_0, best_pixel_f1_0 = best_threshold_from_pr(
        _precision_0, _recall_0, _thresholds_0
    )
    best_threshold_6, best_pixel_f1_6 = best_threshold_from_pr(
        _precision_6, _recall_6, _thresholds_6
    )

    _pr_df_0 = pl.DataFrame(
        {
            "Recall": _recall_0[:-1],
            "Precision": _precision_0[:-1],
            "Iteration": f"0 (PR-AUC={pr_auc_0:.3f})",
        }
    )
    _pr_df_6 = pl.DataFrame(
        {
            "Recall": _recall_6[:-1],
            "Precision": _precision_6[:-1],
            "Iteration": f"6 (PR-AUC={pr_auc_6:.3f})",
        }
    )
    _pr_df = pl.concat([_pr_df_0, _pr_df_6])

    pr_plot = _pr_df.hvplot.line(
        x="Recall",
        y="Precision",
        by="Iteration",
        title="Precision-Recall Curve",
        width=500,
        height=400,
    )

    return (
        auc_0,
        auc_6,
        average_precision_0,
        average_precision_6,
        best_pixel_f1_0,
        best_pixel_f1_6,
        best_threshold_0,
        best_threshold_6,
        pr_auc_0,
        pr_auc_6,
        pr_plot,
        roc_plot,
    )


@app.cell
def _(pr_plot, roc_plot):
    hv.extension("matplotlib")
    (roc_plot + pr_plot).cols(2)


@app.cell
def _(
    MALDI_transform_0,
    MALDI_transform_1,
    REF_image_transformed_xr,
    is_rgb,
    mask_xr,
):
    # Compute correlations and other metrics (use cropped reference)
    _ref_for_analysis = REF_image_transformed_xr
    _mask_flat = mask_xr.values.flatten()
    _ref_flat = (
        rgb_to_grayscale(_ref_for_analysis, method="mean").values.flatten()
        if is_rgb and "S" in _ref_for_analysis.dims
        else _ref_for_analysis.values.flatten()
    )

    _maldi_0_flat = (
        MALDI_transform_0.values.flatten()
        if MALDI_transform_0 is not None
        else np.zeros_like(_mask_flat)
    )
    _maldi_6_flat = (
        MALDI_transform_1.values.flatten()
        if MALDI_transform_1 is not None
        else np.zeros_like(_mask_flat)
    )

    # Correlation with mask
    corr_mask_0 = np.corrcoef(_mask_flat, _maldi_0_flat)[0, 1]
    corr_mask_6 = np.corrcoef(_mask_flat, _maldi_6_flat)[0, 1]

    # Inside/outside ROIs
    _in_mask = _mask_flat > 0
    _out_mask = _mask_flat == 0

    _inside_0 = _maldi_0_flat[_in_mask]
    _inside_6 = _maldi_6_flat[_in_mask]
    _outside_0 = _maldi_0_flat[_out_mask]
    _outside_6 = _maldi_6_flat[_out_mask]

    if np.sum(_in_mask) > 1:
        corr_he_in_0 = np.corrcoef(_ref_flat[_in_mask], _inside_0)[0, 1]
        corr_he_in_6 = np.corrcoef(_ref_flat[_in_mask], _inside_6)[0, 1]

        cv_in_0 = (
            np.std(_inside_0) / np.mean(_inside_0)
            if np.mean(_inside_0) > 0
            else 0.0
        )
        cv_in_6 = (
            np.std(_inside_6) / np.mean(_inside_6)
            if np.mean(_inside_6) > 0
            else 0.0
        )
    else:
        corr_he_in_0, corr_he_in_6 = 0.0, 0.0
        cv_in_0, cv_in_6 = 0.0, 0.0

    if np.sum(_out_mask) > 1:
        corr_he_out_0 = np.corrcoef(_ref_flat[_out_mask], _outside_0)[0, 1]
        corr_he_out_6 = np.corrcoef(_ref_flat[_out_mask], _outside_6)[0, 1]
    else:
        corr_he_out_0, corr_he_out_6 = 0.0, 0.0

    # Correlation between iterations
    if np.sum(_in_mask) > 1:
        corr_0_vs_6_in = np.corrcoef(_inside_0, _inside_6)[0, 1]
    else:
        corr_0_vs_6_in = 0.0

    if np.sum(_out_mask) > 1:
        corr_0_vs_6_out = np.corrcoef(_outside_0, _outside_6)[0, 1]
    else:
        corr_0_vs_6_out = 0.0

    enrichment_ratio_0 = inside_outside_ratio(_inside_0, _outside_0)
    enrichment_ratio_6 = inside_outside_ratio(_inside_6, _outside_6)
    cohens_d_0 = cohens_d(_inside_0, _outside_0)
    cohens_d_6 = cohens_d(_inside_6, _outside_6)

    _ref_binned = digitize_for_nmi(_ref_flat)
    nmi_ref_0 = normalized_mutual_info_score(
        _ref_binned, digitize_for_nmi(_maldi_0_flat)
    )
    nmi_ref_6 = normalized_mutual_info_score(
        _ref_binned, digitize_for_nmi(_maldi_6_flat)
    )
    return (
        cohens_d_0,
        cohens_d_6,
        corr_0_vs_6_in,
        corr_0_vs_6_out,
        corr_he_in_0,
        corr_he_in_6,
        corr_he_out_0,
        corr_he_out_6,
        corr_mask_0,
        corr_mask_6,
        cv_in_0,
        cv_in_6,
        enrichment_ratio_0,
        enrichment_ratio_6,
        nmi_ref_0,
        nmi_ref_6,
    )


@app.cell
def _(
    MALDI_transform_0,
    MALDI_transform_1,
    REF_pixel_um,
    best_threshold_0,
    best_threshold_6,
    mask_xr,
):
    _gt_mask = mask_xr.values.astype(bool)

    (
        boundary_precision_0,
        boundary_recall_0,
        boundary_f1_0,
        mean_surface_distance_um_0,
        hausdorff95_um_0,
    ) = compute_boundary_metrics(
        MALDI_transform_0, best_threshold_0, _gt_mask, REF_pixel_um
    )
    (
        boundary_precision_6,
        boundary_recall_6,
        boundary_f1_6,
        mean_surface_distance_um_6,
        hausdorff95_um_6,
    ) = compute_boundary_metrics(
        MALDI_transform_1, best_threshold_6, _gt_mask, REF_pixel_um
    )
    return (
        boundary_f1_0,
        boundary_f1_6,
        hausdorff95_um_0,
        hausdorff95_um_6,
        mean_surface_distance_um_0,
        mean_surface_distance_um_6,
    )


@app.cell
def _(MALDI_transform_0, MALDI_transform_1, REF_pixel_um, mask_xr):
    _profile = radial_intensity_profile(
        mask_xr.values,
        {
            "Iteration_0": MALDI_transform_0.values,
            "Iteration_6": MALDI_transform_1.values,
        },
        pixel_size=REF_pixel_um,
    )

    _profile_0_arr = _profile["Iteration_0_mean"].to_numpy()
    _profile_6_arr = _profile["Iteration_6_mean"].to_numpy()

    _max_0 = (
        np.nanmax(_profile_0_arr)
        if np.any(np.isfinite(_profile_0_arr))
        else 1.0
    )
    _max_6 = (
        np.nanmax(_profile_6_arr)
        if np.any(np.isfinite(_profile_6_arr))
        else 1.0
    )
    _max_0 = _max_0 if _max_0 > 0 else 1.0
    _max_6 = _max_6 if _max_6 > 0 else 1.0

    radial_profile_df = _profile.rename(
        {
            "distance": "Distance_um",
            "Iteration_0_mean": "Iteration_0",
            "Iteration_6_mean": "Iteration_6",
        }
    ).with_columns(
        (pl.col("Iteration_0") / _max_0).alias("Iteration_0_norm"),
        (pl.col("Iteration_6") / _max_6).alias("Iteration_6_norm"),
        (pl.col("Iteration_0_std") / _max_0).alias("Iteration_0_norm_std"),
        (pl.col("Iteration_6_std") / _max_6).alias("Iteration_6_norm_std"),
    )
    return (radial_profile_df,)


@app.cell
def _(radial_profile_df):
    hv.extension("bokeh")

    _dist = radial_profile_df["Distance_um"].to_numpy()

    # Iteration 0 (Raw)
    _y0 = radial_profile_df["Iteration_0"].to_numpy()
    _std0 = radial_profile_df["Iteration_0_std"].to_numpy()
    _curve_0 = hv.Curve((_dist, _y0), label="Iteration 0").opts(
        color="blue", line_width=2
    )
    _spread_0 = hv.Spread((_dist, _y0, _std0)).opts(color="blue", alpha=0.15)

    # Iteration 6 (Deconvolved)
    _y6 = radial_profile_df["Iteration_6"].to_numpy()
    _std6 = radial_profile_df["Iteration_6_std"].to_numpy()
    _curve_6 = hv.Curve((_dist, _y6), label="Iteration 6").opts(
        color="orange", line_width=2
    )
    _spread_6 = hv.Spread((_dist, _y6, _std6)).opts(color="orange", alpha=0.15)

    radial_profile_plot = (_curve_0 * _spread_0 * _curve_6 * _spread_6).opts(
        title="Intensity Profile relative to Border (Raw ± SD)",
        xlabel="Distance from ROI Border (µm)",
        ylabel="Mean MALDI Intensity",
        width=450,
        height=350,
        legend_position="top_right",
    )

    radial_profile_plot
    return (radial_profile_plot,)


@app.cell
def _(
    MALDI_transform_0,
    MALDI_transform_1,
    REF_image_transformed_xr,
    REF_pixel_um,
    REF_poly_stream,
    mask_xr,
):
    _xs_list = (REF_poly_stream.data or {}).get("xs", [])
    _ys_list = (REF_poly_stream.data or {}).get("ys", [])
    _valid_polygons = [
        (xs, ys) for xs, ys in zip(_xs_list, _ys_list) if len(xs) >= 3
    ]
    _y_len, _x_len = mask_xr.shape

    # Get coordinate offsets for proper physical to pixel conversion
    _x_min = float(REF_image_transformed_xr.coords["X"].min())
    _y_min = float(REF_image_transformed_xr.coords["Y"].min())

    widths_0 = []
    widths_6 = []
    cvs_0 = []
    cvs_6 = []

    def _append_roi_metrics(_crop_mask, _patch_0, _patch_6):
        _inside_0 = _patch_0[_crop_mask == 1]
        _inside_6 = _patch_6[_crop_mask == 1]

        if len(_inside_0) > 1 and np.mean(_inside_0) > 0:
            cvs_0.append(np.std(_inside_0) / np.mean(_inside_0))
        if len(_inside_6) > 1 and np.mean(_inside_6) > 0:
            cvs_6.append(np.std(_inside_6) / np.mean(_inside_6))

        _profile = radial_intensity_profile(
            _crop_mask, {"patch_0": _patch_0, "patch_6": _patch_6}
        )
        _dist_centers_px = _profile["distance"].to_numpy()
        _p_0 = _profile["patch_0_mean"].to_numpy()
        _p_6 = _profile["patch_6_mean"].to_numpy()

        _high_0, _low_0 = edge_rise_width(
            _dist_centers_px, _p_0, normalize="self"
        )
        _high_6, _low_6 = edge_rise_width(
            _dist_centers_px, _p_6, normalize="self"
        )
        _w0 = (
            _low_0 - _high_0
            if _high_0 is not None and _low_0 is not None
            else None
        )
        _w6 = (
            _low_6 - _high_6
            if _high_6 is not None and _low_6 is not None
            else None
        )
        if _w0 is not None and _w0 >= 0:
            widths_0.append(_w0 * REF_pixel_um)
        if _w6 is not None and _w6 >= 0:
            widths_6.append(_w6 * REF_pixel_um)

    if len(_valid_polygons) > 0:
        for _xs, _ys in _valid_polygons:
            # Convert physical coordinates (μm) to pixel indices
            # Account for coordinate offset from cropping
            _pts_px = (
                np.column_stack((_xs, _ys)) - np.array([_x_min, _y_min])
            ) / REF_pixel_um

            _x0, _x1 = (
                int(np.floor(np.min(_pts_px[:, 0]))),
                int(np.ceil(np.max(_pts_px[:, 0]))),
            )
            _y0, _y1 = (
                int(np.floor(np.min(_pts_px[:, 1]))),
                int(np.ceil(np.max(_pts_px[:, 1]))),
            )

            # Pad by 30 pixels to capture background
            _pad = 30
            _x0_pad = max(0, _x0 - _pad)
            _x1_pad = min(_x_len, _x1 + _pad)
            _y0_pad = max(0, _y0 - _pad)
            _y1_pad = min(_y_len, _y1 + _pad)

            _crop_w = _x1_pad - _x0_pad
            _crop_h = _y1_pad - _y0_pad
            if _crop_w <= 0 or _crop_h <= 0:
                continue

            _patch_0_xr = MALDI_transform_0.isel(
                Y=slice(_y0_pad, _y1_pad), X=slice(_x0_pad, _x1_pad)
            )
            _patch_6_xr = MALDI_transform_1.isel(
                Y=slice(_y0_pad, _y1_pad), X=slice(_x0_pad, _x1_pad)
            )

            _crop_mask = mask_from_polygons(
                [(_xs, _ys)],
                _patch_0_xr.coords["X"].values,
                _patch_0_xr.coords["Y"].values,
            ).values

            _append_roi_metrics(
                _crop_mask, _patch_0_xr.values, _patch_6_xr.values
            )
    else:
        _labeled_mask, _n_components = label(mask_xr.values > 0)
        _component_slices = find_objects(_labeled_mask)
        _min_component_area_px = 25

        for _label_idx, _component_slice in enumerate(
            _component_slices, start=1
        ):
            if _component_slice is None:
                continue

            _crop_mask = (
                _labeled_mask[_component_slice] == _label_idx
            ).astype(np.uint8)
            if np.sum(_crop_mask) < _min_component_area_px:
                continue

            _patch_0 = MALDI_transform_0.isel(
                Y=_component_slice[0], X=_component_slice[1]
            ).values
            _patch_6 = MALDI_transform_1.isel(
                Y=_component_slice[0], X=_component_slice[1]
            ).values
            _append_roi_metrics(_crop_mask, _patch_0, _patch_6)

    edge_width_mean_0 = np.mean(widths_0) if len(widths_0) > 0 else 0.0
    edge_width_sd_0 = np.std(widths_0) if len(widths_0) > 0 else 0.0
    edge_width_mean_6 = np.mean(widths_6) if len(widths_6) > 0 else 0.0
    edge_width_sd_6 = np.std(widths_6) if len(widths_6) > 0 else 0.0

    cv_mean_0 = np.mean(cvs_0) if len(cvs_0) > 0 else 0.0
    cv_sd_0 = np.std(cvs_0) if len(cvs_0) > 0 else 0.0
    cv_mean_6 = np.mean(cvs_6) if len(cvs_6) > 0 else 0.0
    cv_sd_6 = np.std(cvs_6) if len(cvs_6) > 0 else 0.0
    return (
        cv_mean_0,
        cv_mean_6,
        cv_sd_0,
        cv_sd_6,
        cvs_0,
        cvs_6,
        edge_width_mean_0,
        edge_width_mean_6,
        edge_width_sd_0,
        edge_width_sd_6,
        widths_0,
        widths_6,
    )


@app.cell
def _(REF_pixel_um, radial_profile_df, widths_0, widths_6):
    hv.extension("bokeh")

    _dist_um = radial_profile_df["Distance_um"].to_numpy()
    _norm_0 = radial_profile_df["Iteration_0_norm"].to_numpy()
    _norm_6 = radial_profile_df["Iteration_6_norm"].to_numpy()

    _t90_0, _t10_0 = edge_rise_width(_dist_um, _norm_0, normalize="none")
    _t90_0 = _dist_um[-1] if _t90_0 is None else _t90_0
    _t10_0 = _dist_um[-1] if _t10_0 is None else _t10_0

    _t90_6, _t10_6 = edge_rise_width(_dist_um, _norm_6, normalize="none")
    _t90_6 = _dist_um[-1] if _t90_6 is None else _t90_6
    _t10_6 = _dist_um[-1] if _t10_6 is None else _t10_6

    lsf_fwhm_um_0 = lsf_fwhm(_dist_um, _norm_0)
    lsf_fwhm_um_6 = lsf_fwhm(_dist_um, _norm_6)
    lsf_fwhm_px_0 = (
        lsf_fwhm_um_0 / REF_pixel_um if np.isfinite(lsf_fwhm_um_0) else np.nan
    )
    lsf_fwhm_px_6 = (
        lsf_fwhm_um_6 / REF_pixel_um if np.isfinite(lsf_fwhm_um_6) else np.nan
    )

    # 1. Knife-edge test plot on global profile
    _curve_0 = hv.Curve((_dist_um, _norm_0), label="Iteration 0 (Raw)").opts(
        color="blue", line_width=2
    )
    _curve_6 = hv.Curve(
        (_dist_um, _norm_6), label="Iteration 6 (Deconvolved)"
    ).opts(color="orange", line_width=2)

    _hline_90 = hv.HLine(0.90).opts(
        color="gray", line_dash="dashed", line_width=1
    )
    _hline_10 = hv.HLine(0.10).opts(
        color="gray", line_dash="dashed", line_width=1
    )

    _vline_90_0 = hv.VLine(_t90_0).opts(
        color="blue", line_dash="dotted", line_width=1.5
    )
    _vline_10_0 = hv.VLine(_t10_0).opts(
        color="blue", line_dash="dotted", line_width=1.5
    )

    _vline_90_6 = hv.VLine(_t90_6).opts(
        color="orange", line_dash="dotted", line_width=1.5
    )
    _vline_10_6 = hv.VLine(_t10_6).opts(
        color="orange", line_dash="dotted", line_width=1.5
    )

    _edge_plot = (
        _curve_0
        * _curve_6
        * _hline_90
        * _hline_10
        * _vline_90_0
        * _vline_10_0
        * _vline_90_6
        * _vline_10_6
    ).opts(
        title="Knife-Edge Test (90% to 10% Intensity Drop)",
        xlabel="Distance from ROI Border (µm)",
        ylabel="Normalized Intensity",
        width=450,
        height=350,
        legend_position="top_right",
    )

    # 2. Boxplot comparing the distribution of individual ROI edge widths
    _df_widths_0 = pl.DataFrame(
        {"Edge Rise Distance (µm)": widths_0, "Iteration": "Iteration 0"}
    )
    _df_widths_6 = pl.DataFrame(
        {"Edge Rise Distance (µm)": widths_6, "Iteration": "Iteration 6"}
    )
    _df_widths = pl.concat([_df_widths_0, _df_widths_6])

    _edge_boxplot = _df_widths.hvplot.box(
        y="Edge Rise Distance (µm)",
        by="Iteration",
        title="Individual ROI Edge Widths",
        legend=False,
        width=450,
        height=350,
        color="Iteration",
        cmap=["blue", "orange"],
    )

    edge_rise_plots = _edge_plot + _edge_boxplot

    edge_width_um_0 = _t10_0 - _t90_0
    edge_width_px_0 = int(np.round(edge_width_um_0 / REF_pixel_um))
    edge_width_um_6 = _t10_6 - _t90_6
    edge_width_px_6 = int(np.round(edge_width_um_6 / REF_pixel_um))
    return (
        edge_rise_plots,
        edge_width_px_0,
        edge_width_px_6,
        edge_width_um_0,
        edge_width_um_6,
        lsf_fwhm_px_0,
        lsf_fwhm_px_6,
        lsf_fwhm_um_0,
        lsf_fwhm_um_6,
    )


@app.cell
def _(
    REF_pixel_um,
    auc_0,
    auc_6,
    average_precision_0,
    average_precision_6,
    best_pixel_f1_0,
    best_pixel_f1_6,
    boundary_f1_0,
    boundary_f1_6,
    cohens_d_0,
    cohens_d_6,
    corr_0_vs_6_in,
    corr_0_vs_6_out,
    corr_he_in_0,
    corr_he_in_6,
    corr_he_out_0,
    corr_he_out_6,
    corr_mask_0,
    corr_mask_6,
    cv_in_0,
    cv_in_6,
    cv_mean_0,
    cv_mean_6,
    cv_sd_0,
    cv_sd_6,
    cvs_0,
    cvs_6,
    edge_rise_plots,
    edge_width_mean_0,
    edge_width_mean_6,
    edge_width_px_0,
    edge_width_px_6,
    edge_width_sd_0,
    edge_width_sd_6,
    edge_width_um_0,
    edge_width_um_6,
    enrichment_ratio_0,
    enrichment_ratio_6,
    hausdorff95_um_0,
    hausdorff95_um_6,
    lsf_fwhm_px_0,
    lsf_fwhm_px_6,
    lsf_fwhm_um_0,
    lsf_fwhm_um_6,
    mean_surface_distance_um_0,
    mean_surface_distance_um_6,
    nmi_ref_0,
    nmi_ref_6,
    pr_auc_0,
    pr_auc_6,
    radial_profile_plot,
    widths_0,
    widths_6,
):
    _display_cv_mean_0 = cv_mean_0 if len(cvs_0) > 0 else cv_in_0
    _display_cv_sd_0 = cv_sd_0 if len(cvs_0) > 1 else 0.0
    _display_cv_mean_6 = cv_mean_6 if len(cvs_6) > 0 else cv_in_6
    _display_cv_sd_6 = cv_sd_6 if len(cvs_6) > 1 else 0.0

    _display_edge_width_mean_0 = (
        edge_width_mean_0 if len(widths_0) > 0 else edge_width_um_0
    )
    _display_edge_width_sd_0 = edge_width_sd_0 if len(widths_0) > 1 else 0.0
    _display_edge_width_mean_6 = (
        edge_width_mean_6 if len(widths_6) > 0 else edge_width_um_6
    )
    _display_edge_width_sd_6 = edge_width_sd_6 if len(widths_6) > 1 else 0.0

    _report = mo.md(
        f"""
        ### Evaluation Metrics (ROI Annotations vs. MALDI)

        | Metric | Iteration 0 (Raw) | Iteration 6 (Deconvolved) | Description |
        |---|---|---|---|
        | **ROC-AUC** | `{auc_0:.4f}` | `{auc_6:.4f}` | Area under the ROC curve (higher is better) |
        | **PR-AUC** | `{pr_auc_0:.4f}` | `{pr_auc_6:.4f}` | Precision-recall area under curve (better for sparse ROIs) |
        | **Average Precision** | `{average_precision_0:.4f}` | `{average_precision_6:.4f}` | Average precision summary of detection quality |
        | **Best Pixel F1** | `{best_pixel_f1_0:.4f}` | `{best_pixel_f1_6:.4f}` | Best F1 over MALDI thresholds against ROI mask |
        | **Intra-ROI CV** | `{_display_cv_mean_0:.4f} ± {_display_cv_sd_0:.4f}` | `{_display_cv_mean_6:.4f} ± {_display_cv_sd_6:.4f}` | Coefficient of variation inside ROIs (lower is smoother) |
        | **Inside/Outside Enrichment** | `{enrichment_ratio_0:.4f}` | `{enrichment_ratio_6:.4f}` | Mean ROI intensity divided by mean background intensity |
        | **Cohen's d (In vs. Out)** | `{cohens_d_0:.4f}` | `{cohens_d_6:.4f}` | Effect size separating ROI and background intensities |
        | **Boundary F1 (@ 2 px)** | `{boundary_f1_0:.4f}` | `{boundary_f1_6:.4f}` | ROI-boundary agreement after thresholding MALDI at best pixel F1 |
        | **Mean Surface Distance** | `{mean_surface_distance_um_0:.2f} µm` | `{mean_surface_distance_um_6:.2f} µm` | Mean bidirectional boundary distance (lower is better) |
        | **95% Hausdorff Distance** | `{hausdorff95_um_0:.2f} µm` | `{hausdorff95_um_6:.2f} µm` | Robust worst-case boundary mismatch (lower is better) |
        | **Edge Rise Distance** | `{_display_edge_width_mean_0:.2f} ± {_display_edge_width_sd_0:.2f} µm` (`{_display_edge_width_mean_0 / REF_pixel_um:.1f} ± {_display_edge_width_sd_0 / REF_pixel_um:.1f} px`) | `{_display_edge_width_mean_6:.2f} ± {_display_edge_width_sd_6:.2f} µm` (`{_display_edge_width_mean_6 / REF_pixel_um:.1f} ± {_display_edge_width_sd_6 / REF_pixel_um:.1f} px`) | Mean individual ROI edge width (90% to 10% drop, lower is sharper) |
        | *Global Edge Rise* | `{edge_width_um_0:.2f} µm` ({edge_width_px_0} px) | `{edge_width_um_6:.2f} µm` ({edge_width_px_6} px) | Global transition width (90% to 10% drop on average profile) |
        | **LSF FWHM** | `{lsf_fwhm_um_0:.2f} µm` (`{lsf_fwhm_px_0:.1f} px`) | `{lsf_fwhm_um_6:.2f} µm` (`{lsf_fwhm_px_6:.1f} px`) | Full width at half maximum of the line-spread function |
        | **Normalized Mutual Information** | `{nmi_ref_0:.4f}` | `{nmi_ref_6:.4f}` | Binned NMI between reference image and MALDI intensity map |

        #### Pearson Correlation Coefficients

        | Metric | Iteration 0 | Iteration 6 | Description |
        |---|---|---|---|
        | **Correlation with Mask (In vs. Out)** | `{corr_mask_0:.4f}` | `{corr_mask_6:.4f}` | Correlation between MALDI signal and binary ROI mask |
        | **Correlation with Reference (Inside ROIs)** | `{corr_he_in_0:.4f}` | `{corr_he_in_6:.4f}` | Correlation between MALDI and reference image inside ROIs |
        | **Correlation with Reference (Outside ROIs)** | `{corr_he_out_0:.4f}` | `{corr_he_out_6:.4f}` | Correlation between MALDI and reference image outside ROIs |

        * **Pearson Correlation between Iteration 0 and Iteration 6:**
          * Inside ROIs: `{corr_0_vs_6_in:.4f}`
          * Outside ROIs: `{corr_0_vs_6_out:.4f}`
        """
    ).callout()

    _plots = mo.vstack(
        [
            mo.md("#### Radial Intensity Profile relative to ROI Border"),
            radial_profile_plot,
            mo.md("#### Edge Rise Distance (Knife-Edge Test & Boxplot)"),
            edge_rise_plots,
        ]
    )
    mo.vstack([_report, _plots])


if __name__ == "__main__":
    app.run()
