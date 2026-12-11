import marimo

__generated_with = "0.26.0"
app = marimo.App(width="full")

with app.setup:
    import json
    from pathlib import Path

    import dask
    import dask.array as da
    import holoviews as hv
    import hvplot.polars
    import hvplot.xarray  # noqa: F401
    import marimo as mo
    import numpy as np
    import panel as pn
    import polars as pl
    import tifffile
    import xarray as xr
    from bokeh import layouts as bkl
    from bokeh.models import (
        BooleanFilter,
        CDSView,
        ColumnDataSource,
        CustomJS,
        Div,
        HoverTool,
        Select,
        Slider,
        Span,
    )
    from bokeh.plotting import figure
    from PIL import Image, ImageDraw
    from scipy import ndimage as ndi
    from scipy.stats import rankdata
    from skimage.filters import threshold_local
    from skimage.morphology import disk, remove_small_holes, remove_small_objects
    from skimage.segmentation import clear_border

    from maldi_deconv.imzml_io import load_dataarray, pixel_sizes
    from maldi_deconv.registration import THRESHOLD_METHODS

    hv.extension("bokeh")

    FLUO_CHANNEL_NAMES = {0: "ch0 - phalloidin", 1: "ch1 - Hoechst"}
    COMPARTMENTS = ("nuc", "cyto", "bg")
    CLASS_COLORS = {
        "nuclear": "#d62728",
        "cytoplasmic": "#1f77b4",
        "cell, uniform": "#2ca02c",
        "background": "#7f7f7f",
        "n/a": "#c7c7c7",
    }
    IMG_OPTS = {
        "x": "X",
        "y": "Y",
        "data_aspect": 1,
        "flip_yaxis": True,
        "rasterize": True,
        "frame_width": 550,
        "xlabel": "X (µm)",
        "ylabel": "Y (µm)",
    }


@app.function
@mo.cache
def norm_maps(path: str) -> dict:
    """Per-pixel TIC and RMS of the registered MALDI cube (one pass over the
    full-resolution store, cached per path)."""
    data = load_dataarray(path, lazy=True).data
    tic, rms = dask.compute(data.sum(0), da.sqrt((data**2).mean(0)))
    return {"TIC": tic, "RMS": rms}


@app.function
def preprocess(img, px_um, sigma_um, bg_sigma_um, p_lo, p_hi):
    """Gaussian denoise, optional background subtraction (subtract a wide
    gaussian), then percentile-normalise to [0, 1]."""
    out = img.astype(np.float32)
    if sigma_um > 0:
        out = ndi.gaussian_filter(out, sigma_um / px_um)
    if bg_sigma_um > 0:
        out = np.clip(out - ndi.gaussian_filter(out, bg_sigma_um / px_um), 0, None)
    lo, hi = np.percentile(out, [p_lo, p_hi])
    return np.clip((out - lo) / max(hi - lo, 1e-12), 0, 1)


@app.function
def threshold_mask(norm, method, factor, manual, block_um, px_um):
    """Foreground mask of a [0, 1] image. Global skimage methods are scaled
    by `factor`; "local" is an adaptive threshold over `block_um` windows
    (offset by `factor`); "manual" uses `manual` directly."""
    if method == "manual":
        return norm > manual, manual
    if method == "local":
        block = int(block_um / px_um) // 2 * 2 + 1
        return norm > threshold_local(norm, block) * factor, None
    thr = THRESHOLD_METHODS[method](norm) * factor
    return norm > thr, float(thr)


@app.function
def postprocess(
    mask, px_um, open_px, min_area_um2, hole_area_um2, grow_px, drop_border
):
    """Morphological clean-up of a semantic nuclei mask."""
    px_area = px_um**2
    if open_px > 0:
        mask = ndi.binary_opening(mask, disk(open_px))
    if hole_area_um2 > 0:
        mask = remove_small_holes(mask, max_size=int(hole_area_um2 / px_area))
    if min_area_um2 > 0:
        mask = remove_small_objects(mask, max_size=int(min_area_um2 / px_area))
    if grow_px > 0:
        mask = ndi.binary_dilation(mask, disk(grow_px))
    elif grow_px < 0:
        mask = ndi.binary_erosion(mask, disk(-grow_px))
    if drop_border:
        mask = clear_border(mask)
    return mask


@app.function
def shapes_to_mask(polys, strokes, width_um, x0, y0, px_um, shape):
    """Rasterise PolyDraw polygons and FreehandDraw brush strokes (µm
    coordinates, as in the stream `.data`) into a boolean mask."""
    ny, nx = shape
    img = Image.new("1", (nx, ny), 0)
    draw = ImageDraw.Draw(img)

    def _px(xs, ys):
        return [((x - x0) / px_um, (y - y0) / px_um) for x, y in zip(xs, ys)]

    for xs, ys in zip(polys.get("xs", []), polys.get("ys", [])):
        if len(xs) >= 3:
            draw.polygon(_px(xs, ys), fill=1, outline=1)
    r = max(width_um / px_um / 2, 0.5)
    for xs, ys in zip(strokes.get("xs", []), strokes.get("ys", [])):
        pts = _px(xs, ys)
        if len(pts) > 1:
            draw.line(pts, fill=1, width=int(2 * r), joint="curve")
        for x, y in pts:
            draw.ellipse((x - r, y - r, x + r, y + r), fill=1)
    return np.array(img, dtype=bool)


@app.function
def mask_edges(mask):
    """1-px outline of a boolean (Y, X) DataArray, NaN elsewhere -- for
    rasterised overlays."""
    edges = mask & ~xr.apply_ufunc(ndi.binary_erosion, mask)
    return edges.where(edges).astype(float)


@app.function
def roi_crop(roi):
    """`isel` kwargs cropping to the bounding box of a boolean ROI array."""
    ys, xs = np.nonzero(roi)
    return {
        "Y": slice(ys.min(), ys.max() + 1),
        "X": slice(xs.min(), xs.max() + 1),
    }


@app.function
def compartment_stats(path, labels, scale, fluo_imgs=None):
    """Mean and variance of every ion image inside each compartment of
    `labels` (1 = nuc, 2 = cyto, 3 = bg, 0 = ignored), at full resolution
    in a single pass over the store. `scale` multiplies every pixel first
    (1/TIC, 1/RMS or 1).

    Also returns correlation coefficients per m/z, as `pearson_*` and
    `spearman_*` (rank correlation, ties averaged):

    - `*_<name>`: between the ion image and each 2-D image of `fluo_imgs`
      ({name: array}), over all analysed pixels (labels > 0)
    - `*_nuc_mask`: between the ion image and the nuclei mask, over cell
      pixels only (nuclei vs cytoplasm; the Pearson one is point-biserial)

    The registered cube is nearest-neighbour up-sampled, so each MALDI pixel
    contributes in proportion to the area it covers in a compartment; means
    and r are exact, but pixel counts are NOT independent samples (no
    p-values).
    """
    data = load_dataarray(path, lazy=True)
    arr = data.data * scale[None].astype(np.float32)
    fluo_imgs = fluo_imgs or {}
    valid = labels > 0
    cells = (labels == 1) | (labels == 2)

    def _z(v):
        v = v.astype(np.float64)
        sd = v.std()
        return (v - v.mean()) / sd if sd > 0 else np.full(v.shape, np.nan)

    tasks, counts = [], {}
    for k, name in enumerate(COMPARTMENTS, start=1):
        w = (labels == k)[None]
        counts[name] = int(w.sum())
        tasks += [
            da.where(w, arr, 0).sum((1, 2), dtype=np.float64),
            da.where(w, arr * arr, 0).sum((1, 2), dtype=np.float64),
        ]
    # Pearson: with z = z-scored fluorescence (0 outside the analysed
    # pixels), sum(ion * z) / n is the covariance with a unit-variance image
    for img in fluo_imgs.values():
        z = np.zeros(labels.shape, np.float32)
        z[valid] = np.nan_to_num(_z(img[valid]))
        tasks.append((arr * z[None]).sum((1, 2), dtype=np.float64))

    # Spearman = Pearson of the ranks: rank every ion image once per pixel
    # set and project it on the pre-ranked targets
    rank_targets = [
        (valid, [_z(rankdata(img[valid])) for img in fluo_imgs.values()]),
        (cells, [_z(rankdata(labels[cells] == 1))]),
    ]

    def _spearman(block):
        return np.array(
            [
                [
                    np.mean(zr * t)
                    for sel, targets in rank_targets
                    for zr in [_z(rankdata(img[sel]))]
                    for t in targets
                ]
                for img in block
            ]
        ).reshape(len(block), -1)

    full = arr.rechunk({1: -1, 2: -1})
    tasks.append(
        full.map_blocks(
            _spearman,
            drop_axis=(1, 2),
            new_axis=1,
            chunks=(full.chunks[0], (len(fluo_imgs) + 1,)),
            dtype=np.float64,
        )
    )
    *res, rho = dask.compute(*tasks)
    s1 = dict(zip(COMPARTMENTS, res[0:6:2]))
    s2 = dict(zip(COMPARTMENTS, res[1:6:2]))

    def _sd(names):
        n = max(sum(counts[k] for k in names), 1)
        mean = sum(s1[k] for k in names) / n
        return np.sqrt(np.maximum(sum(s2[k] for k in names) / n - mean**2, 0))

    cols = {"m/z": data.M_Z.values}
    for name in COMPARTMENTS:
        n = max(counts[name], 1)
        mean = s1[name] / n
        cols[f"mean_{name}"] = mean
        cols[f"var_{name}"] = np.maximum(s2[name] / n - mean**2, 0)
    with np.errstate(all="ignore"):
        for name, cov in zip(fluo_imgs, res[6:]):
            cols[f"pearson_{name}"] = cov / max(int(valid.sum()), 1) / _sd(COMPARTMENTS)
        p = counts["nuc"] / max(counts["nuc"] + counts["cyto"], 1)
        cols["pearson_nuc_mask"] = (
            (cols["mean_nuc"] - cols["mean_cyto"])
            * np.sqrt(p * (1 - p))
            / _sd(("nuc", "cyto"))
        )
    for j, name in enumerate([*fluo_imgs, "nuc_mask"]):
        cols[f"spearman_{name}"] = rho[:, j]
    return pl.DataFrame(cols), counts


@app.function
def metric_label(col):
    """Axis label spelling out how a `localisation` column is computed."""
    fixed = {
        "log2_nuc_cyto": "log2(mean nuc / mean cyto)",
        "d_nuc_cyto": "Cohen's d = (mean nuc − mean cyto) / pooled SD",
        "log2_cell_bg": "log2(max(mean nuc, mean cyto) / mean bg)",
        "mean_nuc": "mean intensity in nuclei",
        "mean_cyto": "mean intensity in cytoplasm",
        "mean_bg": "mean intensity in background",
    }
    kind, _, target = col.partition("_")
    symbols = {"pearson": "Pearson r", "spearman": "Spearman ρ"}
    if col in fixed or kind not in symbols:
        return fixed.get(col, col)
    if target == "nuc_mask":
        return f"{symbols[kind]} (ion image vs nuclei mask, cells only)"
    name = FLUO_CHANNEL_NAMES.get(int(target.removeprefix("ch")), target)
    return f"{symbols[kind]} (ion image vs {name})"


@app.function
def localisation_explorer(df, ratio_thr, cell_thr, x="log2_nuc_cyto", y="log2_cell_bg"):
    """Interactive explorer of the localisation table: a metric-vs-metric
    scatter (both axes selectable) linked to a metric-vs-m/z strip.

    Hover shows the m/z first; the two sliders re-classify every m/z (same
    rules as the notebook, starting from `ratio_thr` / `cell_thr`); click a
    legend entry to hide a class; box / lasso select in either plot
    highlights the same m/z in the other and lists them. Everything is
    client-side JS, so it keeps working in an exported HTML file. Build a
    fresh one per use -- Bokeh models belong to a single document."""
    metrics = [c for c in df.columns if c not in ("m/z", "class")]
    labels = {c: metric_label(c) for c in metrics}
    classes = df["class"].to_list()
    source = ColumnDataSource(
        {c: df[c].to_numpy() for c in metrics}
        | {"mz": df["m/z"].to_numpy(), "class": classes}
    )

    def _hover():
        return HoverTool(
            tooltips=[
                ("m/z", "@mz{%.4f}"),
                ("class", "@class"),
                *((m, f"@{m}{{%.4g}}") for m in metrics),
            ],
            formatters={"@mz": "printf"} | {f"@{m}": "printf" for m in metrics},
        )

    _tools = "pan,wheel_zoom,box_zoom,box_select,lasso_select,tap,reset,save"
    scatter = figure(
        width=760,
        height=480,
        tools=_tools,
        active_scroll="wheel_zoom",
        title="Localisation map",
        x_axis_label=labels[x],
        y_axis_label=labels[y],
    )
    strip = figure(
        width=760,
        height=340,
        tools=_tools,
        active_scroll="wheel_zoom",
        title="Along m/z",
        x_axis_label="m/z",
        y_axis_label=labels[x],
    )
    # one renderer per class (so the legend can hide it), all on one source
    filters, points, strip_points = [], [], []
    for name, color in CLASS_COLORS.items():
        filters.append(BooleanFilter([c == name for c in classes]))
        kw = {
            "source": source,
            "view": CDSView(filter=filters[-1]),
            "color": color,
            "alpha": 0.7,
        }
        points.append(
            scatter.scatter(
                x,
                y,
                size=7,
                legend_label=f"{name} ({classes.count(name)})",
                **kw,
            )
        )
        strip_points.append(strip.scatter("mz", x, size=5, **kw))
        points[-1].js_link("visible", strip_points[-1], "visible")
    scatter.add_layout(scatter.legend[0], "right")
    scatter.legend.click_policy = "hide"
    scatter.add_tools(_hover())
    strip.add_tools(_hover())

    # class thresholds, only drawn on the axes they are defined on
    _span = {"line_dash": "dashed", "line_color": "gray"}
    ratio_spans = [
        Span(dimension=d, visible=x == "log2_nuc_cyto", **_span)
        for d in ("height", "width")
        for _ in range(2)
    ]
    cell_span = Span(dimension="width", visible=y == "log2_cell_bg", **_span)
    for s in ratio_spans:
        (scatter if s.dimension == "height" else strip).add_layout(s)
    scatter.add_layout(cell_span)

    ratio_slider = Slider(
        title="Nuclear / cytoplasmic if |log2 nuc/cyto| ≥",
        start=0,
        end=3,
        step=0.1,
        value=ratio_thr,
        width=380,
    )
    cell_slider = Slider(
        title="Background if log2 cell/bg <",
        start=-2,
        end=3,
        step=0.1,
        value=cell_thr,
        width=380,
    )
    _classify = CustomJS(
        args={
            "source": source,
            "names": list(CLASS_COLORS),
            "filters": filters,
            "items": scatter.legend[0].items,
            "ratio": ratio_slider,
            "cell": cell_slider,
            "ratio_spans": ratio_spans,
            "cell_span": cell_span,
        },
        code="""
        // same rules as the `class` column of the notebook table
        const nc = source.data.log2_nuc_cyto, cb = source.data.log2_cell_bg;
        const cls = source.data["class"];
        const masks = names.map(() => new Array(cls.length).fill(false));
        for (let i = 0; i < cls.length; i++) {
            const k = Number.isNaN(nc[i]) ? 4
                : cb[i] < cell.value ? 3
                : nc[i] >= ratio.value ? 0
                : nc[i] <= -ratio.value ? 1
                : 2;
            cls[i] = names[k];
            masks[k][i] = true;
        }
        names.forEach((name, k) => {
            filters[k].booleans = masks[k];
            const n = masks[k].filter(Boolean).length;
            items[k].label = {value: `${name} (${n})`};
        });
        ratio_spans.forEach((s, j) => {
            s.location = (j % 2 ? 1 : -1) * ratio.value;
        });
        cell_span.location = cell.value;
        source.change.emit();
        """,
    )
    ratio_slider.js_on_change("value", _classify)
    cell_slider.js_on_change("value", _classify)
    for _s, _sign in zip(ratio_spans, (-1, 1, -1, 1)):
        _s.location = _sign * ratio_thr
    cell_span.location = cell_thr

    _options = list(labels.items())
    x_select = Select(title="X axis", value=x, options=_options, width=380)
    y_select = Select(title="Y axis", value=y, options=_options, width=380)
    _axes = CustomJS(
        args={
            "points": points,
            "strip_points": strip_points,
            "xs": x_select,
            "ys": y_select,
            "xax": scatter.xaxis[0],
            "yax": scatter.yaxis[0],
            "sax": strip.yaxis[0],
            "ratio_spans": ratio_spans,
            "cell_span": cell_span,
            "plots": [scatter, strip],
            "labels": labels,
            "legend": scatter.legend[0],
            "overlays": [
                t.overlay
                for p in (scatter, strip)
                for t in p.tools
                if hasattr(t, "overlay")
            ],
        },
        code="""
        // re-point the glyphs (and their selection variants) at the columns
        const set = (r, key, field) => {
            for (const g of [r.glyph, r.selection_glyph, r.nonselection_glyph,
                             r.hover_glyph, r.muted_glyph])
                if (g != null && typeof g === "object") g[key] = {field};
        };
        for (const r of points) {
            set(r, "x", xs.value);
            set(r, "y", ys.value);
        }
        for (const r of strip_points) set(r, "y", xs.value);
        xax.axis_label = labels[xs.value];
        yax.axis_label = labels[ys.value];
        sax.axis_label = labels[xs.value];
        for (const s of ratio_spans) s.visible = xs.value == "log2_nuc_cyto";
        cell_span.visible = ys.value == "log2_cell_bg";
        // hidden select / zoom overlays keep their last data coordinates,
        // which would otherwise be counted when the ranges are refitted
        for (const o of overlays) {
            if (o.left !== undefined) o.left = o.right = o.top = o.bottom = NaN;
            else { o.xs = []; o.ys = []; }
        }
        for (const p of plots) p.reset.emit();
        // the legend markers are drawn from the glyphs: redraw them once
        // the glyphs have been rebuilt
        setTimeout(() => legend.change.emit(), 100);
        """,
    )
    x_select.js_on_change("value", _axes)
    y_select.js_on_change("value", _axes)

    _hint = "<i>Box / lasso select points to list their m/z here.</i>"
    selected = Div(text=_hint, width=170, height=820, styles={"overflow-y": "auto"})
    source.selected.js_on_change(
        "indices",
        CustomJS(
            args={"source": source, "div": selected, "hint": _hint},
            code="""
            const mz = source.selected.indices
                .map((i) => source.data.mz[i])
                .sort((a, b) => a - b);
            div.text = mz.length
                ? `<b>${mz.length} selected m/z</b><br>` +
                  mz.map((v) => v.toFixed(4)).join("<br>")
                : hint;
            """,
        ),
    )
    return bkl.column(
        bkl.row(x_select, y_select),
        bkl.row(ratio_slider, cell_slider),
        bkl.row(bkl.column(scatter, strip), selected),
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Nuclei- vs cytoplasm-localised m/z

    1. Pick a folder with a **registered fluorescence / MALDI pair**
       (output of `nb_registration.py`).
    2. Optionally **draw a ROI** -- only nuclei / cells inside it are used.
    3. **Segment nuclei** (nuclear channel) and **cells** (actin channel);
       each step runs when its button is pressed.
    4. For every m/z compute the mean intensity in **nuclei**, **cytoplasm**
       (cell − nuclei) and **background**, at full fluorescence resolution
       (the registered MALDI cube is nearest-neighbour up-sampled, so no
       re-binning is needed), and classify each m/z by the
       nucleus/cytoplasm and cell/background ratios.
    """)


@app.cell
def _():
    folder_browser = mo.ui.file_browser(
        initial_path=mo.notebook_dir().parent,
        selection_mode="directory",
        multiple=False,
        restrict_navigation=False,
        label="Folder with the registered pair (output of `nb_registration.py`):",
    )
    folder_browser
    return (folder_browser,)


@app.cell
def _(folder_browser):
    mo.stop(
        not folder_browser.value,
        mo.md("Select the folder with the registered pair.").callout(kind="warn"),
    )
    pair_dir = folder_browser.path(0)
    _refs = sorted(p.name for p in pair_dir.glob("*_REFERENCE_registered.ome.zarr"))
    _maldis = sorted(
        p.name for p in pair_dir.glob("*_deconvolved_registered_*.ome.zarr")
    )
    mo.stop(
        not (_refs and _maldis),
        mo.md(f"No registered pair found in `{pair_dir}`").callout(kind="warn"),
    )
    ref_select = mo.ui.dropdown(
        _refs, value=_refs[0], label="Fluorescence (REFERENCE):"
    )
    maldi_select = mo.ui.dropdown(
        _maldis, value=_maldis[0], label="MALDI (registered):"
    )
    mo.vstack([mo.md(f"**Folder:** `{pair_dir}`"), ref_select, maldi_select])
    return maldi_select, pair_dir, ref_select


@app.cell
def _(maldi_select, pair_dir, ref_select):
    fluo = load_dataarray(pair_dir / ref_select.value, lazy=False)
    maldi_path = str(pair_dir / maldi_select.value)
    _maldi = load_dataarray(maldi_path, lazy=True)
    px_um = pixel_sizes(fluo)[0]

    mo.stop(
        fluo.sizes["Y"] != _maldi.sizes["Y"] or fluo.sizes["X"] != _maldi.sizes["X"],
        mo.md(
            f"Grid mismatch: fluo {dict(fluo.sizes)} vs MALDI {dict(_maldi.sizes)}"
        ).callout(kind="danger"),
    )

    _ch = [int(c) for c in fluo.M_Z.values]
    _opts = {FLUO_CHANNEL_NAMES.get(c, f"ch{c}"): c for c in _ch}
    channel_select = mo.ui.dropdown(
        _opts, value=list(_opts)[-1], label="Nuclear channel:"
    )
    mo.vstack(
        [
            mo.md(
                f"Fluorescence `{dict(fluo.sizes)}`, MALDI `{dict(_maldi.sizes)}`, "
                f"pixel **{px_um:.3f} µm**"
            ),
            channel_select,
        ]
    )
    return channel_select, fluo, maldi_path, px_um


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Region of interest

    Pick a drawing tool in the plot toolbar (hover the icons for their names),
    draw, then press **Include drawn** (add to the ROI) or **Erase drawn**
    (cut out of the ROI).

    - **ROI lasso**: hold and drag to draw a closed area (like the registration
      notebook).
    - **ROI polygon**: **double-click to start**, click to add vertices,
      **double-click (or Esc) to finish**.
    - **ROI brush**: hold and drag; the mask uses the *brush width* slider (µm),
      not the on-screen line width.

    With nothing applied the whole image is used. Applying redraws the plot and
    clears the shapes; the dimmed area is outside the current ROI.
    """)


@app.cell
def _():
    get_roi, set_roi = mo.state(None)
    # ROI committed with "Continue" -- downstream cells only see this one
    get_roi_final, set_roi_final = mo.state(None)
    return get_roi, get_roi_final, set_roi, set_roi_final


@app.cell
def _(fluo, px_um):
    _chans = [
        preprocess(fluo.isel(M_Z=i).values, px_um, 0, 0, 1, 99.8)
        for i in range(min(2, fluo.sizes["M_Z"]))
    ]
    # magenta = last channel (Hoechst), green = first channel (phalloidin)
    overview_rgb = xr.DataArray(
        (np.stack([_chans[-1], _chans[0], _chans[-1]], -1) * 255).astype(np.uint8),
        dims=("Y", "X", "band"),
        coords={"Y": fluo.Y, "X": fluo.X, "band": [0, 1, 2]},
    )
    return (overview_rgb,)


@app.cell
def _():
    roi_brush = mo.ui.slider(
        1, 100, step=1, value=20, label="Brush width (µm)", show_value=True
    )
    roi_include = mo.ui.run_button(label="Include drawn", kind="success")
    roi_erase = mo.ui.run_button(label="Erase drawn", kind="warn")
    roi_reset = mo.ui.run_button(label="Reset ROI", kind="danger")
    roi_continue = mo.ui.run_button(label="Continue with this ROI ▶", kind="success")
    mo.vstack(
        [
            mo.hstack(
                [roi_brush, roi_include, roi_erase, roi_reset],
                justify="start",
                align="center",
                wrap=True,
            ),
            roi_continue,
        ],
        gap=0.75,
    )
    return roi_brush, roi_continue, roi_erase, roi_include, roi_reset


@app.cell
def _(fluo, get_roi, overview_rgb):
    hv.extension("bokeh")

    _roi = get_roi()
    _base_opts = {
        "x": "X",
        "y": "Y",
        "data_aspect": 1,
        "flip_yaxis": True,
        "rasterize": True,
        "width": 800,
        "height": 850,
        "hover": False,
    }
    _layers = overview_rgb.hvplot.rgb(
        **_base_opts,
        bands="band",
        title="Overview (magenta: nuclear ch, green: actin) -- draw the ROI",
    )
    if _roi is not None:
        _out = xr.DataArray(~_roi, dims=("Y", "X"), coords={"Y": fluo.Y, "X": fluo.X})
        _layers = _layers * _out.where(_out).astype(float).hvplot.image(
            **_base_opts, cmap=["#000000"], alpha=0.6, colorbar=False
        )

    # three independent drawing sources (same pattern as nb_registration)
    _lasso = hv.Polygons([]).opts(
        fill_alpha=0.15, fill_color="yellow", line_color="yellow", line_width=2
    )
    _poly = hv.Polygons([]).opts(
        fill_alpha=0.15, fill_color="yellow", line_color="yellow", line_width=2
    )
    _strokes = hv.Path([]).opts(color="orange", line_width=6, alpha=0.7)
    roi_lasso_stream = hv.streams.FreehandDraw(
        source=_lasso, tooltip="ROI lasso (closed area)"
    )
    roi_poly_stream = hv.streams.PolyDraw(
        source=_poly, show_vertices=True, tooltip="ROI polygon"
    )
    roi_brush_stream = hv.streams.FreehandDraw(source=_strokes, tooltip="ROI brush")

    (_layers * _lasso * _poly * _strokes).opts(active_tools=["pan", "wheel_zoom"])
    return roi_brush_stream, roi_lasso_stream, roi_poly_stream


@app.cell
def _(
    fluo,
    get_roi,
    px_um,
    roi_brush,
    roi_brush_stream,
    roi_continue,
    roi_erase,
    roi_include,
    roi_lasso_stream,
    roi_poly_stream,
    roi_reset,
    set_roi,
    set_roi_final,
):
    _cur = get_roi()
    if roi_continue.value:
        # wrap in a dict so "no ROI" (whole image) is distinct from "not confirmed"
        set_roi_final({"roi": None if _cur is None else _cur.copy()})
    elif roi_reset.value:
        set_roi(None)
    elif roi_include.value or roi_erase.value:
        _areas = {
            k: roi_lasso_stream.data.get(k, []) + roi_poly_stream.data.get(k, [])
            for k in ("xs", "ys")
        }
        _drawn = shapes_to_mask(
            _areas,
            roi_brush_stream.data,
            roi_brush.value,
            float(fluo.X[0]),
            float(fluo.Y[0]),
            px_um,
            (fluo.sizes["Y"], fluo.sizes["X"]),
        )
        if not _drawn.any():
            mo.output.replace(mo.md("Nothing drawn yet.").callout(kind="warn"))
        elif roi_include.value:
            set_roi(_drawn if _cur is None else _cur | _drawn)
        else:
            set_roi(~_drawn if _cur is None else _cur & ~_drawn)


@app.cell
def _(fluo, get_roi_final):
    _final = get_roi_final()
    mo.stop(
        _final is None,
        mo.md(
            "Draw the ROI (optional -- none = whole image), then press "
            "**Continue with this ROI ▶**. The rest of the notebook waits for it."
        ).callout(kind="info"),
    )
    _roi = _final["roi"]
    roi_mask = xr.DataArray(
        np.ones((fluo.sizes["Y"], fluo.sizes["X"]), bool) if _roi is None else _roi,
        dims=("Y", "X"),
        coords={"Y": fluo.Y, "X": fluo.X},
        name="roi",
    )
    mo.md(
        f"ROI used downstream: **{'whole image' if _roi is None else f'{_roi.mean():.1%} of the image'}**"
        " (draw more and press Continue again to update)"
    )
    return (roi_mask,)


@app.cell
def _():
    nuc_form = (
        mo.vstack(
            [
                mo.md("**Pre-processing**"),
                mo.hstack(
                    [
                        mo.md("{sigma}"),
                        mo.md("{bg}"),
                        mo.md("{p_lo}"),
                        mo.md("{p_hi}"),
                    ],
                    wrap=True,
                    justify="start",
                    gap=1.5,
                ),
                mo.md("**Threshold**"),
                mo.hstack(
                    [
                        mo.md("{method}"),
                        mo.md("{factor}"),
                        mo.md("{manual}"),
                        mo.md("{block}"),
                    ],
                    wrap=True,
                    justify="start",
                    gap=1.5,
                ),
                mo.md("**Post-processing**"),
                mo.hstack(
                    [
                        mo.md("{open_px}"),
                        mo.md("{min_area}"),
                        mo.md("{hole_area}"),
                        mo.md("{grow}"),
                        mo.md("{border}"),
                    ],
                    wrap=True,
                    justify="start",
                    gap=1.5,
                ),
            ],
            gap=0.5,
        )
        .batch(
            sigma=mo.ui.slider(
                0,
                3,
                step=0.1,
                value=0.5,
                label="Gaussian σ (µm)",
                show_value=True,
            ),
            bg=mo.ui.slider(
                0,
                50,
                step=1,
                value=30,
                label="Background σ (µm, 0 = off)",
                show_value=True,
            ),
            p_lo=mo.ui.number(0, 50, step=0.1, value=1.0, label="Norm. low percentile"),
            p_hi=mo.ui.number(
                50, 100, step=0.1, value=99.8, label="Norm. high percentile"
            ),
            method=mo.ui.dropdown(
                [*THRESHOLD_METHODS, "local", "manual"],
                value="li",
                label="Threshold method",
            ),
            factor=mo.ui.slider(
                0.3,
                2.0,
                step=0.05,
                value=1.0,
                label="Threshold × factor",
                show_value=True,
            ),
            manual=mo.ui.slider(
                0,
                1,
                step=0.01,
                value=0.2,
                label="Manual threshold",
                show_value=True,
            ),
            block=mo.ui.slider(
                5,
                100,
                step=1,
                value=30,
                label="Local block (µm)",
                show_value=True,
            ),
            open_px=mo.ui.slider(
                0,
                10,
                step=1,
                value=2,
                label="Opening radius (px)",
                show_value=True,
            ),
            min_area=mo.ui.slider(
                0,
                200,
                step=1,
                value=50,
                label="Min object area (µm²)",
                show_value=True,
            ),
            hole_area=mo.ui.slider(
                0,
                200,
                step=1,
                value=30,
                label="Fill holes up to (µm²)",
                show_value=True,
            ),
            grow=mo.ui.slider(
                -10,
                10,
                step=1,
                value=0,
                label="Grow (+) / shrink (−) (px)",
                show_value=True,
            ),
            border=mo.ui.checkbox(False, label="Drop objects touching border"),
        )
        .form(submit_button_label="Segment nuclei", bordered=True)
    )
    nuc_form
    return (nuc_form,)


@app.cell
def _(channel_select, fluo, nuc_form, px_um):
    mo.stop(
        nuc_form.value is None,
        mo.md("Set the parameters and press **Segment nuclei**.").callout(),
    )
    _p = nuc_form.value
    nuc_norm = preprocess(
        fluo.sel(M_Z=channel_select.value).values,
        px_um,
        _p["sigma"],
        _p["bg"],
        _p["p_lo"],
        _p["p_hi"],
    )
    return (nuc_norm,)


@app.cell
def _(fluo, nuc_form, nuc_norm, px_um, roi_mask):
    _p = nuc_form.value
    _raw_mask, _thr = threshold_mask(
        nuc_norm, _p["method"], _p["factor"], _p["manual"], _p["block"], px_um
    )
    _mask = (
        postprocess(
            _raw_mask,
            px_um,
            _p["open_px"],
            _p["min_area"],
            _p["hole_area"],
            _p["grow"],
            _p["border"],
        )
        & roi_mask.values
    )
    nuclei_mask = xr.DataArray(
        _mask,
        dims=("Y", "X"),
        coords={"Y": fluo.Y, "X": fluo.X},
        name="nuclei",
    )
    _n_obj = ndi.label(_mask)[1]
    mo.md(
        f"Threshold: **{'adaptive' if _thr is None else f'{_thr:.3f}'}** · "
        f"objects: **{_n_obj}** · area fraction: **{_mask.mean():.1%}**"
    )
    return (nuclei_mask,)


@app.cell
def _(channel_select, fluo, nuc_norm, nuclei_mask):
    _raw = fluo.sel(M_Z=channel_select.value)
    _norm = _raw.copy(data=nuc_norm)
    _overlay = mask_edges(nuclei_mask).hvplot.image(
        **IMG_OPTS, cmap=["#ff2a2a"], aggregator="max", colorbar=False
    )
    (
        _raw.hvplot.image(
            **IMG_OPTS,
            cmap="gray",
            clim=(0, float(_raw.quantile(0.995))),
            title="Raw",
        )
        + (
            _norm.hvplot.image(
                **IMG_OPTS, cmap="gray", title="Pre-processed + mask edges"
            )
            * _overlay
        )
        + nuclei_mask.astype(np.uint8).hvplot.image(
            **IMG_OPTS, cmap="gray", title="Nuclei mask"
        )
    ).cols(3)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Cells

    Cell mask from the actin channel; **cytoplasm = cells − nuclei**,
    **background = ROI − cells**. Nuclei are always part of the cells.
    """)


@app.cell
def _(fluo):
    _ch = [int(c) for c in fluo.M_Z.values]
    _opts = {FLUO_CHANNEL_NAMES.get(c, f"ch{c}"): c for c in _ch}
    cell_form = (
        mo.vstack(
            [
                mo.md("**Pre-processing**"),
                mo.hstack(
                    [mo.md("{channel}"), mo.md("{sigma}"), mo.md("{bg}")],
                    wrap=True,
                    justify="start",
                    gap=1.5,
                ),
                mo.md("**Threshold**"),
                mo.hstack(
                    [mo.md("{method}"), mo.md("{factor}"), mo.md("{manual}")],
                    wrap=True,
                    justify="start",
                    gap=1.5,
                ),
                mo.md("**Post-processing**"),
                mo.hstack(
                    [mo.md("{close}"), mo.md("{min_area}")],
                    wrap=True,
                    justify="start",
                    gap=1.5,
                ),
            ],
            gap=0.5,
        )
        .batch(
            channel=mo.ui.dropdown(
                _opts, value=next(iter(_opts)), label="Cell channel:"
            ),
            sigma=mo.ui.slider(
                0,
                5,
                step=0.1,
                value=1.2,
                label="Gaussian σ (µm)",
                show_value=True,
            ),
            bg=mo.ui.slider(
                0,
                100,
                step=1,
                value=33,
                label="Background σ (µm, 0 = off)",
                show_value=True,
            ),
            method=mo.ui.dropdown(
                [*THRESHOLD_METHODS, "manual"],
                value="li",
                label="Threshold method",
            ),
            factor=mo.ui.slider(
                0.3,
                2.0,
                step=0.05,
                value=1.0,
                label="Threshold × factor",
                show_value=True,
            ),
            manual=mo.ui.slider(
                0,
                1,
                step=0.01,
                value=0.1,
                label="Manual threshold",
                show_value=True,
            ),
            close=mo.ui.slider(
                0,
                20,
                step=1,
                value=0,
                label="Closing radius (px)",
                show_value=True,
            ),
            min_area=mo.ui.slider(
                0,
                2000,
                step=10,
                value=100,
                label="Min object area (µm²)",
                show_value=True,
            ),
        )
        .form(submit_button_label="Segment cells", bordered=True)
    )
    cell_form
    return (cell_form,)


@app.cell
def _(cell_form, fluo, nuclei_mask, px_um, roi_mask):
    mo.stop(
        cell_form.value is None,
        mo.md("Set the parameters and press **Segment cells**.").callout(),
    )
    _p = cell_form.value
    _raw = fluo.sel(M_Z=_p["channel"])
    _norm = preprocess(_raw.values, px_um, _p["sigma"], _p["bg"], 1, 99.8)
    _mask, _ = threshold_mask(_norm, _p["method"], _p["factor"], _p["manual"], 0, px_um)
    if _p["close"] > 0:
        _mask = ndi.binary_closing(_mask, disk(_p["close"]))
    _mask = ndi.binary_fill_holes(_mask)
    _mask = postprocess(_mask, px_um, 0, _p["min_area"], 0, 0, False)
    cell_mask = nuclei_mask.copy(
        data=(_mask | nuclei_mask.values) & roi_mask.values
    ).rename("cells")

    mo.vstack(
        [
            mo.md(
                f"Cell area: **{cell_mask.values.mean():.1%}** of image · "
                f"cytoplasm: **{(cell_mask & ~nuclei_mask).values.mean():.1%}**"
            ),
            (
                _raw.hvplot.image(
                    **IMG_OPTS,
                    cmap="gray",
                    clim=(0, float(_raw.quantile(0.995))),
                    title="Cell channel + mask edges",
                )
                * mask_edges(cell_mask).hvplot.image(
                    **IMG_OPTS,
                    cmap=["#00e5ff"],
                    aggregator="max",
                    colorbar=False,
                )
                * mask_edges(nuclei_mask).hvplot.image(
                    **IMG_OPTS,
                    cmap=["#ff2a2a"],
                    aggregator="max",
                    colorbar=False,
                )
                + (
                    cell_mask.astype(np.uint8) + nuclei_mask.astype(np.uint8)
                ).hvplot.image(
                    **IMG_OPTS,
                    cmap=["black", "#1f9e89", "#fde725"],
                    colorbar=False,
                    title="Compartments (teal: cytoplasm, yellow: nuclei)",
                )
            ),
        ]
    )
    return (cell_mask,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## m/z localisation

    Every ion image is averaged over **nuclei**, **cytoplasm** and
    **background** at full resolution. Metrics per m/z:

    - `log2_nuc_cyto` -- log2(mean nuclei / mean cytoplasm): > 0 nuclear, < 0 cytoplasmic
    - `d_nuc_cyto` -- Cohen's d nuclei vs cytoplasm (difference in pooled-SD units;
      robust to the duplicated pixels of the up-sampled cube)
    - `log2_cell_bg` -- log2(max(mean nuclei, mean cytoplasm) / mean background):
      is the ion enriched in *some* cell compartment, or is it matrix /
      off-cell signal? (max, so small nuclei don't dilute nuclear ions)
    - `pearson_ch<i>`, `spearman_ch<i>` -- Pearson / Spearman (rank) correlation
      between the ion image and fluorescence channel *i*, over all analysed
      pixels (nuclei + cytoplasm + background)
    - `pearson_nuc_mask`, `spearman_nuc_mask` -- the same against the nuclei
      mask, over cell pixels only (nuclei vs cytoplasm)

    The **guard band** drops pixels within that distance of a nuclear edge from
    both nuclei and cytoplasm, so MALDI pixels straddling the boundary
    (5 µm pixels vs ~10-15 µm nuclei) don't blur the contrast.
    """)


@app.cell
def _():
    stats_form = (
        mo.hstack(
            [mo.md("{norm}"), mo.md("{guard}")],
            wrap=True,
            justify="start",
            gap=1.5,
        )
        .batch(
            norm=mo.ui.dropdown(
                ["none", "TIC", "RMS"],
                value="RMS",
                label="MALDI normalisation",
            ),
            guard=mo.ui.slider(
                0,
                10,
                step=0.5,
                value=0,
                label="Guard band around nuclear edge (µm)",
                show_value=True,
            ),
        )
        .form(submit_button_label="Compute m/z localisation", bordered=True)
    )
    stats_form
    return (stats_form,)


@app.cell
def _(cell_mask, fluo, maldi_path, nuclei_mask, px_um, roi_mask, stats_form):
    mo.stop(
        stats_form.value is None,
        mo.md(
            "Press **Compute m/z localisation** (first run reads the full MALDI store twice, ~30 s)."
        ).callout(),
    )
    _p = stats_form.value
    _nuc, _cell, _roi = nuclei_mask.values, cell_mask.values, roi_mask.values

    with mo.status.spinner("Per-pixel TIC / RMS maps (cached after the first run)…"):
        _maps = norm_maps(maldi_path)

    if _p["guard"] > 0:
        _g = _p["guard"] / px_um
        _core_nuc = _nuc & (ndi.distance_transform_edt(_nuc) > _g)
        _core_cyto = _cell & ~_nuc & (ndi.distance_transform_edt(~_nuc) > _g)
    else:
        _core_nuc, _core_cyto = _nuc, _cell & ~_nuc

    compartments = np.zeros(_nuc.shape, np.int8)
    compartments[_roi & ~_cell] = 3
    compartments[_core_cyto] = 2
    compartments[_core_nuc] = 1
    compartments[_maps["TIC"] <= 0] = 0  # outside the MALDI acquisition

    if _p["norm"] == "none":
        scale_map = np.ones(_nuc.shape, np.float32)
    else:
        _m = _maps[_p["norm"]]
        with np.errstate(divide="ignore"):
            scale_map = np.where(_m > 0, 1 / _m, 0).astype(np.float32)

    with mo.status.spinner("Averaging every m/z over nuclei / cytoplasm / background…"):
        comp_stats, comp_counts = compartment_stats(
            maldi_path,
            compartments,
            scale_map,
            {f"ch{int(c)}": fluo.sel(M_Z=c).values for c in fluo.M_Z.values},
        )

    mo.md(
        " · ".join(
            f"{k}: **{v * px_um**2 / 1e3:.1f}k µm²**" for k, v in comp_counts.items()
        )
        + f" · normalisation **{_p['norm']}**, guard **{_p['guard']} µm**"
    )
    return comp_counts, comp_stats, compartments, scale_map


@app.cell
def _(channel_select):
    ratio_thr = mo.ui.slider(
        0,
        3,
        step=0.1,
        value=0.5,
        label="Nuclear / cytoplasmic if |log2 nuc/cyto| ≥",
        show_value=True,
    )
    cell_thr = mo.ui.slider(
        -2,
        3,
        step=0.1,
        value=0.5,
        label="Background if log2 cell/bg <",
        show_value=True,
    )
    class_filter = mo.ui.multiselect(
        ["nuclear", "cytoplasmic", "cell, uniform", "background", "n/a"],
        value=["nuclear", "cytoplasmic"],
        label="Show classes",
    )
    sort_select = mo.ui.dropdown(
        {
            "log2 nuc/cyto ↓ (nuclear first)": ("log2_nuc_cyto", True),
            "log2 nuc/cyto ↑ (cytoplasmic first)": ("log2_nuc_cyto", False),
            "Cohen's d ↓": ("d_nuc_cyto", True),
            "Cohen's d ↑": ("d_nuc_cyto", False),
            "log2 cell/bg ↓": ("log2_cell_bg", True),
            "Pearson r nuclear channel ↓": (
                f"pearson_ch{channel_select.value}",
                True,
            ),
            "Pearson r nuclei mask ↓": ("pearson_nuc_mask", True),
            "Spearman ρ nuclear channel ↓": (
                f"spearman_ch{channel_select.value}",
                True,
            ),
            "Spearman ρ nuclei mask ↓": ("spearman_nuc_mask", True),
            "mean nuclei ↓": ("mean_nuc", True),
        },
        value="log2 nuc/cyto ↓ (nuclear first)",
        label="Sort by",
    )
    mo.hstack(
        [
            mo.vstack([ratio_thr, cell_thr]),
            mo.vstack([class_filter, sort_select]),
        ],
        align="start",
        wrap=True,
        gap=2,
    )
    return cell_thr, class_filter, ratio_thr, sort_select


@app.cell
def _(cell_thr, comp_stats, ratio_thr):
    _mn, _mc, _mb = (comp_stats[f"mean_{k}"].to_numpy() for k in COMPARTMENTS)
    _vn, _vc = (
        comp_stats["var_nuc"].to_numpy(),
        comp_stats["var_cyto"].to_numpy(),
    )
    with np.errstate(all="ignore"):
        _metrics = {
            "log2_nuc_cyto": np.log2(_mn / _mc),
            "d_nuc_cyto": (_mn - _mc) / np.sqrt((_vn + _vc) / 2),
            "log2_cell_bg": np.log2(np.maximum(_mn, _mc) / _mb),
            **{
                c: comp_stats[c].to_numpy()
                for c in comp_stats.columns
                if c.startswith(("pearson_", "spearman_"))
            },
        }
    localisation = (
        pl.DataFrame(
            {
                "m/z": comp_stats["m/z"],
                **{k: np.where(np.isfinite(v), v, np.nan) for k, v in _metrics.items()},
                "mean_nuc": _mn,
                "mean_cyto": _mc,
                "mean_bg": _mb,
            }
        )
        .with_columns(pl.selectors.float().fill_nan(None))
        .with_columns(
            pl.when(pl.col("log2_nuc_cyto").is_null())
            .then(pl.lit("n/a"))
            .when(pl.col("log2_cell_bg") < cell_thr.value)
            .then(pl.lit("background"))
            .when(pl.col("log2_nuc_cyto") >= ratio_thr.value)
            .then(pl.lit("nuclear"))
            .when(pl.col("log2_nuc_cyto") <= -ratio_thr.value)
            .then(pl.lit("cytoplasmic"))
            .otherwise(pl.lit("cell, uniform"))
            .alias("class")
        )
        .select("m/z", "class", pl.exclude("m/z", "class"))
    )
    return (localisation,)


@app.cell
def _(class_filter, localisation, sort_select):
    _col, _desc = sort_select.value
    ranking_table = mo.ui.table(
        localisation.filter(pl.col("class").is_in(class_filter.value)).sort(
            _col, descending=_desc, nulls_last=True
        ),
        selection="single",
        page_size=15,
        format_mapping={
            c: "{:.4g}" for c in localisation.columns if c not in ("m/z", "class")
        }
        | {"m/z": "{:.4f}"},
        label="Select an m/z to inspect",
    )
    _counts = localisation.group_by("class").len().sort("len", descending=True)
    mo.vstack(
        [
            ranking_table,
            mo.md("**m/z per class**"),
            mo.ui.table(_counts, selection=None, show_column_summaries=False),
        ]
    )
    return (ranking_table,)


@app.cell
def _(cell_thr, localisation, ratio_thr):
    # interactive localisation map (also written by the export below); its
    # sliders start from the notebook ones and only re-classify inside the widget
    pn.pane.Bokeh(localisation_explorer(localisation, ratio_thr.value, cell_thr.value))


@app.cell
def _(
    cell_mask,
    channel_select,
    compartments,
    fluo,
    localisation,
    maldi_path,
    nuclei_mask,
    ranking_table,
    roi_mask,
    scale_map,
    sort_select,
):
    _row = ranking_table.value
    _col, _desc = sort_select.value
    _mz = (
        _row["m/z"][0]
        if len(_row)
        else localisation.sort(_col, descending=_desc, nulls_last=True)["m/z"][0]
    )
    _crop = roi_crop(roi_mask.values)
    _ion = load_dataarray(maldi_path, lazy=True).sel(M_Z=_mz).compute() * xr.DataArray(
        scale_map, dims=("Y", "X"), coords={"Y": fluo.Y, "X": fluo.X}
    )
    _nuc = fluo.sel(M_Z=channel_select.value)

    # per-pixel intensity distributions in nuclei vs cytoplasm
    _vals = {
        k: _ion.values[compartments == i] for i, k in enumerate(COMPARTMENTS, start=1)
    }
    _hi = float(
        np.quantile(np.concatenate([v for v in _vals.values() if v.size]), 0.995)
    )
    _edges_hist = np.linspace(0, _hi, 60)
    _hists = hv.Overlay(
        [
            hv.Histogram(np.histogram(v, _edges_hist, density=True), label=k).opts(
                alpha=0.5
            )
            for k, v in _vals.items()
            if v.size
        ]
    ).opts(
        frame_width=450,
        frame_height=300,
        xlabel="intensity",
        title="Per-pixel distribution",
        legend_position="top_right",
    )

    _outlines = mask_edges(nuclei_mask.isel(**_crop)).hvplot.image(
        **IMG_OPTS, cmap=["#ffffff"], aggregator="max", colorbar=False
    ) * mask_edges(cell_mask.isel(**_crop)).hvplot.image(
        **IMG_OPTS, cmap=["#00e5ff"], aggregator="max", colorbar=False
    )
    _ion_c, _nuc_c = _ion.isel(**_crop), _nuc.isel(**_crop)

    mo.vstack(
        [
            mo.md(f"### m/z {_mz:.4f}"),
            mo.ui.table(
                localisation.filter(pl.col("m/z") == _mz),
                selection=None,
                show_column_summaries=False,
            ),
            (
                _nuc_c.hvplot.image(
                    **IMG_OPTS,
                    cmap="gray",
                    clim=(0, float(_nuc_c.quantile(0.995))),
                    title="Nuclear channel",
                )
                + (
                    _ion_c.hvplot.image(
                        **IMG_OPTS,
                        cmap="viridis",
                        clim=(0, float(_ion_c.quantile(0.995))),
                        title=f"m/z {_mz:.4f} (white: nuclei, cyan: cells)",
                    )
                    * _outlines
                )
                + _hists
            ).cols(2),
        ]
    )


@app.cell
def _(fluo, localisation, maldi_path, roi_mask, scale_map):
    _crop = roi_crop(roi_mask.values)
    _cube = load_dataarray(maldi_path, lazy=True)
    _scale = xr.DataArray(
        scale_map, dims=("Y", "X"), coords={"Y": fluo.Y, "X": fluo.X}
    ).isel(**_crop)
    _roi_c = roi_mask.isel(**_crop)

    def _tile(mz):
        _img = (_cube.sel(M_Z=mz).isel(**_crop).compute() * _scale).where(_roi_c)
        return _img.hvplot.image(
            x="X",
            y="Y",
            data_aspect=1,
            flip_yaxis=True,
            rasterize=True,
            frame_width=280,
            cmap="viridis",
            colorbar=False,
            xaxis=None,
            yaxis=None,
            clim=(0, float(_img.quantile(0.995))),
            title=f"{mz:.4f}",
        )

    _top_nuc = localisation.filter(pl.col("class") == "nuclear").sort(
        "log2_nuc_cyto", descending=True
    )["m/z"][:6]
    _top_cyto = localisation.filter(pl.col("class") == "cytoplasmic").sort(
        "log2_nuc_cyto"
    )["m/z"][:6]
    with mo.status.spinner("Loading top ion images…"):
        _out = [mo.md("### Top nuclear m/z")]
        _out.append(
            hv.Layout([_tile(m) for m in _top_nuc]).cols(3)
            if len(_top_nuc)
            else mo.md("_none_")
        )
        _out.append(mo.md("### Top cytoplasmic m/z"))
        _out.append(
            hv.Layout([_tile(m) for m in _top_cyto]).cols(3)
            if len(_top_cyto)
            else mo.md("_none_")
        )
    mo.vstack(_out)


@app.cell
def _(pair_dir):
    export_dir = mo.ui.text(
        value=str(pair_dir / "nuclei_mz_export"),
        label="Export folder",
        full_width=True,
    )
    export_button = mo.ui.run_button(
        label="Export masks, table and map", kind="success"
    )
    mo.vstack(
        [
            mo.md(
                "## Export\n\nWrites the **masks** (TIFF, pixel size in the "
                "metadata), the **m/z table** (CSV, all classes) and the "
                "**localisation map** (stand-alone interactive HTML) for the "
                "current settings."
            ),
            export_dir,
            export_button,
        ]
    )
    return export_button, export_dir


@app.cell
def _(
    cell_form,
    cell_mask,
    cell_thr,
    channel_select,
    comp_counts,
    compartments,
    export_button,
    export_dir,
    localisation,
    maldi_path,
    nuc_form,
    nuclei_mask,
    pair_dir,
    px_um,
    ratio_thr,
    ref_select,
    roi_mask,
    stats_form,
):
    mo.stop(not export_button.value)
    _dir = Path(export_dir.value).expanduser()
    _dir.mkdir(parents=True, exist_ok=True)

    # masks: 0 / 255 for the binary ones, 0-3 labels for the compartments
    # actually averaged (after the guard band and the MALDI footprint)
    _nuc, _cell = nuclei_mask.values, cell_mask.values
    _masks = {
        "roi_mask": roi_mask.values * np.uint8(255),
        "nuclei_mask": _nuc * np.uint8(255),
        "cell_mask": _cell * np.uint8(255),
        "cytoplasm_mask": (_cell & ~_nuc) * np.uint8(255),
        "compartments_labels": compartments.astype(np.uint8),
    }
    for _name, _arr in _masks.items():
        tifffile.imwrite(
            _dir / f"{_name}.tif",
            _arr,
            imagej=True,
            resolution=(1 / px_um, 1 / px_um),
            metadata={"axes": "YX", "unit": "um"},
            compression="zlib",
        )

    localisation.sort("m/z").write_csv(_dir / "mz_localisation.csv")

    pn.Column(
        pn.pane.Markdown(
            f"## m/z localisation -- {Path(maldi_path).name}\n\n"
            f"Normalisation **{stats_form.value['norm']}**, guard band "
            f"**{stats_form.value['guard']} µm**; nuclear / cytoplasmic if "
            f"|log2 nuc/cyto| ≥ **{ratio_thr.value}**, background if "
            f"log2 cell/bg < **{cell_thr.value}**."
        ),
        pn.pane.Bokeh(
            localisation_explorer(localisation, ratio_thr.value, cell_thr.value)
        ),
    ).save(
        _dir / "localisation_map.html",
        resources="inline",
        title="m/z localisation map",
    )

    (_dir / "parameters.json").write_text(
        json.dumps(
            {
                "fluorescence": str(pair_dir / ref_select.value),
                "maldi": maldi_path,
                "pixel_um": px_um,
                "nuclear_channel": channel_select.value,
                "nuclei_segmentation": nuc_form.value,
                "cell_segmentation": cell_form.value,
                "stats": stats_form.value,
                "ratio_threshold": ratio_thr.value,
                "cell_bg_threshold": cell_thr.value,
                "compartment_labels": dict(
                    zip(COMPARTMENTS, range(1, len(COMPARTMENTS) + 1))
                ),
                "compartment_pixels": comp_counts,
            },
            indent=2,
        )
    )
    mo.md(
        f"Exported to `{_dir}`:\n\n"
        + "\n".join(f"- `{p.name}`" for p in sorted(_dir.iterdir()))
    ).callout(kind="success")


if __name__ == "__main__":
    app.run()
