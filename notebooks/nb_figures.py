import marimo

__generated_with = "0.26.0"
app = marimo.App(width="full")

with app.setup(hide_code=True):
    import re
    import warnings
    from pathlib import Path

    import holoviews as hv
    import hvplot.polars
    import hvplot.xarray  # noqa: F401
    import marimo as mo
    import numpy as np
    import polars as pl
    import xarray as xr
    from pyimzml.ImzMLParser import ImzMLParser

    from maldi_deconv.imzml_io import load_dataarray
    from maldi_deconv.plotting import (
        decay_curve_group_overlay,
        hv_mpl_svg_render,
    )

    hv.extension("matplotlib")
    hv.output(backend="matplotlib", fig="svg")

    # Base peak used as the intensity-ratio reference (m/z).
    BASE_PEAK_MZ = 760.5851


@app.function
def load_decay_curves(paths: dict, group_col: str) -> pl.DataFrame:
    """Read one ``Decay_Profile.csv`` per label and stack them.

    ``paths`` maps a label (e.g. attenuator setting, tissue) to its CSV; the
    label ends up in ``group_col``. Older CSVs use ``pass_num`` instead of
    ``PASS_NUM`` and are renamed.
    """
    curves = []
    for label, path in paths.items():
        df = pl.read_csv(path)
        if "pass_num" in df.columns:
            df = df.rename({"pass_num": "PASS_NUM"})
        curves.append(df.with_columns(pl.lit(label).alias(group_col)))
    return pl.concat(curves)


@app.function
def require_files(*paths: Path) -> None:
    """Stop the cell with a callout if any of ``paths`` is missing."""
    missing = [p for p in paths if not p.exists()]
    mo.stop(
        bool(missing),
        mo.md(
            "Missing input(s) under `DATA_DIR`:\n\n"
            + "\n".join(f"- `{p}`" for p in missing)
        ).callout(kind="warn"),
    )


@app.cell(hide_code=True)
def _():
    mo.outline()
    return


@app.cell(hide_code=True)
def _():
    data_dir_input = mo.ui.text(
        value=str(mo.notebook_dir().parent / "data"),
        label="`DATA_DIR` (root of the data folder)",
        full_width=True,
    )
    mo.vstack(
        [
            mo.md(
                "All figures below read from paths relative to this folder "
                "(`decay_curve/SMALDI 5/...`)."
            ),
            data_dir_input,
        ]
    )
    return (data_dir_input,)


@app.cell(hide_code=True)
def _(data_dir_input):
    DATA_DIR = Path(data_dir_input.value).expanduser()
    DECAY_DIR = DATA_DIR / "decay_curve" / "SMALDI 5"
    return (DECAY_DIR,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Intensity Ratio with respect to peak (manual)
    """)
    return


@app.cell
def _(DECAY_DIR):
    _manual_file = (
        DECAY_DIR
        / "Cerebellum"
        / "DHAP_positive_A43.5_20260615_laser realigned"
        / "multiple_passes_filtered.ome.zarr"
    )
    require_files(_manual_file)

    # The store's time axis comes back as a 0-based ITERATION index (see
    # save_dataarray); here it holds ablation passes, numbered from 1.
    _data_xr = load_dataarray(_manual_file).sortby("M_Z")
    _data_xr = _data_xr.rename({"ITERATION": "PASS_NUM"})
    _data_xr = _data_xr.assign_coords(PASS_NUM=_data_xr.PASS_NUM + 1)

    # Actual m/z coordinate closest to the nominal base peak; reused below
    # to drop the (trivially constant) reference from the ratio table.
    ref_mz = float(_data_xr.M_Z.sel(M_Z=BASE_PEAK_MZ, method="nearest"))
    intensity_ratios_xr = _data_xr / _data_xr.sel(M_Z=ref_mz)

    # mean intensity per peak, across all pixels/passes, computed on raw (pre-ratio) data
    _intensity_by_mz = (
        _data_xr.mean(dim=[d for d in _data_xr.dims if d != "M_Z"])
        .compute()
        .to_dataframe(name="mean_intensity")
        .reset_index()
    )
    intensity_order = (
        pl.from_pandas(_intensity_by_mz)
        .rename({"M_Z": "m/z"})
        .sort("mean_intensity", descending=True)
    )
    return intensity_order, intensity_ratios_xr, ref_mz


@app.cell
def _(intensity_order, intensity_ratios_xr, ref_mz):
    _df = (
        pl.from_pandas(
            intensity_ratios_xr.compute().to_dataframe().reset_index()
        )
        .rename({"ion_intensity": "intensity_ratio"})
        .filter(pl.col("M_Z") != ref_mz)
        .filter(
            pl.col("intensity_ratio").is_finite()
        )  # drop inf/nan from div-by-zero pixels
    )

    pass_summary = (
        _df.group_by(["M_Z", "PASS_NUM"])
        .agg(
            pl.col("intensity_ratio").mean().alias("mean_ratio"),
            (
                pl.col("intensity_ratio").std()
                / pl.col("intensity_ratio").count().sqrt()
            ).alias("sem_ratio"),
        )
        .sort(["M_Z", "PASS_NUM"])
        .rename({"M_Z": "m/z", "PASS_NUM": "pass_num"})
        .join(intensity_order, on="m/z", how="left")
        .sort(["mean_intensity", "pass_num"], descending=[True, False])
    )
    return (pass_summary,)


@app.cell
def _(pass_summary, ref_mz):
    # How much does each lipid's relative intensity (ratio vs the base peak)
    # vary across ablation passes? For each m/z we take the mean ratio per
    # pass and measure the spread across passes relative to that lipid's own
    # average.
    #
    #   cv_pct         = std(mean_ratio) / mean(mean_ratio) * 100
    #   max_dev_pct    = max|mean_ratio - avg| / avg * 100   (worst single pass)
    #   range_pct      = (max - min) / avg * 100             (full swing)
    #
    # The "did not vary more than XX%" statement is the maximum of max_dev_pct
    # over all lipids (the worst-case single-pass deviation from the mean).
    variation_by_mz = (
        pass_summary.group_by("m/z")
        .agg(
            pl.col("mean_ratio").mean().alias("avg_ratio"),
            pl.col("mean_ratio").std().alias("std_ratio"),
            pl.col("mean_ratio").min().alias("min_ratio"),
            pl.col("mean_ratio").max().alias("max_ratio"),
            pl.col("mean_intensity").first().alias("mean_intensity"),
        )
        .with_columns(
            (pl.col("std_ratio") / pl.col("avg_ratio") * 100).alias("cv_pct"),
            (
                pl.max_horizontal(
                    (pl.col("max_ratio") - pl.col("avg_ratio")).abs(),
                    (pl.col("avg_ratio") - pl.col("min_ratio")).abs(),
                )
                / pl.col("avg_ratio")
                * 100
            ).alias("max_dev_pct"),
            (
                (pl.col("max_ratio") - pl.col("min_ratio"))
                / pl.col("avg_ratio")
                * 100
            ).alias("range_pct"),
        )
        .sort("mean_intensity", descending=True)
    )

    mo.vstack(
        [
            mo.md(
                f"""
    **Relative intensity variation across passes** (ratio vs m/z
    {ref_mz:.4f}, worst-case lipid):

    | Metric | Value |
    | :--- | ---: |
    | max single-pass deviation from mean | {variation_by_mz["max_dev_pct"].max():.1f}% |
    | max coefficient of variation (CV) | {variation_by_mz["cv_pct"].max():.1f}% |
    | max full range (max-min)/mean | {variation_by_mz["range_pct"].max():.1f}% |
    """
            ),
            variation_by_mz,
        ]
    )
    return


@app.cell
def _(intensity_ratios_xr):
    hv.output(backend="bokeh")

    _pass_nums = [1, 3, 5, 9]

    _grid = hv.GridSpace(kdims=["m/z", "Pass"])
    for _p in _pass_nums:
        for _mz in intensity_ratios_xr.M_Z.values:
            _img_data = intensity_ratios_xr.sel(PASS_NUM=_p, M_Z=_mz).values
            _grid[_mz, _p] = hv.Image(_img_data, kdims=["x", "y"]).opts(
                colorbar=False, cmap="viridis"
            )

    _grid.opts(
        shared_xaxis=True,
        shared_yaxis=True,
        plot_size=200,
        axiswise=True,
    )
    _grid
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # TIC Image of each ablation pass (manual)
    """)
    return


@app.cell
def _(DECAY_DIR):
    _folder = DECAY_DIR / "Cerebellum" / "DHAP_positive_A43.5"
    require_files(_folder)

    _path_list = sorted(
        _folder.glob("*.imzml"),
        key=lambda p: int(re.search(r"(\d+)pass", p.name).group(1)),
    )
    mo.stop(
        not _path_list,
        mo.md(f"No `.imzml` files in `{_folder}`.").callout(kind="warn"),
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _parsers = [ImzMLParser(p) for p in _path_list]

    _n_passes = len(_parsers)
    _coords0 = _parsers[0].coordinates
    _max_x = max(c[0] for c in _coords0)
    _max_y = max(c[1] for c in _coords0)

    _tic_cube = np.zeros((_n_passes, _max_y, _max_x), dtype=np.float32)

    for _p_idx, _parser in enumerate(_parsers):
        for _spec_idx, (_x, _y, _z) in enumerate(_parser.coordinates):
            _mzs, _ints = _parser.getspectrum(_spec_idx)
            _tic_cube[_p_idx, _y - 1, _x - 1] = _ints.sum()

    tic_passes_xr = xr.DataArray(
        _tic_cube,
        coords={
            "PASS_NUM": np.arange(1, _n_passes + 1),
            "Y": np.arange(1, _max_y + 1),
            "X": np.arange(1, _max_x + 1),
        },
        dims=["PASS_NUM", "Y", "X"],
        name="TIC",
    )
    return (tic_passes_xr,)


@app.cell
def _(tic_passes_xr):
    _pass_vals = sorted(tic_passes_xr.coords["PASS_NUM"].values.tolist())

    _tic_grid = hv.NdLayout(
        {
            int(p): hv.Image(
                tic_passes_xr.sel(PASS_NUM=p),
                kdims=["X", "Y"],
                vdims=["TIC"],
            ).opts(
                colorbar=False,
                cmap="viridis",
                data_aspect=1,
                xlabel="x [μm]",
                ylabel="y [μm]",
                title=f"Pass {int(p)}",
            )
            for p in _pass_vals
        },
        kdims=["PASS_NUM"],
    ).cols(3)

    hv_mpl_svg_render(_tic_grid)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Decay Curves of 3 laser energy settings
    """)
    return


@app.cell
def _(DECAY_DIR):
    hv.extension("matplotlib")

    _base = DECAY_DIR / "Cerebellum"
    _settings = {
        "A42": _base / "DHAP_positive_A42" / "Decay_Profile.csv",
        "A43.5": _base / "DHAP_positive_A43.5" / "Decay_Profile.csv",
        "A45": _base / "DHAP_positive_A45" / "Decay_Profile.csv",
    }
    require_files(*_settings.values())

    hv_mpl_svg_render(
        decay_curve_group_overlay(
            load_decay_curves(_settings, "Attenuator"),
            group_col="Attenuator",
            x_col="PASS_NUM",
            y_col="value",
            yerr_col="error",
            title="Decay Curves – 3 Laser Energy Settings (Cerebellum)",
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Decay curves from cerebellum and kidney with the same laser energy setting
    """)
    return


@app.cell
def _(DECAY_DIR):
    _tissues = {
        "Cerebellum": DECAY_DIR
        / "Cerebellum"
        / "DHAP_positive_A43.5"
        / "Decay_Profile.csv",
        "Kidney": DECAY_DIR / "Kidney" / "DHAP_pos_kidney" / "Decay_Profile.csv",
    }
    require_files(*_tissues.values())

    hv_mpl_svg_render(
        decay_curve_group_overlay(
            load_decay_curves(_tissues, "Tissue Type"),
            group_col="Tissue Type",
            x_col="PASS_NUM",
            y_col="value",
            yerr_col="error",
            colors={"Cerebellum": "#1f77b4", "Kidney": "#d62728"},
            markers={"Cerebellum": "o", "Kidney": "s"},
            title="Decay Curves – Cerebellum vs Kidney (DHAP, A43.5, Positive-Ion Mode)",
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Decay curve of negative mode
    """)
    return


@app.cell
def _(DECAY_DIR):
    _base = DECAY_DIR / "Cerebellum"
    _neg_settings = {
        "A42": _base / "DHAP_NEG_A42" / "Decay_Profile.csv",
        "A43.5": _base / "DHAP_NEG_A43.5" / "Decay_Profile.csv",
    }
    require_files(*_neg_settings.values())

    hv_mpl_svg_render(
        decay_curve_group_overlay(
            load_decay_curves(_neg_settings, "Attenuator"),
            group_col="Attenuator",
            x_col="PASS_NUM",
            y_col="value",
            yerr_col="error",
            colors={"A42": "#1f77b4", "A43.5": "#ff7f0e"},
            markers={"A42": "o", "A43.5": "s"},
            title="Decay Curves – Negative Mode Cerebellum",
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Decay curves of different matrices
    """)
    return


@app.cell
def _(DECAY_DIR):
    _base = DECAY_DIR / "Cerebellum"
    _settings = {
        "DHB_A43.5": _base / "DHB_positive_A43.5" / "Decay_Profile.csv",
        "CHCA_A42": _base / "CHCA_positive_A42" / "Decay_Profile.csv",
        "DHAP_A43.5": _base / "DHAP_positive_A43.5" / "Decay_Profile.csv",
    }
    require_files(*_settings.values())

    matrix_overlay = decay_curve_group_overlay(
        load_decay_curves(_settings, "Matrix Type"),
        group_col="Matrix Type",
        x_col="PASS_NUM",
        y_col="value",
        yerr_col="error",
        title="Decay Curves – Matrix (Cerebellum, Positive-Ion Mode)",
    )

    hv_mpl_svg_render(matrix_overlay)
    return (matrix_overlay,)


@app.cell
def _(matrix_overlay):
    hv_mpl_svg_render(hv.Layout(matrix_overlay.values()).cols(3))
    return


if __name__ == "__main__":
    app.run()
