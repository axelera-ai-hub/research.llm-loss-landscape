import os
from glob import glob
from types import SimpleNamespace
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.scale import SymmetricalLogTransform, AsinhTransform
import configurations as cfg
from analysis import (
    Metric,
    filter_perturb_labels,
    load_results,
    get_analyzed_data,
    fit_predictive_model,
    get_interp_data_labels,
    get_data_labels,
)

FIG_DPI = 300
TINY_SIZE = 4
SMALLER_SIZE = 5
SMALL_SIZE = 6
MEDIUM_SIZE = 8
BIG_SIZE = 10
BIGGER_SIZE = 12
SINGLE_COLUMN_FIGURE_WIDTH = 3.325  # inch
DOUBLE_COLUMN_FIGURE_WIDTH = 7  # inch
FONT_FAMILY = "serif"
MATH_FONT = "cm"
LOSS_PLOT_TRANSFORM = AsinhTransform(linear_width=1.0)
# SymmetricalLogTransform(base=10, linthresh=1, linscale=10)
PARAM_COUNT_TO_SCATTER_SIZE = lambda _N: _N * 1e-8 + 5
FIG_DIR = "./figs"
os.makedirs(FIG_DIR, exist_ok=True)
SNR_COLORIZER = mpl.colorizer.Colorizer(
    norm=mpl.colors.Normalize(cfg.PERTURB_DBS[0], cfg.PERTURB_DBS[-1]),
    cmap="viridis",
)
COLOR_NULL_MODEL = "tab:blue"
COLOR_FULL_MODEL = "tab:orange"


def MODEL_TO_SCATTER_MARKER(_model):
    if _model.endswith("-it") or _model.endswith("-Instruct"):
        return "D"
    else:
        return "o"


def MODEL_TO_LATEX_MARKER(_model):
    if MODEL_TO_SCATTER_MARKER(_model) == "D":
        return r"$\mdlgblkdiamond$"
    else:
        return r"$\mdlgblkcircle$"


def LABEL_TO_SCATTER_COLOR(_label):
    if "base" in _label or "comparison" in _label:
        return "k"
    elif _label.startswith("int") or _label.startswith("mxfp"):
        return "#15b01a" if _label.endswith("_gptq") else "#e50000"
    elif _label.startswith("perturbed"):
        return "m"
    else:
        return "y"


def MODEL_LABEL_TO_SCATTER_ALPHA(_model, _label):
    if "base" in _label:
        return 0.5
    else:
        return 0.25


def GEMMA_3_MODEL_TO_COLOR(_model):
    if _model.startswith("google/gemma-3-270m"):
        return "red"
    elif _model.startswith("google/gemma-3-1b"):
        return "orange"
    elif _model.startswith("google/gemma-3-4b"):
        return "green"
    elif _model.startswith("google/gemma-3-12b"):
        return "blue"
    elif _model.startswith("google/gemma-3-27b"):
        return "purple"
    else:
        return "k"


plt.rc("font", family=FONT_FAMILY)
plt.rc("mathtext", fontset=MATH_FONT)
plt.rc("font", size=SMALL_SIZE)  # controls default text sizes
plt.rc("axes", titlesize=MEDIUM_SIZE)  # fontsize of the axes title
plt.rc("axes", labelsize=MEDIUM_SIZE)  # fontsize of the x and y labels
plt.rc("xtick", labelsize=SMALL_SIZE)  # fontsize of the tick labels
plt.rc("ytick", labelsize=SMALL_SIZE)  # fontsize of the tick labels
plt.rc("legend", fontsize=SMALL_SIZE)  # legend fontsize
plt.rc("figure", titlesize=MEDIUM_SIZE)  # fontsize of the figure title
plt.rc("figure", labelsize=MEDIUM_SIZE)  # fontsize of the figure labels
# plt.rc("text", usetex=True)  # use LaTeX for text rendering
# mpl.rcParams["text.latex.preamble"] = [r"\usepackage{amsmath}"]
plt.rc("text.latex", preamble=r"\usepackage{amsmath}")

LINK_STYLE_A = dict(
    color="orange",
    linestyle=(0, (0.1, 2)),
    linewidth=1,
    dash_capstyle="round",
    alpha=0.5,
    zorder=3,
)
LINK_STYLE_B = dict(
    color="teal",
    linestyle=(0, (0.1, 2)),
    linewidth=1,
    dash_capstyle="round",
    alpha=0.5,
    zorder=0,
)


def good_model_name_of(_model):
    return _model.split("/")[-1]
    # return _model.replace("/", ":")


def good_metric_name_of(_metric):
    return repr(_metric)


def good_format_name_of(_format):
    if _format == "base":
        return "float"
    elif _format.endswith("_gptq"):
        return f"{good_format_name_of(_format[:-5])} (GPTQ)"
    elif _format.startswith("int"):
        return _format
    elif _format.startswith("mxfp"):
        return _format[:5]
    else:
        return _format


def _plot_typical_metric_comparison(_ax, _res, _model, _label, _metric, **line_kwargs):
    # _x = _res[_model].typical_metrics[_label].snr

    # _y00 = _res[_model].typical_metrics["base"].metric0[_metric.task][_metric.name]
    _y0 = _res[_model].typical_metrics[_label].metric0[_metric.task][_metric.name]
    _y = _res[_model].typical_metrics[_label].metric[_metric.task][_metric.name]
    # _z00 = _res[_res[_model].compare_against_model_name].typical_metrics["base"].metric0[_metric.task][_metric.name]
    _z0 = (
        _res[_res[_model].compare_against_model_name]
        .typical_metrics[_label]
        .metric0[_metric.task][_metric.name]
    )
    _z = (
        _res[_res[_model].compare_against_model_name]
        .typical_metrics[_label]
        .metric[_metric.task][_metric.name]
    )

    _ax.plot(
        _y0,
        _z0,
        marker="o",
        alpha=0.5,
        zorder=2,
        **line_kwargs,
    )
    _ax.plot(
        _y,
        _z,
        linestyle="-",
        linewidth=0.5,
        alpha=0.5,
        zorder=1,
        **line_kwargs,
    )
    _ax.set_aspect("equal", adjustable="box")
    _min = min(_y.min(), _z.min()) * 0.95
    _max = 10.0  # max(_y.max(), _z.max()) / 0.95

    _ax.plot(
        [_min, _max], [_min, _max], linestyle=":", linewidth=0.5, color="gray", zorder=0
    )

    _ax.set_xlim([_min, _max])
    _ax.set_ylim([_min, _max])


def _plot_typical_metric(
    _ax,
    _res,
    _model,
    _label,
    _metric,
    _plot_label=None,
    _plot_base=False,
    **line_kwargs,
):
    _x = _res[_model].typical_metrics[_label].snr
    _y00 = _res[_model].typical_metrics["base"].metric0[_metric.task][_metric.name]
    _y0 = _res[_model].typical_metrics[_label].metric0[_metric.task][_metric.name]
    _y = _res[_model].typical_metrics[_label].metric[_metric.task][_metric.name]

    if _label != "base":
        _ax.axhline(
            y=_y00,
            linestyle=":",
            linewidth=0.5,
            zorder=0,
            **line_kwargs,
        )
    _ax.axhline(
        y=_y0,
        linestyle="--",
        linewidth=0.5,
        zorder=1,
        **line_kwargs,
    )
    _latex_model_name = good_model_name_of(_model)
    _ax.plot(
        _x,
        _y,
        linestyle="-",
        linewidth=0.5,
        alpha=0.5,
        zorder=2,
        **line_kwargs,
        label=(_latex_model_name,) + (None,) * (_y.shape[-1] - 1),
    )


def _plot_interp_metric(_ax, _res, _model, _label, _metric):
    _x = _res[_model].interp_metrics[_label].snr
    _y = _res[_model].interp_metrics[_label].metric[_metric.task][_metric.name]

    _ax.plot(
        _x,
        _y,
        color=LABEL_TO_SCATTER_COLOR(_label),
        linestyle="-",
        linewidth=1.5,
        alpha=0.5,
        zorder=3,
    )
    _ax.plot(
        _x[0],
        _y[0],
        color=LABEL_TO_SCATTER_COLOR(_label),
        marker=(
            MODEL_TO_SCATTER_MARKER(_res[_model].compare_against_model_name)
            if _label == "comparison"
            else MODEL_TO_SCATTER_MARKER(_model)
        ),
        alpha=0.75,
        zorder=3,
    )


def _scatter_kwargs(_model, _label, _res):
    _N = _res[_model].typical_metrics[_label].p_dimensionality
    return dict(
        marker=MODEL_TO_SCATTER_MARKER(_model),
        s=PARAM_COUNT_TO_SCATTER_SIZE(_N),
        c=LABEL_TO_SCATTER_COLOR(_label),
        alpha=MODEL_LABEL_TO_SCATTER_ALPHA(_model, _label),
        linewidth=0.5,
        label=f"{_model}:{_label}",
    )


def _plot_metrics_scatter(
    _ax,
    _res,
    _model,
    _label,
    _metric_a,
    _metric_b,
    line_pt_it=False,
    line_base_quant=False,
):
    _x = _res[_model].typical_metrics[_label].metric0[_metric_a.task][_metric_a.name]
    _y = _res[_model].typical_metrics[_label].metric0[_metric_b.task][_metric_b.name]
    if line_pt_it and not _model.endswith("-it"):
        __x = (
            _res[_res[_model].compare_against_model_name]
            .typical_metrics[_label]
            .metric0[_metric_a.task][_metric_a.name]
        )
        __y = (
            _res[_res[_model].compare_against_model_name]
            .typical_metrics[_label]
            .metric0[_metric_b.task][_metric_b.name]
        )
        _plot_link(_ax, _x, _y, __x, __y, **LINK_STYLE_A)
    if line_base_quant and _label != "base":
        __label = _label.replace("_gptq", "") if _label.endswith("_gptq") else "base"
        __x = (
            _res[_model]
            .typical_metrics[__label]
            .metric0[_metric_a.task][_metric_a.name]
        )
        __y = (
            _res[_model]
            .typical_metrics[__label]
            .metric0[_metric_b.task][_metric_b.name]
        )
        _plot_link(_ax, _x, _y, __x, __y, **LINK_STYLE_B)
    _ax.scatter(
        _x,
        _y,
        **_scatter_kwargs(_model, _label, _res),
        zorder=1,
    )
    _ax.set_box_aspect(1)


def _plot_comparison_scatter(
    _ax,
    _y,
    _y_pred,
    _y_test,
    _y_test_pred,
    color="r",
):
    _ax.plot(
        (-2, 2),
        (-2, 2),
        "k:",
        alpha=0.5,
        linewidth=0.5,
        zorder=0,
    )
    _ax.scatter(
        _y.squeeze(),
        _y_pred.squeeze(),
        BIGGER_SIZE * 5,
        marker="s",
        facecolors="none",
        edgecolor=color,
        alpha=0.4,
        zorder=1,
    )
    _ax.scatter(
        _y_test.squeeze(),
        _y_test_pred.squeeze(),
        SMALLER_SIZE,
        marker="s",
        facecolors=color,
        edgecolor=color,
        alpha=0.8,
        zorder=2,
    )
    _ax.set_xlim([-0.05, 1.05])
    _ax.set_ylim([-0.05, 1.05])
    _ax.set_aspect("equal", adjustable="box")


def _plot_predictive_model_features(_ax, _res0, _res1):
    _ax[0].plot(
        [-1, 1],
        [0, 0],
        linestyle="-",
        linewidth=0.5,
        alpha=0.5,
        color="k",
        zorder=0,
    )
    _ax[1].plot(
        [cfg.SNR_LOW - cfg.SNR_DELTA, cfg.SNR_HIGH + 3 * cfg.SNR_DELTA],
        [0, 0],
        linestyle="-",
        linewidth=0.5,
        alpha=0.5,
        color="k",
        zorder=0,
    )
    _ax[1].plot(
        cfg.DBS[::-1],
        _res1.coef[:-1],
        linestyle="-",
        linewidth=2.5,
        alpha=0.25,
        color=COLOR_FULL_MODEL,
        zorder=1,
    )
    _ax[0].stem(
        0,
        _res1.intercept,
        COLOR_FULL_MODEL,
        basefmt="none",
    )
    _ax[1].stem(
        np.concatenate([cfg.DBS[::-1], np.array([cfg.SNR_HIGH + 2 * cfg.SNR_DELTA])]),
        _res1.coef,
        COLOR_FULL_MODEL,
        basefmt="none",
    )
    _ax[0].stem(
        0,
        _res0.intercept,
        COLOR_NULL_MODEL,
        basefmt="none",
    )
    _ax[1].stem(
        np.array([cfg.SNR_HIGH + 2 * cfg.SNR_DELTA]),
        _res0.coef,
        COLOR_NULL_MODEL,
        basefmt="none",
    )

    _ax[0].set_xticks([0], [""])
    _xt, _xtl = _ax[1].get_xticks(), _ax[1].get_xticklabels()
    _ax[1].set_xticks(
        np.concatenate([_xt, np.array([cfg.SNR_HIGH + 2 * cfg.SNR_DELTA])]),
        _xtl + [r"$\infty$"],
    )
    _ymin0, _ymax0 = _ax[0].get_ylim()
    _ymin1, _ymax1 = _ax[1].get_ylim()
    _ylim = max(abs(_ymin0), abs(_ymin1), abs(_ymax0), abs(_ymax1))
    _ax[0].set_ylim([-_ylim, _ylim])
    _ax[0].set_xlim([-0.5, 0.5])
    _ax[1].set_xlim([cfg.SNR_LOW - cfg.SNR_DELTA, cfg.SNR_HIGH + 3 * cfg.SNR_DELTA])
    _ax[1].sharey(_ax[0])
    _ax[1].get_yaxis().set_visible(False)
    _ax[1].get_xaxis().set_inverted(True)


def _plot_link(_ax, _x0, _y0, _x1, _y1, **kwargs):
    _ax.plot(
        [_x0, _x1],
        [_y0, _y1],
        **kwargs,
    )
    # _ax.arrow(
    #     _x0,
    #     _y0,
    #     _x1 - _x0,
    #     _y1 - _y0,
    #     color=None,
    #     alpha=kwargs.get("alpha", 1.0),
    #     length_includes_head=True,
    #     linewidth=0.0,
    #     width=0.0,
    #     head_width=0.1,
    #     head_length=0.15,
    #     edgecolor=None,
    #     facecolor=kwargs.get("color", "k"),
    #     fill=True,
    #     zorder=kwargs.get("zorder", 3),
    # )


def _plot_metrics_scatter_perturbed(_ax, _res, _models, _metric_a, _metric_b):
    for _m in _models:
        _x0 = _res[_m].typical_metrics["base"].metric0[_metric_a.task][_metric_a.name]
        _y0 = _res[_m].typical_metrics["base"].metric0[_metric_b.task][_metric_b.name]
        _ax.scatter(
            _x0,
            _y0,
            **_scatter_kwargs(_m, "base", _res),
            zorder=2,
        )
        for _s in cfg.PERTURB_SEEDS:
            # _x1, _y1, _t = [], [], cfg.PERTURB_DBS
            for _i, _snr in enumerate(cfg.PERTURB_DBS[::-1]):
                _label = f"perturbed_{_s}_{int(_snr)}"
                _x1 = (
                    _res[_m]
                    .typical_metrics[_label]
                    .metric0[_metric_a.task][_metric_a.name]
                )
                _y1 = (
                    _res[_m]
                    .typical_metrics[_label]
                    .metric0[_metric_b.task][_metric_b.name]
                )
                _ax.plot(
                    [_x0, _x1],
                    [_y0, _y1],
                    linewidth=1.5,
                    linestyle="-",
                    solid_capstyle="round",
                    alpha=0.25,
                    color=SNR_COLORIZER.cmap(1.0 - _i / (len(cfg.PERTURB_DBS) - 1)),
                    zorder=0,
                )
                if _snr >= cfg.PERTURB_SNR_THRESHOLD:
                    _N = _res[_m].typical_metrics["base"].p_dimensionality
                    _ax.scatter(
                        _x1,
                        _y1,
                        marker=MODEL_TO_SCATTER_MARKER(_m),
                        s=PARAM_COUNT_TO_SCATTER_SIZE(_N),
                        color=SNR_COLORIZER.cmap(1.0 - _i / (len(cfg.PERTURB_DBS) - 1)),
                        alpha=0.5,
                        linewidth=0.5,
                        zorder=1,
                    )
                _x0, _y0 = _x1, _y1


def clear_existing_figs():
    for _f in glob(f"{FIG_DIR}/*.pdf"):
        os.remove(_f)


# Outline of the letter "w" in Computer Modern bold math italic, the font of $\bm{w}$
# in the paper's text (font CMMIB10 of the AMS fonts, version 003.002, SIL Open Font
# License 1.1). Units of 1/1000 em: the start point, then three control points for
# each cubic segment. matplotlib's mathtext has no such font, so the outline is drawn
# directly.
_CMMIB10_W = """
556 355 560 370 566 395 566 400 566 422 550 444
519 444 503 444 466 436 453 391 436 328 418 255
402 187 394 152 394 139 394 126 394 99 397 100
397 94 397 89 370 28 312 28 231 28 231 89
231 110 231 152 243 199 283 301 291 321 301 345
301 362 301 420 243 452 188 452 82 452 32 316
32 296 32 282 47 282 56 282 68 282 75 282
79 295 112 406 166 416 182 416 188 416 199 416
199 395 199 372 189 347 177 316 138 219 123 170
123 128 123 18 219 -8 305 -8 325 -8 371 -8
417 48 444 14 489 -8 567 -8 627 -8 680 21
726 109 766 184 797 310 797 362 797 453 730 453
729 453 691 453 653 413 653 377 653 349 674 337
683 332 722 309 733 291 733 269 733 254 708 159
677 104 649 54 617 28 574 28 502 28 501 87
501 107 501 133 505 148 517 198 524 227 536 276
542 299
"""


def _bold_w(size):
    # path of the letter at font size `size`, in points, centred on the origin
    _path = mpl.path.Path
    _v = np.array(_CMMIB10_W.split(), dtype=float).reshape(-1, 2)
    _v = (_v - (_v.min(axis=0) + _v.max(axis=0)) / 2) * size / 1000
    _codes = [_path.MOVETO] + [_path.CURVE4] * (len(_v) - 1) + [_path.CLOSEPOLY]
    return _path(np.vstack([_v, _v[:1]]), _codes)


def fig_cartoon(_cfg):
    fig, ax = plt.subplots(
        1,
        1,
        figsize=(
            SINGLE_COLUMN_FIGURE_WIDTH * 0.75,
            SINGLE_COLUMN_FIGURE_WIDTH * 0.75,
        ),
        dpi=FIG_DPI,
    )

    # 0) loss landscape
    lfunc = lambda _x, _y: np.log2((_x - _cfg.XPT) ** 2 + (_y - _cfg.YPT) ** 2 + 1)
    _X = np.linspace(_cfg.XMIN, _cfg.XMAX, _cfg.RESXY)
    _Y = np.linspace(_cfg.YMIN, _cfg.YMAX, _cfg.RESXY)
    _XX, _YY = np.meshgrid(_X, _Y)
    ax.contourf(
        _XX, _YY, lfunc(_XX, _YY), levels=128, cmap="Greys", alpha=0.125, zorder=0
    )
    ax.contour(
        _XX,
        _YY,
        lfunc(_XX, _YY),
        levels=12,
        linewidths=1,
        cmap="Greys",
        alpha=0.125,
        zorder=0,
    )

    # 1) quantization grid
    plt.grid(
        visible=True,
        which="major",
        color="k",
        linestyle="-",
        linewidth=0.25,
        alpha=0.25,
    )
    _xs = np.arange(np.floor(_cfg.XMIN) + 1, np.ceil(_cfg.XMAX), 1)
    _ys = np.arange(np.floor(_cfg.YMIN) + 1, np.ceil(_cfg.YMAX), 1)
    for _x in _xs:
        for _y in _ys:
            ax.plot(
                _x,
                _y,
                marker="s",
                markeredgecolor="k",
                markerfacecolor="w",
                markersize=4.0,
                alpha=0.25,
                zorder=1,
            )
    ax.set_xlim([_cfg.XMIN, _cfg.XMAX])
    ax.set_ylim([_cfg.YMIN, _cfg.YMAX])
    plt.tick_params(axis="both", which="both", length=0)
    ax.set_xticks(_xs)
    ax.set_yticks(_ys)
    ax.xaxis.set_ticklabels([])
    ax.yaxis.set_ticklabels([])

    # 2) points: pretrained, aligned, Q, Q-gptq
    _cfg.QXPT, _cfg.QYPT = np.round(_cfg.XPT), np.round(_cfg.YPT)
    _cfg.QXIT, _cfg.QYIT = np.round(_cfg.XIT), np.round(_cfg.YIT)
    _cfg.PTQXPT, _cfg.PTQYPT = (
        np.round(_cfg.XPT) + _cfg.DXPTQ,
        np.round(_cfg.YPT) + _cfg.DYPTQ,
    )
    _cfg.PTQXIT, _cfg.PTQYIT = (
        np.round(_cfg.XIT) + _cfg.DXITQ,
        np.round(_cfg.YIT) + _cfg.DYITQ,
    )

    def _plot_it(_x, _y, _m, _l, _label):
        ax.scatter(
            _x,
            _y,
            marker=MODEL_TO_SCATTER_MARKER(_m),
            s=PARAM_COUNT_TO_SCATTER_SIZE(_cfg.NPARAMS),
            c=LABEL_TO_SCATTER_COLOR(_l),
            alpha=MODEL_LABEL_TO_SCATTER_ALPHA(_m, _l) * 1.5,
            linewidth=0.5,
            zorder=2,
            label=_label,
        )

    _x, _y, _m, _l, _label = (
        _cfg.XPT,
        _cfg.YPT,
        "dummy-pt",
        "base",
        "Pretrained",
    )
    _plot_it(_x, _y, _m, _l, _label)
    _x, _y, _m, _l, _label = (
        _cfg.XIT,
        _cfg.YIT,
        "dummy-it",
        "base",
        "Instruct-tuned",
    )
    _plot_it(_x, _y, _m, _l, _label)

    _x, _y, _m, _l, _label = (
        _cfg.QXPT,
        _cfg.QYPT,
        "dummy-pt",
        "int",
        "Pretrained, quantized",
    )
    _plot_it(_x, _y, _m, _l, _label)
    _x, _y, _m, _l, _label = (
        _cfg.QXIT,
        _cfg.QYIT,
        "dummy-it",
        "int",
        "Instruct-tuned, quantized",
    )
    _plot_it(_x, _y, _m, _l, _label)

    _x, _y, _m, _l, _label = (
        _cfg.PTQXPT,
        _cfg.PTQYPT,
        "dummy-pt",
        "int_gptq",
        "Pretrained, quantized (GPTQ)",
    )
    _plot_it(_x, _y, _m, _l, _label)
    _x, _y, _m, _l, _label = (
        _cfg.PTQXIT,
        _cfg.PTQYIT,
        "dummy-it",
        "int_gptq",
        "Instruct-tuned, quantized (GPTQ)",
    )
    _plot_it(_x, _y, _m, _l, _label)

    # 3) lines
    _spec_link_style_a = {**LINK_STYLE_A, "linewidth": 2, "alpha": 0.67}
    _spec_link_style_b = {**LINK_STYLE_B, "linewidth": 2, "alpha": 0.67}
    _plot_link(ax, _cfg.XPT, _cfg.YPT, _cfg.XIT, _cfg.YIT, **_spec_link_style_a)
    _plot_link(ax, _cfg.QXPT, _cfg.QYPT, _cfg.QXIT, _cfg.QYIT, **_spec_link_style_a)
    _plot_link(
        ax, _cfg.PTQXPT, _cfg.PTQYPT, _cfg.PTQXIT, _cfg.PTQYIT, **_spec_link_style_a
    )
    _plot_link(ax, _cfg.XPT, _cfg.YPT, _cfg.QXPT, _cfg.QYPT, **_spec_link_style_b)
    _plot_link(ax, _cfg.XIT, _cfg.YIT, _cfg.QXIT, _cfg.QYIT, **_spec_link_style_b)
    _plot_link(ax, _cfg.QXPT, _cfg.QYPT, _cfg.PTQXPT, _cfg.PTQYPT, **_spec_link_style_b)
    _plot_link(ax, _cfg.QXIT, _cfg.QYIT, _cfg.PTQXIT, _cfg.PTQYIT, **_spec_link_style_b)

    # 4) legend
    ax.arrow(_cfg.XMIN + 0.5, _cfg.YMIN + 0.5, 0.0, 0.5, color="k", width=0.0001, joinstyle="round", head_length=0.15, head_width=0.1, length_includes_head=True,)
    ax.arrow(_cfg.XMIN + 0.5, _cfg.YMIN + 0.5, 0.5, 0.0, color="k", width=0.0001, joinstyle="round", head_length=0.15, head_width=0.1, length_includes_head=True,)
    ax.add_artist(
        mpl.patches.PathPatch(
            _bold_w(BIG_SIZE),
            transform=mpl.transforms.Affine2D().scale(1 / 72)
            + fig.dpi_scale_trans
            + mpl.transforms.ScaledTranslation(
                _cfg.XMIN + 0.75, _cfg.YMIN + 0.75, ax.transData
            ),
            facecolor="k",
            edgecolor="none",
            zorder=3,
        )
    )

    # 5) export
    plt.tight_layout()
    fig.savefig(
        f"{FIG_DIR}/cartoon.pdf",
        bbox_inches="tight",
    )
    plt.close(fig)


def fig_metrics_scatter(
    _models,
    _weight_formats,
    _metric_a,
    _metric_b_list,
    _res,
    _desc="",
    _aspect_ratio=0.618,
    plot_perturbed=False,
    line_pt_it=True,
    line_base_quant=True,
):

    _data_labels = get_data_labels(
        _models, _weight_formats, include_perturb=plot_perturbed
    )

    fig, ax = plt.subplots(
        len(_metric_b_list),
        1,
        figsize=(
            SINGLE_COLUMN_FIGURE_WIDTH,
            SINGLE_COLUMN_FIGURE_WIDTH * len(_metric_b_list) * 0.75 * _aspect_ratio,
        ),
        dpi=FIG_DPI,
        sharex=True,
        sharey=True,
    )
    for _ax, _metric_b in zip(ax, _metric_b_list):
        if plot_perturbed:
            _plot_metrics_scatter_perturbed(
                _ax,
                _res,
                _models,
                _metric_a,
                _metric_b,
            )
        else:
            for _m, _l in _data_labels:
                _plot_metrics_scatter(
                    _ax,
                    _res,
                    _m,
                    _l,
                    _metric_a,
                    _metric_b,
                    line_pt_it=line_pt_it,
                    line_base_quant=line_base_quant,
                )
        _ax.set_ylabel(f"{good_metric_name_of(_metric_b)}")
        # ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        _ax.set_xscale(
            "functionlog",
            functions=(
                lambda _x: LOSS_PLOT_TRANSFORM.transform(_x),
                lambda _x: LOSS_PLOT_TRANSFORM.inverted().transform(_x),
            ),
        )
        _ax.set_ylim([-0.025, 1.025])
        _ax.set_box_aspect(_aspect_ratio)

    if plot_perturbed:
        _cax = ax[0].inset_axes([0.0, 1.02, 1.0, 0.05])
        fig.colorbar(
            mpl.colorizer.ColorizingArtist(SNR_COLORIZER),
            cax=_cax,
            location="top",
            orientation="horizontal",
            label="Perturbation SNR (dB)",
        )
    _xmin, _xmax = ax[-1].get_xlim()
    ax[-1].set_xlim([_xmin, min(_xmax, 1e2)])
    ax[-1].set_xlabel(f"{good_metric_name_of(_metric_a)}")

    plt.tight_layout()
    fig.savefig(
        f"{FIG_DIR}/metrics_scatter_{_desc}_{_metric_a}_{'pert' if plot_perturbed else 'quant'}.pdf",
        bbox_inches="tight",
    )
    # print(f"Figure size: {fig.get_size_inches()}")
    plt.close(fig)


def fig_typical_loss_landscape(
    _models,
    _metric,
    _res,
    _desc="",
):
    fig, ax = plt.subplots(
        1,
        2,
        sharex=True,
        sharey=True,
        figsize=(
            SINGLE_COLUMN_FIGURE_WIDTH * 2,
            SINGLE_COLUMN_FIGURE_WIDTH * 0.50,
        ),
        dpi=FIG_DPI,
    )
    for _m in _models:
        if not "-it" in _m:
            _plot_typical_metric(
                ax[0],
                _res,
                _m,
                "base",
                _metric,
                _plot_label=good_model_name_of(_m),
                color=GEMMA_3_MODEL_TO_COLOR(_m),
            )
        else:
            _plot_typical_metric(
                ax[1],
                _res,
                _m,
                "base",
                _metric,
                _plot_label=good_model_name_of(_m),
                color=GEMMA_3_MODEL_TO_COLOR(_m),
            )
    for _ax in ax:
        _ax.set_yscale(
            "functionlog",
            functions=(
                lambda _x: LOSS_PLOT_TRANSFORM.transform(_x),
                lambda _x: LOSS_PLOT_TRANSFORM.inverted().transform(_x),
            ),
        )
        _ax.set_xlim(cfg.SNR_HIGH, cfg.SNR_LOW)
        _ax.set_xlabel("SNR (dB)")
        _ax.legend(loc="upper left", prop=dict(family="monospace"))
    ax[0].set_ylabel(f"{good_metric_name_of(_metric)}")

    plt.tight_layout()
    fig.savefig(
        f"{FIG_DIR}/typical_loss_landscape_{_desc}_{_metric}.pdf",
        bbox_inches="tight",
    )
    plt.close(fig)

    fig, ax = plt.subplots(
        1,
        1,
        figsize=(
            SINGLE_COLUMN_FIGURE_WIDTH * 0.75,
            SINGLE_COLUMN_FIGURE_WIDTH * 0.75,
        ),
        dpi=FIG_DPI,
    )
    for _m in _models:
        if not "-it" in _m:
            _plot_typical_metric_comparison(
                ax, _res, _m, "base", _metric, color=GEMMA_3_MODEL_TO_COLOR(_m)
            )
    ax.set_xscale(
        "functionlog",
        functions=(
            lambda _x: LOSS_PLOT_TRANSFORM.transform(_x),
            lambda _x: LOSS_PLOT_TRANSFORM.inverted().transform(_x),
        ),
    )
    ax.set_yscale(
        "functionlog",
        functions=(
            lambda _x: LOSS_PLOT_TRANSFORM.transform(_x),
            lambda _x: LOSS_PLOT_TRANSFORM.inverted().transform(_x),
        ),
    )
    ax.set_title(f"{good_metric_name_of(_metric)}")
    ax.set_xlabel("Pretrained neighborhood")
    ax.set_ylabel("Instruction-tuned neighborhood")

    plt.tight_layout()
    fig.savefig(
        f"{FIG_DIR}/typical_loss_landscape_comparison_{_desc}_{_metric}.pdf",
        bbox_inches="tight",
    )
    plt.close(fig)


def fig_typical_loss_landscape_perturbed(
    _model,
    _metric,
    _res,
):
    fig, ax = plt.subplots(
        1,
        1,
        sharex=True,
        sharey=True,
        figsize=(
            SINGLE_COLUMN_FIGURE_WIDTH,
            SINGLE_COLUMN_FIGURE_WIDTH * 0.6,
        ),
        dpi=FIG_DPI,
    )
    _s = cfg.PERTURB_SEEDS[0]
    for _i, _db in enumerate(cfg.PERTURB_DBS[::-1]):
        _plot_typical_metric(
            ax,
            _res,
            _model,
            f"perturbed_{_s}_{int(_db)}",
            _metric,
            _plot_base=_i == 0,
            color=SNR_COLORIZER.cmap(1.0 - _i / (len(cfg.PERTURB_DBS) - 1)),
        )
    fig.colorbar(
        mpl.colorizer.ColorizingArtist(SNR_COLORIZER),
        ax=ax,
        orientation="vertical",
        label="Perturbation SNR (dB)",
    )
    ax.set_yscale(
        "functionlog",
        functions=(
            lambda _x: LOSS_PLOT_TRANSFORM.transform(_x),
            lambda _x: LOSS_PLOT_TRANSFORM.inverted().transform(_x),
        ),
    )
    ax.set_xlim(cfg.SNR_HIGH, cfg.SNR_LOW)
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel(f"{good_metric_name_of(_metric)}")
    ax.set_title(good_model_name_of(_model), font="monospace")

    plt.tight_layout()
    fig.savefig(
        f"{FIG_DIR}/typical_loss_landscape_perturbed_{good_model_name_of(_model)}_{_metric}.pdf",
        bbox_inches="tight",
    )
    plt.close(fig)


def fig_interp_loss_landscape(
    _model,
    _weight_formats,
    _metric,
    _res,
):
    fig, ax = plt.subplots(
        len(_weight_formats) + 1,
        2,
        sharex=True,
        sharey=True,
        figsize=(
            SINGLE_COLUMN_FIGURE_WIDTH * 2,
            SINGLE_COLUMN_FIGURE_WIDTH * (len(_weight_formats) + 1) * 0.275,
        ),
        dpi=FIG_DPI,
    )

    for _i, _f in enumerate(["comparison"] + _weight_formats):
        _plot_typical_metric(
            ax[_i, 0],
            _res,
            _model,
            "base",
            _metric,
            color="k",
        )
        _plot_typical_metric(
            ax[_i, 1],
            _res,
            _res[_model].compare_against_model_name,
            "base",
            _metric,
            color="k",
        )
        _plot_interp_metric(
            ax[_i, 0],
            _res,
            _model,
            _f,
            _metric,
        )
        _plot_interp_metric(
            ax[_i, 1],
            _res,
            _res[_model].compare_against_model_name,
            _f,
            _metric,
        )
        if _f != "comparison":
            _plot_interp_metric(
                ax[_i, 0],
                _res,
                _model,
                f"{_f}_gptq",
                _metric,
            )
            _plot_interp_metric(
                ax[_i, 1],
                _res,
                _res[_model].compare_against_model_name,
                f"{_f}_gptq",
                _metric,
            )
        ax[_i, 0].set_yscale(
            "functionlog",
            functions=(
                lambda _x: LOSS_PLOT_TRANSFORM.transform(_x),
                lambda _x: LOSS_PLOT_TRANSFORM.inverted().transform(_x),
            ),
        )
        if _f == "comparison":
            _is_it = _model.endswith("-it") or _model.endswith("-Instruct")
            ax[_i, 0].annotate(
                r"$\rightarrow$" + ("Instruction-tuned" if not _is_it else "Pretrained"),
                (0.025, 0.825),
                xycoords="axes fraction",
            )
            ax[_i, 1].annotate(
                r"$\rightarrow$" + ("Instruction-tuned" if _is_it else "Pretrained"),
                (0.025, 0.825),
                xycoords="axes fraction",
            )
        else:
            ax[_i, 0].annotate(
                r"$\rightarrow$" + f"{good_format_name_of(_f)}",
                (0.025, 0.825),
                xycoords="axes fraction",
                font="monospace",
            )
            ax[_i, 1].annotate(
                r"$\rightarrow$" + f"{good_format_name_of(_f)}",
                (0.025, 0.825),
                xycoords="axes fraction",
                font="monospace",
            )
    ax[-1, 0].set_xlim(cfg.SNR_HIGH, cfg.SNR_LOW)

    fig.supxlabel("SNR (dB)")
    ax[0, 0].set_title(
        "Pretrained:",
        loc="left",
        fontsize=SMALL_SIZE,
    )
    ax[0, 0].set_title(
        good_model_name_of(_model),
        loc="center",
        font="monospace",
    )
    ax[0, 1].set_title(
        "Instruction-tuned:",
        loc="left",
        fontsize=SMALL_SIZE,
    )
    ax[0, 1].set_title(
        good_model_name_of(_res[_model].compare_against_model_name),
        loc="center",
        font="monospace",
    )
    fig.supylabel(f"{good_metric_name_of(_metric)}")

    plt.tight_layout()
    fig.savefig(
        f"{FIG_DIR}/interp_loss_landscape_{good_model_name_of(_model)}_{_metric}.pdf",
        bbox_inches="tight",
    )
    plt.close(fig)


def fig_interp_loss_landscape_pt_it(
    _models,
    _metric,
    _res,
):
    fig, ax = plt.subplots(
        len(_models),
        2,
        sharex=True,
        sharey=True,
        figsize=(
            SINGLE_COLUMN_FIGURE_WIDTH * 2,
            SINGLE_COLUMN_FIGURE_WIDTH * len(_models) * 0.375,
        ),
        dpi=FIG_DPI,
    )
    for _i, _m in enumerate(_models):
        _plot_typical_metric(
            ax[_i, 0],
            _res,
            _m,
            "base",
            _metric,
            color="k",
        )
        _plot_typical_metric(
            ax[_i, 1],
            _res,
            _res[_m].compare_against_model_name,
            "base",
            _metric,
            color="k",
        )
        _plot_interp_metric(
            ax[_i, 0],
            _res,
            _m,
            "comparison",
            _metric,
        )
        _plot_interp_metric(
            ax[_i, 1],
            _res,
            _res[_m].compare_against_model_name,
            "comparison",
            _metric,
        )
        ax[_i, 0].set_yscale(
            "functionlog",
            functions=(
                lambda _x: LOSS_PLOT_TRANSFORM.transform(_x),
                lambda _x: LOSS_PLOT_TRANSFORM.inverted().transform(_x),
            ),
        )
        ax[_i, 0].annotate(
            r"$\rightarrow$" + "Instruction-tuned",
            (0.025, 0.825),
            xycoords="axes fraction",
        )
        ax[_i, 1].annotate(
            r"$\rightarrow$" + "Pretrained",
            (0.025, 0.825),
            xycoords="axes fraction",
        )
        ax[_i, 0].set_title(
            "Pretrained:",
            loc="left",
            fontsize=SMALL_SIZE,
        )
        ax[_i, 1].set_title(
            "Instruction-tuned:",
            loc="left",
            fontsize=SMALL_SIZE,
        )
        ax[_i, 0].set_title(good_model_name_of(_m), loc="center", font="monospace")
        ax[_i, 1].set_title(
            good_model_name_of(_res[_m].compare_against_model_name), loc="center", font="monospace"
        )
    ax[-1, 0].set_xlim(cfg.SNR_HIGH, cfg.SNR_LOW)

    fig.supxlabel("SNR (dB)")
    fig.supylabel(f"{good_metric_name_of(_metric)}")

    plt.tight_layout()
    _m_str = "_".join(good_model_name_of(_m) for _m in _models)
    fig.savefig(
        f"{FIG_DIR}/interp_loss_landscape_{_m_str}_{_metric}.pdf",
        bbox_inches="tight",
    )
    plt.close(fig)


def fig_predictive_model(
    _models,
    _weight_formats,
    _metric_a,
    _metric_b_list,
    _res,
    training_filter,
    test_filter,
    exp_desc="default",
):

    results = {}
    for _metric_b in _metric_b_list:
        _data = get_analyzed_data(
            _models,
            _weight_formats,
            _metric_a,
            _metric_b,
            results=_res,
        )
        results[_metric_b] = fit_predictive_model(_data, training_filter, test_filter)

    # comparison scatter plot
    fig = plt.figure(
        figsize=(
            SINGLE_COLUMN_FIGURE_WIDTH * 2,
            SINGLE_COLUMN_FIGURE_WIDTH * 1.1,
        ),
        dpi=FIG_DPI,
    )
    gs = fig.add_gridspec(
        2,
        len(_metric_b_list),
    )
    ax = gs.subplots(
        sharex=True,
        sharey=True,
    )
    for _i, _metric_b in enumerate(_metric_b_list):
        _res0, _res1 = results[_metric_b]

        _plot_comparison_scatter(
            ax[0, _i],
            _res0.y,
            _res0.y_pred,
            _res0.y_test,
            _res0.y_test_pred,
            color=COLOR_NULL_MODEL,
        )
        _plot_comparison_scatter(
            ax[1, _i],
            _res1.y,
            _res1.y_pred,
            _res1.y_test,
            _res1.y_test_pred,
            color=COLOR_FULL_MODEL,
        )
        ax[0, _i].set_title(f"{good_metric_name_of(_metric_b)}")
        ax[0, _i].annotate(
            f"MSE = {_res0.mse_test:.4f}\n",  # empty second line: keeps the label in place
            (0.025, 0.85),
            xycoords="axes fraction",
        )
        ax[1, _i].annotate(
            f"MSE = {_res1.mse_test:.4f}\n",  # empty second line: keeps the label in place
            (0.025, 0.85),
            xycoords="axes fraction",
        )
    fig.supxlabel(r"Ground truth $\pi$")
    ax[0, 0].set_ylabel(r"Prediction $\hat{\pi}_0$")
    ax[1, 0].set_ylabel(r"Prediction $\hat{\pi}$")

    plt.tight_layout()
    fig.savefig(
        f"{FIG_DIR}/prediction-scatter-{exp_desc}.pdf",
        bbox_inches="tight",
    )
    plt.close(fig)

    # loss landscape feature plot
    fig = plt.figure(
        figsize=(
            SINGLE_COLUMN_FIGURE_WIDTH,
            SINGLE_COLUMN_FIGURE_WIDTH * 1.5,
        ),
        dpi=FIG_DPI,
    )
    gs = fig.add_gridspec(len(_metric_b_list), 2, wspace=0.0, width_ratios=[0.1, 0.9])
    ax = gs.subplots()
    for _i, _metric_b in enumerate(_metric_b_list):
        _res0, _res1 = results[_metric_b]
        _plot_predictive_model_features(ax[_i, :], _res0, _res1)
        if _i < len(_metric_b_list) - 1:
            ax[_i, 0].set_xticklabels([])
            ax[_i, 1].set_xticklabels([])
        ax[_i, 1].set_title(f"{good_metric_name_of(_metric_b)} prediction")
        ax[_i, 0].annotate(
            r"$\alpha$",
            (0.5, 0.05),
            xycoords="axes fraction",
            horizontalalignment="center",
            color=COLOR_FULL_MODEL,
        )
        ax[_i, 0].annotate(
            r"$\alpha_0$",
            (0.5, 0.15),
            xycoords="axes fraction",
            horizontalalignment="center",
            color=COLOR_NULL_MODEL,
        )
        ax[_i, 1].annotate(
            r"$\beta^\text{SNR}$",
            (0.99, 0.05),
            xycoords="axes fraction",
            horizontalalignment="right",
            color=COLOR_FULL_MODEL,
        )
        ax[_i, 1].annotate(
            r"$\beta_0^\text{SNR}$",
            (0.99, 0.15),
            xycoords="axes fraction",
            horizontalalignment="right",
            color=COLOR_NULL_MODEL,
        )
    ax[-1, 1].set_xlabel("SNR (dB)")
    _txt = fig.supylabel("Predictive model parameters, intercept or coefficients")

    plt.tight_layout()
    fig.savefig(
        f"{FIG_DIR}/prediction-features-{exp_desc}.pdf",
        bbox_inches="tight",
    )
    plt.close(fig)
