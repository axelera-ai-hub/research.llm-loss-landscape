from types import SimpleNamespace
import configurations as cfg
from analysis import Metric, filter_perturb_labels, load_results
import visualization as viz


def main(_models, _pt_metrics, _ds_metrics, clear_existing_figs=False):
    if clear_existing_figs:
        viz.clear_existing_figs()
    _res = load_results(_models)
    _weight_formats = cfg.WEIGHT_FORMAT

    # 0) cartoon
    viz.fig_cartoon(
        SimpleNamespace(
            NPARAMS=1e10,
            XMIN=-2.25,
            XMAX=+2.25,
            YMIN=-2.25,
            YMAX=+2.25,
            RESXY=128,
            XPT=-0.133,
            YPT=-0.45,
            XIT=0.75,
            YIT=0.65,
            DXPTQ=-1,
            DYPTQ=-1,
            DXITQ=+0,
            DYITQ=-2,
        )
    )

    # 1) scatter plot of acc against PT loss
    for _ma in _pt_metrics:
        viz.fig_metrics_scatter(
            [_m for _m in _models if "gemma-3" in _m],
            _weight_formats,
            _ma,
            _ds_metrics,
            _res,
            _desc="gemma-3",
        )
    for _ma in _pt_metrics:
        viz.fig_metrics_scatter(
            [_m for _m in _models if "gemma-3" in _m],
            _weight_formats,
            _ma,
            _ds_metrics,
            _res,
            _desc="gemma-3",
            plot_perturbed=True,
        )

    # 2) interpolated loss landscape
    for _m in _models:
        if not ("-it" in _m or "-Instruct" in _m):
            for _mm in _pt_metrics:
                viz.fig_interp_loss_landscape(
                    _m,
                    _weight_formats,
                    _mm,
                    _res,
                )

    # 3) typical radial loss landscape
    for _mm in _pt_metrics:
        viz.fig_typical_loss_landscape(
            [_m for _m in _models if "gemma-3-" in _m],
            _mm,
            _res,
            _desc="gemma-3",
        )

    # 4) typicality as a function of perturbation
    for _m in _models:
        # if "gemma-3-" in _m:
        for _mm in _pt_metrics:
            viz.fig_typical_loss_landscape_perturbed(
                _m,
                _mm,
                _res,
            )

    # 5) predictive model
    for _mm in _pt_metrics:
        # Scenario-A: PT predict IT
        viz.fig_predictive_model(
            _models,
            _weight_formats,
            _mm,
            _ds_metrics,
            _res,
            training_filter=(
                lambda _m, _l: "gemma-3" in _m
                and not _m.endswith("-it")
                and filter_perturb_labels(_m, _l)
            ),
            test_filter=(
                lambda _m, _l: "gemma-3" in _m
                and _m.endswith("-it")
                and not "perturb" in _l
                # and filter_perturb_labels(_m, _l)
            ),
            exp_desc="gemma-3-scenario-a",
        )
        # Scenario-B: PT, IT predict quant
        viz.fig_predictive_model(
            _models,
            _weight_formats,
            _mm,
            _ds_metrics,
            _res,
            training_filter=(
                lambda _m, _l: "gemma-3" in _m
                and filter_perturb_labels(_m, _l)
                and not ("int" in _l or "mxfp" in _l)
            ),
            test_filter=(
                lambda _m, _l: "gemma-3" in _m
                and filter_perturb_labels(_m, _l)
                and ("int" in _l or "mxfp" in _l)
            ),
            exp_desc="gemma-3-scenario-b",
        )
        # Scenario-C: one model family predict another
        viz.fig_predictive_model(
            _models,
            _weight_formats,
            _mm,
            _ds_metrics,
            _res,
            training_filter=(
                lambda _m, _l: "gemma-3" in _m and filter_perturb_labels(_m, _l)
            ),
            test_filter=(
                lambda _m, _l: "gemma-4" in _m and filter_perturb_labels(_m, _l)
            ),
            exp_desc="gemma-3-scenario-c1",
        )
        viz.fig_predictive_model(
            _models,
            _weight_formats,
            _mm,
            _ds_metrics,
            _res,
            training_filter=(
                lambda _m, _l: "gemma-3" in _m and filter_perturb_labels(_m, _l)
            ),
            test_filter=(
                lambda _m, _l: "Llama-3.2" in _m and filter_perturb_labels(_m, _l)
            ),
            exp_desc="gemma-3-scenario-c2",
        )
        # Scenario-D: smaller models of the family predict the largest
        viz.fig_predictive_model(
            _models,
            _weight_formats,
            _mm,
            _ds_metrics,
            _res,
            training_filter=(
                lambda _m, _l: "gemma-3" in _m
                and not "gemma-3-27b" in _m
                and filter_perturb_labels(_m, _l)
            ),
            test_filter=(
                lambda _m, _l: "gemma-3-27b" in _m and filter_perturb_labels(_m, _l)
            ),
            exp_desc="gemma-3-scenario-d",
        )

    # 6) Extra interpolation figures
    for _mm in _pt_metrics:
        viz.fig_interp_loss_landscape_pt_it(
            [
                "google/gemma-3-270m",
                "google/gemma-3-1b-pt",
                "google/gemma-3-4b-pt",
                "google/gemma-3-12b-pt",
                "google/gemma-3-27b-pt",
            ],
            _mm,
            _res,
        )
        viz.fig_interp_loss_landscape_pt_it(
            [
                "google/gemma-4-E2B",
                "google/gemma-4-E4B",
            ],
            _mm,
            _res,
        )
        viz.fig_interp_loss_landscape_pt_it(
            [
                "meta-llama/Llama-3.2-1B",
                "meta-llama/Llama-3.2-3B",
            ],
            _mm,
            _res,
        )


if __name__ == "__main__":
    models = [
        "google/gemma-3-270m",
        "google/gemma-3-270m-it",
        "google/gemma-3-1b-pt",
        "google/gemma-3-1b-it",
        "google/gemma-3-4b-pt",
        "google/gemma-3-4b-it",
        "google/gemma-3-12b-pt",
        "google/gemma-3-12b-it",
        "google/gemma-3-27b-pt",
        "google/gemma-3-27b-it",
        "google/gemma-4-E2B",
        "google/gemma-4-E2B-it",
        "google/gemma-4-E4B",
        "google/gemma-4-E4B-it",
        "meta-llama/Llama-3.2-1B",
        "meta-llama/Llama-3.2-1B-Instruct",
        "meta-llama/Llama-3.2-3B",
        "meta-llama/Llama-3.2-3B-Instruct",
    ]
    pt_metrics = [
        # Metric("wikitext", "bits_per_byte,none"),
        Metric("c4", "bits_per_byte,none"),
    ]
    ds_metrics = [
        Metric("hellaswag", "acc_norm,none"),
        Metric("winogrande", "acc,none"),
        Metric("mmlu", "acc,none"),
        Metric("gsm8k", "exact_match,flexible-extract"),
    ]

    main(models, pt_metrics, ds_metrics, clear_existing_figs=False)
