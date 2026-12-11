import os
from types import SimpleNamespace
from typing import NamedTuple, Optional
import torch
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import explained_variance_score, mean_squared_error
import configurations as cfg

INL = lambda z: -np.log(1.0 / z - 1.0)  # inverse of sigmoid
NL = lambda z: 1.0 / (1.0 + np.exp(-z))  # sigmoid
# NL = INL = lambda z: z  # identity


class Metric(NamedTuple):
    task: str
    name: str

    @staticmethod
    def _good_task(s: str):
        if s == "wikitext":
            return "WikiText"
        elif s == "c4":
            return "C4"
        elif s == "hellaswag":
            return "HellaSwag"
        elif s == "winogrande":
            return "Winogrande"
        elif s == "mmlu":
            return "MMLU"
        elif s == "gsm8k":
            return "GSM8K"
        else:
            return s

    @staticmethod
    def _good_name(s: str):
        if s.startswith("acc"):
            return "Accuracy"
        elif s.startswith("exact_match"):
            return "Accuracy"
        elif s.startswith("bits_per_byte"):
            return "Cross-entropy (bit)"
        else:
            return s

    def __repr__(self):
        return f"{self._good_name(self.name)} [{self._good_task(self.task)}]"

    def __str__(self):
        return f"{self.task}:{self.name}"


def filter_perturb_labels(_m, _l):
    if not _l.startswith("perturbed_"):
        return True
    _snr = float(_l.split("_")[-1])
    return _snr >= cfg.PERTURB_SNR_THRESHOLD


def _get_metric_value(data_dict: dict, metric: Metric):
    _v = data_dict[metric.task][metric.name]
    return np.nan if _v == "N/A" else _v


def _load_typical_metrics(_res, postfix=""):
    _fn = f"loss_landscape_{postfix}.pth" if postfix else "loss_landscape.pth"
    _data0 = torch.load(os.path.join(_res.result_dir, _fn))
    _data = SimpleNamespace(
        p_dimensionality=_data0.p_dimensionality,
        norm_p=_data0.norm_p,
        snr=_data0.snr,
        metric0=dict(),
        metric=dict(),
    )
    for _t in _res.tasks:
        _data.metric0[_t] = {}
        for _m in cfg.METRIC_MAP[_t]:
            _data.metric0[_t][_m] = _get_metric_value(_data0.metric0, Metric(_t, _m))
    for _t in cfg.LOSS_TASK_CONFIG.tasks:
        _data.metric0[_t] = {}
        for _m in cfg.METRIC_MAP[_t]:
            _v = (
                _data0.metric0[_t][_t][_m]
                if _m not in _data0.metric0[_t]
                else _data0.metric0[_t][_m]
            )
            _data.metric0[_t][_m] = np.nan if _v == "N/A" else _v
        _data.metric[_t] = {}
        for _m in cfg.METRIC_MAP[_t]:
            _data.metric[_t][_m] = []
            for _i in range(cfg.NUM_RAND_SAMP):
                _u = _data0.metric[_i]
                _data.metric[_t][_m].append(
                    np.array(
                        [(np.nan if _v[_t][_m] == "N/A" else _v[_t][_m]) for _v in _u]
                    )
                )
            _u = _data.metric[_t][_m]
            _data.metric[_t][_m] = np.concatenate(
                [np.expand_dims(_v, -1) for _v in _u], axis=-1
            )
    return _data


def _load_interp_metrics(_res, postfix="comparison"):
    _fn = f"loss_landscape_interp_to_{postfix}.pth"
    _data0 = torch.load(os.path.join(_res.result_dir, _fn))
    _data = SimpleNamespace(
        p_dimensionality=_data0.p_dimensionality,
        norm_p0=_data0.norm_p0,
        norm_p1=_data0.norm_p1,
        norm_diff=_data0.norm_diff,
        snr=_data0.snr,
        lambs=_data0.lambs,
        metric=dict(),
    )
    assert _res.typical_metrics["base"].p_dimensionality == _data.p_dimensionality
    # both files store the norm of the model's parameters; they are written by separate
    # measurement runs and may differ in the last digits
    assert np.isclose(
        float(_res.typical_metrics["base"].norm_p),
        float(_data.norm_p0),
        rtol=1e-4,
        atol=0,
    )

    for _t in cfg.LOSS_TASK_CONFIG.tasks:
        _data.metric[_t] = {}
        _u = _data0.metric
        for _m in cfg.METRIC_MAP[_t]:
            _data.metric[_t][_m] = np.array(
                [(np.nan if _v[_t][_m] == "N/A" else _v[_t][_m]) for _v in _u]
            )
        _u = _data.metric[_t][_m]
        _data.metric[_t][_m] = np.concatenate(
            [np.expand_dims(_v, -1) for _v in _u], axis=-1
        )
    return _data


def _load_results_of(model_name):
    _res = torch.load(
        os.path.join(cfg.MANIFEST[model_name].result_dir, "exp_config.pth")
    )
    # exp_config.pth records the directories of the machine that ran the experiment;
    # results are read from this machine's RESULTS_DIR_ROOT
    _res.result_dir = cfg.MANIFEST[model_name].result_dir
    _res.compare_against_result_dir = cfg.MANIFEST[
        _res.compare_against_model_name
    ].result_dir
    _res.typical_metrics = {"base": _load_typical_metrics(_res)}
    for _f in cfg.WEIGHT_FORMAT:
        _res.typical_metrics[_f] = _load_typical_metrics(_res, postfix=_f)
        _res.typical_metrics[f"{_f}_gptq"] = _load_typical_metrics(
            _res, postfix=f"{_f}_gptq"
        )
    for _s in cfg.PERTURB_SEEDS:
        for _snr in cfg.PERTURB_DBS:
            _postfix = f"perturbed_{_s}_{int(_snr)}"
            _res.typical_metrics[_postfix] = _load_typical_metrics(
                _res, postfix=_postfix
            )
    _res.interp_metrics = {"comparison": _load_interp_metrics(_res, "comparison")}
    for _f in cfg.WEIGHT_FORMAT:
        _res.interp_metrics[_f] = _load_interp_metrics(_res, postfix=_f)
        _res.interp_metrics[f"{_f}_gptq"] = _load_interp_metrics(
            _res, postfix=f"{_f}_gptq"
        )
    return _res


def load_results(models):
    _res = {}
    for _m in models:
        _res[_m] = _load_results_of(_m)
    return _res


def get_analyzed_data(
    models: list[str],
    weight_formats: list[str],
    metric_a: Metric,
    metric_b: Metric,
    results: Optional[dict] = None,
):
    if results is None:
        results = load_results(models)
    data_labels = (
        ["base"]
        + weight_formats
        + [f"{_f}_gptq" for _f in weight_formats]
        + [
            f"perturbed_{_s}_{int(_snr)}"
            for _s in cfg.PERTURB_SEEDS
            for _snr in cfg.PERTURB_DBS
        ]
    )
    _data = SimpleNamespace(
        models=models,
        weight_formats=weight_formats,
        metric_a=metric_a,
        metric_b=metric_b,
        content={},
    )
    for _m in models:
        _data.content[_m] = {}
        for _dl in data_labels:
            _x = results[_m].typical_metrics[_dl].metric0[metric_a.task][metric_a.name]
            _y = results[_m].typical_metrics[_dl].metric0[metric_b.task][metric_b.name]
            _x = np.nan if _x == "N/A" else _x
            _y = np.nan if _y == "N/A" else _y
            _x_mean = np.mean(
                results[_m].typical_metrics[_dl].metric[metric_a.task][metric_a.name],
                axis=-1,
            )
            _x_std = np.std(
                results[_m].typical_metrics[_dl].metric[metric_a.task][metric_a.name],
                axis=-1,
            )
            _data.content[_m][_dl] = (_x, _y, _x_mean, _x_std)
    return _data


def get_data_labels(models, weight_formats, include_perturb=True):
    _labels = []
    for _m in models:
        _labels.append((_m, "base"))
        for _f in weight_formats:
            _labels.append((_m, _f))
            _labels.append((_m, _f + "_gptq"))
        if include_perturb:
            for _s in cfg.PERTURB_SEEDS:
                for _snr in cfg.PERTURB_DBS:
                    # if _snr >= 50.0:
                    _labels.append((_m, f"perturbed_{_s}_{int(_snr)}"))
    return _labels


def get_interp_data_labels(model, weight_formats):
    _labels = []
    _labels.append((model, "comparison"))
    for _f in weight_formats:
        _labels.append((model, _f))
        _labels.append((model, _f + "_gptq"))
    return _labels


def get_packed_data_from(
    _data,
    _label_filter=lambda _m, _l: True,
):
    _labels = get_data_labels(_data.models, _data.weight_formats)
    _labels = [(_m, _l) for _m, _l in _labels if _label_filter(_m, _l)]
    assert len(_labels) > 0, "No data labels found after filtering."
    _x = np.atleast_2d(np.array([_data.content[_m][_l][0] for _m, _l in _labels])).T
    _y = np.atleast_2d(np.array([_data.content[_m][_l][1] for _m, _l in _labels])).T
    _X = np.concatenate(
        [np.atleast_2d(_data.content[_m][_l][2]) for _m, _l in _labels], axis=0
    )
    _X = np.concatenate([_X[:, :], _x], axis=-1)
    return (_x, _X, _y)


def _ridge_hyperparam_fit(_X, _y):
    from sklearn.linear_model import RidgeCV

    _alphas = np.logspace(-6, 6, 256)
    ridge_cv = RidgeCV(alphas=_alphas)
    ridge_cv.fit(_X, _y)
    return ridge_cv.alpha_


def leave_one_out_regression_test(_X, _y):
    _y = INL(_y)

    N = len(_y)
    _y_pred = []
    _coef = []
    _intercept = []

    for i in range(N):
        _X_train = np.concatenate([_X[:i], _X[i + 1 :]], axis=0)
        _y_train = np.concatenate([_y[:i], _y[i + 1 :]], axis=0)

        _reg = Ridge(alpha=_ridge_hyperparam_fit(_X_train, _y_train))
        _reg.fit(_X_train, _y_train)
        _y_pred.append(_reg.predict(_X[i : i + 1]))
        if isinstance(_reg, (Ridge, LinearRegression)):
            _coef.append(_reg.coef_)
            _intercept.append(_reg.intercept_)

    _y_pred = np.concatenate(_y_pred, axis=0)
    _coef = np.concatenate(_coef, axis=0)
    _intercept = np.concatenate(_intercept, axis=0)
    _evs = explained_variance_score(_y, _y_pred)
    _mse = mean_squared_error(_y, _y_pred)
    return SimpleNamespace(
        y_pred=NL(_y_pred),
        coef=_coef,
        intercept=_intercept,
        evs=_evs,
        mse=_mse,
        # evs=explained_variance_score(NL(_y), NL(_y_pred)),
    )


def predictive_regression_test(_X, _y, _X_test, _y_test):
    y, y_test = _y, _y_test

    _y = INL(_y)
    _y_test = INL(_y_test)

    _alpha = _ridge_hyperparam_fit(_X, _y)
    _reg = Ridge(alpha=_alpha)
    _reg.fit(_X, _y)

    _y_pred = _reg.predict(_X)
    _y_test_pred = _reg.predict(_X_test)
    _evs = explained_variance_score(_y, _y_pred)
    _evs_test = explained_variance_score(_y_test, _y_test_pred)
    y_pred = NL(_y_pred)
    y_test_pred = NL(_y_test_pred)
    _mse = mean_squared_error(y, y_pred)
    _mse_test = mean_squared_error(y_test, y_test_pred)
    return SimpleNamespace(
        y=y,
        y_test=y_test,
        y_pred=y_pred,
        y_test_pred=y_test_pred,
        alpha=_alpha,
        coef=_reg.coef_ if isinstance(_reg, (Ridge, LinearRegression)) else None,
        intercept=(
            _reg.intercept_ if isinstance(_reg, (Ridge, LinearRegression)) else None
        ),
        evs=_evs,
        evs_test=_evs_test,
        mse=_mse,
        mse_test=_mse_test,
        # evs=explained_variance_score(NL(_y), NL(_y_pred)),
        # evs_test=explained_variance_score(NL(_y_test), NL(_y_test_pred)),
    )


def gp_regression_test(_X, _y, _X_test, _y_test):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel

    _y = INL(_y)
    _y_test = INL(_y_test)

    kernel = RBF(length_scale=1.0) + WhiteKernel(noise_level=1.0)
    _reg = GaussianProcessRegressor(kernel=kernel, random_state=0)
    _reg.fit(_X, _y)
    _y_pred = _reg.predict(_X)
    _y_test_pred = _reg.predict(_X_test)
    _evs = explained_variance_score(_y, _y_pred)
    _evs_test = explained_variance_score(_y_test, _y_test_pred)
    return SimpleNamespace(
        y_pred=NL(_y_pred),
        y_test_pred=NL(_y_test_pred),
        evs=_evs,
        evs_test=_evs_test,
        # evs=explained_variance_score(NL(_y), NL(_y_pred)),
        # evs_test=explained_variance_score(NL(_y_test), NL(_y_test_pred)),
    )


def fit_predictive_model(_data, _label_filter_train, _label_filter_test):
    _x0, _X0, _y0 = get_packed_data_from(
        _data,
        _label_filter=_label_filter_train,
    )
    _x1, _X1, _y1 = get_packed_data_from(
        _data,
        _label_filter=_label_filter_test,
    )
    _res0 = predictive_regression_test(_x0, _y0, _x1, _y1)
    _res1 = predictive_regression_test(_X0, _y0, _X1, _y1)
    return (_res0, _res1)
