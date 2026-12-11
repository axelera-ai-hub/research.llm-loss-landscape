import os
import glob
import shutil
import math
import time
import logging
import numpy as np
from types import SimpleNamespace
from tools.numerics.format import FixedPoint
import torch
from contextlib import contextmanager, ExitStack, nullcontext
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from tools.nn import CastTo
from tools.numerics import Format
from tools.numerics.observer import HistogramObserver, MinMaxObserver
from tqdm import tqdm
from parse import parse
from data import get_data
from modules import MyLinear
from loss_landscape import *
from functools import partial

torch.load = partial(torch.load, weights_only=False)

# constants
from configurations import (
    NUM_RAND_SAMP,
    DP_SCALE,
    SNR_LOW,
    SNR_HIGH,
    SNR_DELTA,
    DBS,
    PERTURB_SEEDS,
    PERTURB_DBS,
    PROMPT_BOS_FAMILIES,
)

LL_SPLITS = ("valid",)
HALF_WHEN_POSSIBLE = False


def FORMAT_LUT(format_str):
    if format_str == "int8":
        return SimpleNamespace(
            format=Format.from_shorthand("XP[8,0](CSN)"),
            calib_config=dict(
                observer_cls=MinMaxObserver,
                qscheme_to_overload=torch.per_channel_symmetric,
            ),
        )
    if format_str == "int4":
        return SimpleNamespace(
            format=Format.from_shorthand("XP[4,0](CSN)"),
            calib_config=dict(
                observer_cls=MinMaxObserver,
                qscheme_to_overload=torch.per_channel_symmetric,
            ),
        )
    if format_str.startswith("int"):
        conf = parse("int{prec:d}_{g_spec:w}", format_str)
        if conf["g_spec"].startswith("g"):
            _conf = parse("g{g_size:d}", conf["g_spec"])
            g_size = _conf["g_size"]
        elif conf["g_spec"] == "tens":
            g_size = None
        elif conf["g_spec"] == "chan":
            g_size = 1
        else:
            raise ValueError
        return SimpleNamespace(
            format=Format.from_shorthand(f"XP[{conf['prec']},0](CSN)"),
            calib_config=dict(
                observer_cls=HistogramObserver,
                qscheme_to_overload=torch.per_tensor_symmetric,
                group_size=g_size,
            ),
        )
    elif format_str.startswith("mxint"):
        conf = parse("mxint{prec:d}_{b_size:d}", format_str)
        return SimpleNamespace(
            format=Format.from_shorthand(f"MXINT{conf['prec']}{{{conf['b_size']}}}"),
            calib_config=None,
        )
    elif format_str.startswith("mxfp"):
        conf = parse("mxfp{prec:d}_e{e_bits:d}m{m_bits:d}_{b_size:d}", format_str)
        return SimpleNamespace(
            format=Format.from_shorthand(
                f"MXFP{conf['prec']}[E{conf['e_bits']}M{conf['m_bits']}]{{{conf['b_size']}}}"
            ),
            calib_config=None,
        )
    else:
        raise ValueError


def _get_submodule(model, key):
    parent = model.get_submodule(".".join(key.split(".")[:-1]))
    target_name = key.split(".")[-1]
    target = model.get_submodule(key)
    return parent, target, target_name


def _get_submodule_by_param_name(model, pname):
    return model.get_submodule(".".join(pname.split(".")[:-1]))


def _get_device_buckets(layer_dict):
    device_map = {_n: _m.weight.device for _n, _m in layer_dict.items()}
    devices = set(device_map.values())
    device_buckets = {
        device: [(_n, layer_dict[_n]) for _n, _d in device_map.items() if _d == device]
        for device in devices
    }
    return device_buckets


def _get_and_transform_target_layers(model):
    layer_names = [
        f"{model.base_model_prefix}.{n}"
        for n, m in model.base_model.named_modules()
        if isinstance(m, (transformers.pytorch_utils.Conv1D, torch.nn.Linear))
    ]
    for _n in layer_names:
        parent, target, target_name = _get_submodule(model, _n)
        new_target = MyLinear.from_raw(target)
        new_target.name = _n
        setattr(parent, target_name, new_target)
    return {
        f"{model.base_model_prefix}.{n}": m
        for n, m in model.base_model.named_modules()
        if isinstance(m, (transformers.pytorch_utils.Conv1D, torch.nn.Linear))
    }


def _get_model_params(model):
    return {_n: _m for _n, _m in model.named_parameters()}


def _get_tokenizer_and_model(model_name):
    # tokenizer = AutoTokenizer.from_pretrained(model_name)
    # model = AutoModelForCausalLM.from_pretrained(
    #     model_name,
    #     device_map="auto",
    # )
    pipe = pipeline(
        task="text-generation",
        model=model_name,
        device_map="auto",
    )
    model, tokenizer = pipe.model, pipe.tokenizer

    param_dict = _get_model_params(model)
    layer_dict = _get_and_transform_target_layers(model)

    return tokenizer, model, layer_dict, param_dict


def _save_or_reset_params(model, param_dict, fdir):
    if not os.path.exists(fdir):
        os.mkdir(fdir)
        _save_params(param_dict, fdir)
    else:
        _reset_params(model, param_dict, fdir)


def _save_params(param_dict, fdir):
    print(f"--------Param saving--------")
    tik = time.time()
    for _n, _p in tqdm(param_dict.items(), desc="Saving params"):
        fname = os.path.join(fdir, f"{_n}.pth")
        torch.save(_p.data, fname)
    print(f"time taken: {time.time() - tik} s")


def _reset_params(model, param_dict, fdir):
    print(f"--------Param resetting--------")
    tik = time.time()
    for _n, _p in tqdm(param_dict.items(), desc="Resetting params"):
        _reset_param(_n, _p, fdir)
        _m = _get_submodule_by_param_name(model, _n)
        if isinstance(_m, MyLinear) and _n.endswith("weight"):
            _m.weight_cast = CastTo(ch_axis=_m.wout_ch_axis)

    print(f"time taken: {time.time() - tik} s")


def _reset_param(pname, p, fdir):
    fname = os.path.join(fdir, f"{pname}.pth")
    p.data = torch.load(fname, map_location=p.device)


def _save_weights(layer_dict, fdir):
    for _n, _m in tqdm(layer_dict.items(), desc="Saving params"):
        fname_W = os.path.join(fdir, f"{_n}.weight.pth")
        torch.save(_m.weight.data, fname_W)


def _reset_layer_weight(exp_config, layer_name, layer, fdir=None):
    if fdir is None:
        fdir = os.path.join(exp_config.result_dir, "params")
    if os.path.exists(os.path.join(fdir, f"{layer_name}.weight.pth")):
        fname = os.path.join(fdir, f"{layer_name}.weight.pth")
        _data = torch.load(fname, map_location=layer.weight.device)
    else:
        fname = os.path.join(fdir, f"{layer_name}.pth")
        _data, _, _, _ = torch.load(fname, map_location=layer.weight.device)
    layer.weight.data = _data.to(layer.weight.dtype)
    layer.weight_cast = CastTo(ch_axis=layer.wout_ch_axis)


def _reset_weights(exp_config, layer_dict, fdir=None):
    print(f"--------Weight resetting--------")
    tik = time.time()
    for _n, _m in tqdm(layer_dict.items(), desc="Resetting weights"):
        _reset_layer_weight(exp_config, _n, _m, fdir)
    print(f"time taken: {time.time() - tik} s")


def _get_calib_dataset(exp_config, tokenizer, model):
    _data = get_data(
        tokenizer,
        model,
        dataset=exp_config.calib_dataset,
        split="train",
        seq_len=exp_config.calib_seq_len,
        num_examples=exp_config.calib_num_data,
        skip_examples=exp_config.calib_skip_data,
        result_dir=exp_config.result_dir,
    )
    return _data


def _get_datasets(exp_config, tokenizer, model):
    data_train = get_data(
        tokenizer,
        model,
        dataset=exp_config.dataset,
        split="train",
        num_examples=exp_config.num_data_train,
        skip_examples=exp_config.__dict__.get("skip_data_train", 0),
        result_dir=exp_config.result_dir,
    )
    data_valid = get_data(
        tokenizer,
        model,
        dataset=exp_config.dataset,
        split="validation",
        result_dir=exp_config.result_dir,
    )
    data_test = get_data(
        tokenizer,
        model,
        dataset=exp_config.dataset,
        split="test",
        result_dir=exp_config.result_dir,
    )
    return data_train, data_valid, data_test


def _get_changed_param_dict(param_dict0, param_dict1):
    is_changed = {
        _n: not torch.equal(param_dict0[_n].data, param_dict1[_n].data)
        for _n in param_dict0.keys()
    }
    _temp = (
        {_n: _m for _n, _m in param_dict0.items() if is_changed[_n]},
        {_n: _m for _n, _m in param_dict1.items() if is_changed[_n]},
    )
    return _temp


def _all_quants_saved(exp_config, layer_dict):
    return all(
        [
            os.path.exists(
                os.path.join(exp_config.result_dir, "quantizers", f"{_n}-{_f}.pth")
            )
            for _n in layer_dict.keys()
            for _f in exp_config.weight_format
        ]
    )


def _calibrate_weight_of_layer(exp_config, _n, _m):
    for _f in tqdm(exp_config.weight_format, desc=f"{_n}"):
        fname_quant = os.path.join(
            exp_config.result_dir, "quantizers", f"{_n}.weight-{_f}.pth"
        )
        if not os.path.exists(fname_quant):
            _quantizer_spec = FORMAT_LUT(_f)
            _m.weight_cast.set_format(_quantizer_spec.format)
            if (
                isinstance(_quantizer_spec.format, FixedPoint)
                and _quantizer_spec.calib_config is not None
            ):
                _m.set_weight_calibrator(**_quantizer_spec.calib_config)
                with _m.calibrating_weight(), torch.no_grad():
                    _ = _m._weight
            torch.save(
                ({_n: _m.weight_cast}, {_n: _m.weight_size_in_bytes}), fname_quant
            )
            _m.weight_cast = CastTo(ch_axis=_m.wout_ch_axis)
    # print(
    #     f"Calibration of {_n:<48} done on {str(_m.weight.device)}.",
    #     end="\r",
    # )


def _calibrate_weight_bucket(exp_config, bucket_values):
    for _n, _m in bucket_values:
        _calibrate_weight_of_layer(exp_config, _n, _m)


def _apply_layer_quantizer(exp_config, _n, _m, weight_format, folding):
    fname_quant = os.path.join(
        exp_config.result_dir, "quantizers", f"{_n}.weight-{weight_format}.pth"
    )
    w_quant, w_size = torch.load(fname_quant, map_location=_m.weight.device)  #
    if folding:
        _m.weight.data = w_quant[_n](_m.weight.data)
        _m.weight_cast = CastTo(ch_axis=_m.wout_ch_axis)
    else:
        _m.weight_cast = w_quant[_n]
    return sum(w_size.values())


def _apply_quantizers(exp_config, layer_dict, weight_format, folding=False):
    w_size = 0.0
    for _n, _m in tqdm(layer_dict.items(), desc="Applying quantizers"):
        w_size += _apply_layer_quantizer(exp_config, _n, _m, weight_format, folding)
    return w_size


class HessianAccumulator:
    def __init__(self, module, result_dir, accum_hess_on_cpu=True):
        self.module = module
        self.example_counter = 0
        self.fname = os.path.join(result_dir, f"{module.name}.pth")
        self.accum_hess_on_cpu = accum_hess_on_cpu
        if os.path.exists(self.fname):
            self.H = torch.load(self.fname)
            self.module.fname_H = self.fname
            self.measured = True
        else:
            self.H = None
            self.module.fname_H = None
            self.measured = False

    def measure_hessian(self, inp):
        if not self.measured:
            if self.H is None:
                if self.accum_hess_on_cpu:
                    self.H = torch.zeros(1).to("cpu")
                else:
                    self.H = torch.zeros(1).to(inp.device)
            if len(inp.shape) == 2:
                inp = inp.unsqueeze(0)
            tmp = inp.shape[0]
            if isinstance(self.module, torch.nn.Linear):
                if len(inp.shape) == 3:
                    inp = inp.reshape((-1, inp.shape[-1]))
                inp = inp.t()
            else:
                raise RuntimeError("can't measure H")
            self.H *= self.example_counter / (self.example_counter + tmp)
            self.example_counter += tmp
            inp = math.sqrt(2 / self.example_counter) * inp.float()
            if self.accum_hess_on_cpu:
                self.H = self.H + inp.matmul(inp.t()).to("cpu")
            else:
                self.H = self.H + inp.matmul(inp.t()).to(inp.device)
        # TODO: measure output power
        # out = inp @ self.module.weight.t()

    def save_H(self):
        if not self.measured:
            torch.save(self.H, self.fname)
            self.module.fname_H = self.fname


@contextmanager
def _accumulate_H(layer, result_dir, accum_hess_on_cpu=True):
    layer.obc = HessianAccumulator(
        layer, result_dir, accum_hess_on_cpu=accum_hess_on_cpu
    )
    yield layer
    layer.obc.save_H()
    del layer.obc


@contextmanager
def _accumulate_Hs(
    layer_dict,
    result_dir,
    accum_hess_on_cpu=True,
):
    with ExitStack() as stack:
        yield [
            stack.enter_context(
                _accumulate_H(
                    _m,
                    result_dir,
                    accum_hess_on_cpu=accum_hess_on_cpu,
                )
            )
            for _, _m in layer_dict.items()
        ]


def _optimize_Q(quant, weight, hess, percdamp, block_size, microblock_size):
    W = weight.data.clone().float()
    ncols = W.shape[1]
    H = hess.data.clone().float()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    Q = torch.zeros_like(W)
    damp = percdamp * torch.mean(torch.diag(H))
    diag = torch.arange(ncols, device=H.device)
    H[diag, diag] += damp
    H = torch.linalg.cholesky(H)
    Hinv = torch.cholesky_inverse(H)
    del H
    Hinv = torch.linalg.cholesky(Hinv, upper=True)

    for i1 in range(0, ncols, block_size):
        i2 = min(i1 + block_size, ncols)
        count = i2 - i1
        _W = W[:, i1:i2].clone()
        _Q = torch.zeros_like(_W)
        _E = torch.zeros_like(_W)
        _Hinv = Hinv[i1:i2, i1:i2]

        for j1 in range(0, count, microblock_size):
            j2 = min(j1 + microblock_size, count)
            w = _W[:, j1:j2]
            hinv = _Hinv[j1:j2, j1:j2]
            q = quant(w)
            err = (w - q).matmul(torch.linalg.inv(hinv))
            _Q[:, j1:j2] = q
            _W[:, j2:] -= err.matmul(_Hinv[j1:j2, j2:])
            _E[:, j1:j2] = err

        Q[:, i1:i2] = _Q
        W[:, i2:] -= _E.matmul(Hinv[i1:i2, i2:])
    torch.cuda.synchronize()

    dW = Q - weight.data.clone().float()
    mse = (dW @ hess.float() @ dW.t()).mean()
    return Q, mse


def _get_optimized_Q(quant, weight, hess, obc_percdamps, block_size):
    microblock_size = quant.format.block_size if quant.format.blocked else 1
    Q = quant(weight.data).clone().float()
    dW = Q - weight.data.clone().float()
    mse0 = (dW @ hess.float() @ dW.t()).mean()
    mse = mse0
    percdamp = math.inf
    for _percdamp in obc_percdamps:
        try:
            _Q, _mse = _optimize_Q(
                quant, weight, hess, _percdamp, block_size, microblock_size
            )
        except:
            _Q, _mse = None, torch.Tensor([torch.nan])
        if not torch.isnan(_mse).item() and _mse < mse:
            Q, mse, percdamp = _Q, _mse, _percdamp
    return Q, mse0, mse, percdamp


def _all_Hs_or_Qs_saved(layer_dict, fdir):
    return all(
        [os.path.exists(os.path.join(fdir, f"{_n}.pth")) for _n in layer_dict.keys()]
    )


def _all_Qs_saved_for_lr(layer_dict, fdir, _lr):
    return all(
        [
            os.path.exists(os.path.join(fdir, f"{_n}_lr{_lr}.pth"))
            for _n in layer_dict.keys()
        ]
    )


def _find_and_log_Q(exp_config, _n, _m, fdir_H):
    fname_H = os.path.join(fdir_H, f"{_n}.pth")
    hess = torch.load(fname_H, map_location=_m.weight.device)
    for _f in exp_config.weight_format:
        fdir_Q = os.path.join(exp_config.result_dir, f"weights_{_f}_gptq")
        fname_Q = os.path.join(fdir_Q, f"{_n}.pth")
        if not os.path.exists(fname_Q):
            _reset_layer_weight(exp_config, _n, _m)
            _apply_layer_quantizer(exp_config, _n, _m, _f, folding=False)
            if hess is None:
                Q, mse0, mse, percdamp = (
                    _m.weight_cast(_m.weight.data).clone().float(),
                    0.0,
                    0.0,
                    None,
                )
            else:
                Q, mse0, mse, percdamp = _get_optimized_Q(
                    _m.weight_cast,
                    _m.weight,
                    hess,
                    exp_config.obc_percdamps,
                    exp_config.obc_block_size,
                )
            torch.save(
                (Q.to(_m.weight.dtype), mse0, mse, percdamp),
                os.path.join(fdir_Q, fname_Q),
            )
    print(
        f"Qs of {_n:<48} computed on {str(_m.weight.device)}.",
        end="\r",
    )


def _compute_Q_bucket(exp_config, bucket_values, layer_dict, fdir_H):
    for _n, _m in bucket_values:
        _find_and_log_Q(exp_config, _n, _m, fdir_H)


def _eval_nll(model, data, half=HALF_WHEN_POSSIBLE):
    _nlls = []
    model.eval()
    with torch.no_grad(), (
        torch.autocast(device_type="cuda", dtype=torch.float16)
        if half
        else nullcontext()
    ):
        for _d in tqdm(data, desc="Evaluating NLL"):
            _nlls.append(model(**_d).loss.item())
    return torch.Tensor(_nlls)


@contextmanager
def _prompt_bos(model_name, tokenizer):
    r"""
    Within this context the tokenizer adds its BOS token to every prompt it encodes, if the model
    belongs to one of PROMPT_BOS_FAMILIES and its tokenizer defines a BOS token but does not add it
    when encoding (the Gemma 4 instruction-tuned tokenizers).  Used for the downstream tasks only;
    the tokenizer is restored on exit.
    """
    _needed = (
        any(model_name.startswith(_f) for _f in PROMPT_BOS_FAMILIES)
        and tokenizer.bos_token_id is not None
        and tokenizer("Hello world").input_ids[:1] != [tokenizer.bos_token_id]
    )
    if not _needed:
        yield False
        return

    from tokenizers.processors import TemplateProcessing

    _bos, _bos_id = tokenizer.bos_token, tokenizer.bos_token_id
    _plain = tokenizer("Hello world", add_special_tokens=False).input_ids
    _post_processor = tokenizer._tokenizer.post_processor
    tokenizer._tokenizer.post_processor = TemplateProcessing(
        single=f"{_bos} $A",
        pair=f"{_bos} $A {_bos}:1 $B:1",
        special_tokens=[(_bos, _bos_id)],
    )
    assert (
        tokenizer("Hello world").input_ids == [_bos_id] + _plain
    ), f"{model_name}: the tokenizer does not add {_bos!r}"
    print(f"--------Prompts start with {_bos!r} ({model_name})--------")
    try:
        yield True
    finally:
        tokenizer._tokenizer.post_processor = _post_processor


def _eval_model(tasks, model, tokenizer, batch_size, **kwargs):
    print(f"--------Evaluate {tasks}--------")
    import lm_eval
    from lm_eval.models.huggingface import HFLM

    _res = lm_eval.simple_evaluate(
        model=HFLM(model, tokenizer=tokenizer, batch_size=batch_size),
        tasks=tasks,
        **kwargs,
    )

    return _res["results"]


def do_eval_local(exp_config, materials, indlude_gptq_ft=False):
    print(f"========Local loss eval========")
    model = materials.model
    layer_dict = materials.layer_dict
    data_test = materials.data_test
    for _f in exp_config.weight_format:
        tik = time.time()
        gptq_dir = os.path.join(exp_config.result_dir, f"weights_{_f}_gptq")
        ft_dir = os.path.join(exp_config.result_dir, f"weights_{_f}_ft")
        gptq_ft_dir = os.path.join(exp_config.result_dir, f"weights_{_f}_gptq_ft")
        fname_mses = os.path.join(exp_config.result_dir, f"local_losses_{_f}.pth")
        if not os.path.exists(fname_mses):
            _reset_weights(exp_config, layer_dict)
            fdir_H = os.path.join(exp_config.result_dir, f"hessians_test")
            if not os.path.exists(fdir_H):
                os.mkdir(fdir_H)
            # accumulate H if not yet done
            if not _all_Hs_or_Qs_saved(layer_dict, fdir_H):
                with accumulate_Hs(layer_dict, fdir_H), torch.no_grad():
                    for _d in tqdm(data_test, desc="Accumulating H"):
                        model(**_d)
            # apply weight quantizers
            _apply_quantizers(exp_config, layer_dict, _f, folding=True)
            # eval mses
            mse_calib, mse_gptq, mse_ft, mse_gptq_ft = {}, {}, {}, {}
            for _n, _m in layer_dict.items():
                fname_H = os.path.join(fdir_H, f"{_n}.pth")
                fname_Q_gptq = os.path.join(gptq_dir, f"{_n}.pth")
                fname_Q_ft = os.path.join(ft_dir, f"{_n}.pth")
                fname_Q_gptq_ft = os.path.join(gptq_ft_dir, f"{_n}.pth")
                hess = torch.load(fname_H, map_location=_m.weight.device)
                dW = (_m._weight - _m.weight).clone().float()
                mse_calib[_n] = (dW @ hess.float() @ dW.t()).mean().item()
                Q, _, _, _ = torch.load(fname_Q_gptq, map_location=_m.weight.device)
                dW = Q.to(_m.weight.device) - _m.weight.clone().float()
                mse_gptq[_n] = (dW @ hess.float() @ dW.t()).mean().item()
                Q = torch.load(fname_Q_ft, map_location=_m.weight.device)
                dW = Q.to(_m.weight.device) - _m.weight.clone().float()
                mse_ft[_n] = (dW @ hess.float() @ dW.t()).mean().item()
                if indlude_gptq_ft:
                    Q = torch.load(fname_Q_gptq_ft, map_location=_m.weight.device)
                    dW = Q.to(_m.weight.device) - _m.weight.clone().float()
                    mse_gptq_ft[_n] = (dW @ hess.float() @ dW.t()).mean().item()
                else:
                    mse_gptq_ft[_n] = None
            torch.save((mse_calib, mse_gptq, mse_ft, mse_gptq_ft), fname_mses)
        else:
            print("ALREADY DONE!")
            mse_calib, mse_gptq, mse_ft, mse_gptq_ft = torch.load(fname_mses)
        print(f"MSEs per layer ({_f}):")
        # for _n in layer_dict.keys():
        #     print(
        #         f"{_n:<32}| \tmse_calib = {mse_calib[_n]:>12.4f}, \tmse_gptq = {mse_gptq[_n]:>12.4f}, \tmse_ft = {mse_ft[_n]:>12.4f}"
        #         + f", \tmse_gptq_ft = {mse_gptq_ft[_n]:>12.4f}"
        #         if indlude_gptq_ft
        #         else ""
        #     )
        print(f"time taken: {time.time() - tik} s")
    return mse_calib, mse_gptq, mse_ft, mse_gptq_ft


def do_eval_global(exp_config, materials, half=False):
    print(f"========Global loss eval========-")
    splits = ("train", "test", "valid")
    model = materials.model
    layer_dict = materials.layer_dict
    _nlls0 = {_split: None for _split in splits}
    for _f in exp_config.weight_format:
        tik = time.time()
        fname_nlls = os.path.join(exp_config.result_dir, f"global_losses_{_f}.pth")
        gptq_dir = os.path.join(exp_config.result_dir, f"weights_{_f}_gptq")

        results = torch.load(fname_nlls) if os.path.exists(fname_nlls) else {}
        for _split in splits:
            if not _split in results:
                _reset_weights(exp_config, layer_dict)
                dataset = eval(f"materials.data_{_split}")

                # raw model eval
                if _nlls0[_split] is None:
                    _nlls0[_split] = _eval_nll(model, dataset, half=half)
                nlls0 = _nlls0[_split]

                # apply weight quantizers
                _apply_quantizers(exp_config, layer_dict, _f, folding=True)

                # rtn model eval
                nlls_rtn = _eval_nll(model, dataset, half=half)

                # gptq model eval
                for _n, _m in layer_dict.items():
                    fname_Q = os.path.join(gptq_dir, f"{_n}.pth")
                    Q, _, _, _ = torch.load(fname_Q, map_location=_m.weight.device)
                    _m.weight.data = Q.to(_m.weight.dtype)
                nlls_gptq = _eval_nll(model, dataset, half=half)

                results.update({_split: (nlls0, nlls_rtn, nlls_gptq)})
        torch.save(results, fname_nlls)
        for _split in splits:
            print(
                f"NLLs on {_split} ({_f}) (raw, rtn, gptq): \t{results[_split][0].mean()}\t{results[_split][1].mean()}\t{results[_split][2].mean()}"
            )
        print(f"time taken: {time.time() - tik} s")


def _get_quant_error(exp_config, _weights, _format, _method="rtn"):
    if _method == "rtn":
        _quants = (
            torch.load(
                os.path.join(
                    exp_config.result_dir, "quantizers", f"quantizer_{_n}_{_format}.pth"
                )
            )[0][_n]
            for _n, _ in _weights.items()
        )
        return {_n: _q(_w) - _w for (_n, _w), _q in zip(_weights.items(), _quants)}
    else:

        def get_fname_W(_n):
            return os.path.join(exp_config.result_dir, f"weight_float", f"W_{_n}.pth")

        def get_fname_Q(_n):
            return os.path.join(
                exp_config.result_dir, f"weights_{_format}_{_method}", f"{_n}.pth"
            )

        return {
            _n: torch.load(get_fname_Q(_n), map_location=_m.device)[0]
            - torch.load(get_fname_W(_n), map_location=_m.device)
            for _n, _m in _weights.items()
        }


def _init_common_ll_features():
    _res = {}
    for _split in LL_SPLITS:
        _res["common"] = {
            _split: SimpleNamespace(
                loss0=None,
                _t1_rand={},
                _t2_rand={},
            )
        }
    return _res


def _quick_reset_weights(layer_dict, _w):
    for _n, _m in layer_dict.items():
        _m.weight.data = _w[_n]
        _m.weight_cast = CastTo(ch_axis=_m.wout_ch_axis)


def _quick_reset_params(model, param_dict, _P):
    for _n, _p in param_dict.items():
        _p.data = _P[_n]
        _m = _get_submodule_by_param_name(model, _n)
        if isinstance(_m, MyLinear) and _n.endswith("weight"):
            _m.weight_cast = CastTo(ch_axis=_m.wout_ch_axis)


def _db_to_lamb(_db):
    return 10.0 ** -(_db / 20.0)


def _snr(_signal, _noise):
    return 20.0 * np.log10(_signal / _noise)


def _perturb_params(param_dict, seed=42, snr=SNR_HIGH):
    _P = {_n: _p.detach().clone() for _n, _p in param_dict.items()}
    _norm_p = g_l2_norm(_P)
    _dP = g_scale(g_rand_unit_like(_P, seed=seed), DP_SCALE)
    _lamb = _db_to_lamb(snr)
    for _n, _p in param_dict.items():
        _p.data = _P[_n] + _dP[_n] * _lamb / DP_SCALE * _norm_p
    del _P, _dP


def _measure_typical_loss_landscape(_res_file, exp_config, exp_handle, overwrite=False):
    if os.path.exists(_res_file):
        _res = torch.load(_res_file)
    else:
        _res = SimpleNamespace()
        torch.save(_res, _res_file)

    _P = {_n: _p.detach().clone() for _n, _p in exp_handle.param_dict.items()}
    if not hasattr(_res, "p_dimensionality"):
        _res.p_dimensionality = g_dimensionality(_P)
        _res.norm_p = g_l2_norm(_P)
        torch.save(_res, _res_file)
    if not hasattr(_res, "metric0"):
        with _prompt_bos(exp_config.model_name, exp_handle.tokenizer):
            _res.metric0 = _eval_model(
                exp_config.tasks,
                exp_handle.model,
                exp_handle.tokenizer,
                exp_config.batch_size,
            )
    else:
        for _t in exp_config.tasks:
            if not _t in _res.metric0:
                with _prompt_bos(exp_config.model_name, exp_handle.tokenizer):
                    _res.metric0[_t] = _eval_model(
                        _t,
                        exp_handle.model,
                        exp_handle.tokenizer,
                        exp_config.batch_size,
                    )[_t]
    torch.save(_res, _res_file)
    for _t in exp_config.loss_task_config.tasks:
        if not _t in _res.metric0:
            _res.metric0[_t] = _eval_model(
                _t,
                exp_handle.model,
                exp_handle.tokenizer,
                exp_config.batch_size,
                limit=exp_config.loss_task_config.limit,
            )[_t]
    torch.save(_res, _res_file)

    if not hasattr(_res, "metric"):
        _res.metric = {}

    for _s in range(NUM_RAND_SAMP):
        print(f"--------Computing for rand seed {_s}--------")
        tik = time.time()
        _dP = g_scale(g_rand_unit_like(_P, seed=_s), DP_SCALE)
        if overwrite:
            __computed = {}
        elif _s in _res.metric:
            __computed = {_k: _v for _k, _v in zip(_res.snr, _res.metric[_s])}
        else:
            __computed = {}

        _metric = []
        for _db in tqdm(DBS, desc="Sweeping DBs"):
            if _db in __computed:
                for _t in exp_config.loss_task_config.tasks:
                    if _t not in __computed[_db]:
                        __computed[_db][_t] = _eval_model(
                            _t,
                            exp_handle.model,
                            exp_handle.tokenizer,
                            exp_config.batch_size,
                            limit=exp_config.loss_task_config.limit,
                        )[_t]
                _metric.append(__computed[_db])
            else:
                _lamb = _db_to_lamb(_db)
                for _n, _p in exp_handle.param_dict.items():
                    _p.data = _P[_n] + _dP[_n] * _lamb / DP_SCALE * _res.norm_p
                _metric.append(
                    _eval_model(
                        exp_config.loss_task_config.tasks,
                        exp_handle.model,
                        exp_handle.tokenizer,
                        exp_config.batch_size,
                        limit=exp_config.loss_task_config.limit,
                    )
                )
            print(f"SNR = {_db} : {_metric[-1]}")
        _res.metric[_s] = _metric
        del _dP
        torch.save(_res, _res_file)
        print(f"time taken: {time.time() - tik} s")
    del _P

    _res.snr = DBS
    torch.save(_res, _res_file)

    return _res


def _measure_interpolated_metric_landscape(_res_file, exp_config, exp_handle):
    r"""
    exp_handle.model is expected to be brought to the state of the target parameter of interpolation, _P1.
    """
    if os.path.exists(_res_file):
        _res = torch.load(_res_file)
    else:
        _res = SimpleNamespace()
        torch.save(_res, _res_file)

    _P1 = {_n: _p.detach().clone() for _n, _p in exp_handle.param_dict.items()}
    _res.p_dimensionality = g_dimensionality(_P1)
    _res.norm_p1 = g_l2_norm(_P1)
    _reset_params(
        exp_handle.model,
        exp_handle.param_dict,
        os.path.join(exp_config.result_dir, "params"),
    )
    _P0 = {_n: _p.detach().clone() for _n, _p in exp_handle.param_dict.items()}
    _res.norm_p0 = g_l2_norm(_P0)
    _res.norm_diff = g_l2_dist(_P0, _P1)

    # _P0 = {_n: _p.detach().clone() for _n, _p in exp_handle.param_dict.items()}
    # _res.p_dimensionality = g_dimensionality(_P0)
    # _res.norm_p0 = g_l2_norm(_P0)
    # _reset_params(
    #     exp_handle.model,
    #     exp_handle.param_dict,
    #     os.path.join(exp_config.compare_against_result_dir, "params"),
    # )
    # _P1 = {_n: _p.detach().clone() for _n, _p in exp_handle.param_dict.items()}
    # _res.norm_p1 = g_l2_norm(_P1)
    # _res.norm_diff = g_l2_dist(_P0, _P1)

    torch.save(_res, _res_file)

    snr_ = _snr(_res.norm_p0, _res.norm_diff)
    assert SNR_LOW <= snr_ <= SNR_HIGH, f"unexpected SNR = {snr_} dB"
    _res_snr = np.arange(snr_, SNR_HIGH + SNR_DELTA, SNR_DELTA)
    _res_lambs = 10 ** -(_res_snr / 20.0) * _res.norm_p0 / _res.norm_diff

    # if hasattr(_res, "metric"):
    #     __res_metric = _res.metric
    #     __res_snr = _res.snr
    #     __computed = {_k: _v for _k, _v in zip(__res_snr, __res_metric)}
    # else:
    #     _res.metric = {}
    #     __computed = {}

    if (
        hasattr(_res, "metric")
        and len(_res.lambs) == len(_res_lambs)
        and np.allclose(_res.lambs, _res_lambs, atol=1e-6)
    ):
        print(f"--------Computing metric for {_res_file}--------")
        print(f"Already exists: {_res_file}!")
        tik = time.time()
        for _i, (_s, _l) in tqdm(
            enumerate(zip(_res_snr, _res_lambs)), desc="Sweeping SNRs"
        ):
            for _t in exp_config.loss_task_config.tasks:
                if not _t in _res.metric[_i]:
                    for _n, _p in exp_handle.param_dict.items():
                        _p.data = _P1[_n].data * _l + _P0[_n].data * (1.0 - _l)
                    _res.metric[_i][_t] = _eval_model(
                        [_t],
                        exp_handle.model,
                        exp_handle.tokenizer,
                        exp_config.batch_size,
                        limit=exp_config.loss_task_config.limit,
                    )[_t]
        torch.save(_res, _res_file)
        print(f"time taken: {time.time() - tik} s")
    else:
        _res.metric = []
        print(f"--------Computing metric for {_res_file}--------")
        tik = time.time()
        _metric = []
        # __snr, __metric, __lambs = [], [], []
        for _s, _l in tqdm(zip(_res_snr, _res_lambs), desc="Sweeping SNRs"):
            # __snr.append(_s)
            # __lambs.append(_l)
            # if _s in __computed:
            #     __metric.append(__computed[_s])
            # else:
            for _n, _p in exp_handle.param_dict.items():
                _p.data = _P1[_n].data * _l + _P0[_n].data * (1.0 - _l)
            _metric.append(
                _eval_model(
                    exp_config.loss_task_config.tasks,
                    exp_handle.model,
                    exp_handle.tokenizer,
                    exp_config.batch_size,
                    limit=exp_config.loss_task_config.limit,
                )
            )
        _res.metric = _metric
        _res.snr = _res_snr
        _res.lambs = _res_lambs

        torch.save(_res, _res_file)
        print(f"time taken: {time.time() - tik} s")

    del _P0, _P1

    return _res


def __measure_typical_loss_landscape(
    _res_file, exp_config, exp_handle, offload_device=None
):
    if os.path.exists(_res_file):
        _res = torch.load(_res_file)
    else:
        _res = SimpleNamespace()
        torch.save(_res, _res_file)

    _P = {
        _n: _p.detach().clone().to(device=offload_device)
        for _n, _p in exp_handle.param_dict.items()
    }
    if not hasattr(_res, "p_dimensionality"):
        _res.p_dimensionality = g_dimensionality(_P)
        _res.norm_p = g_l2_norm(_P)
        torch.save(_res, _res_file)
    if not hasattr(_res, "metric0"):
        _res.metric0 = _eval_model(
            exp_config.tasks,
            exp_handle.model,
            exp_handle.tokenizer,
            exp_config.batch_size,
        )
    else:
        for _t in exp_config.tasks:
            if not _t in _res.metric0:
                _res.metric0[_t] = _eval_model(
                    [_t],
                    exp_handle.model,
                    exp_handle.tokenizer,
                    exp_config.batch_size,
                )[_t]
    torch.save(_res, _res_file)

    if not hasattr(_res, "metric"):
        _res.metric = {}

    for _s in range(NUM_RAND_SAMP):
        print(f"--------Computing for rand seed {_s}--------")
        tik = time.time()
        _dP = g_scale(g_rand_unit_like(_P, seed=_s), DP_SCALE)
        if _s in _res.metric:
            __computed = {_k: _v for _k, _v in zip(_res.snr, _res.metric[_s])}
        else:
            __computed = {}

        _metric = []
        for _db in tqdm(DBS, desc="Sweeping DBs"):
            if _db in __computed:
                _metric.append(__computed[_db])
            else:
                _lamb = _db_to_lamb(_db)
                for _n, _p in exp_handle.param_dict.items():
                    _p.data = _P[_n] + _dP[_n] * _lamb / DP_SCALE * _res.norm_p
                _metric.append(
                    _eval_model(
                        exp_config.loss_task_config.tasks,
                        exp_handle.model,
                        exp_handle.tokenizer,
                        exp_config.batch_size,
                        limit=exp_config.loss_task_config.limit,
                    )
                )
        _res.metric[_s] = _metric
        del _dP
        torch.save(_res, _res_file)
        print(f"time taken: {time.time() - tik} s")
    del _P

    _res.snr = DBS
    torch.save(_res, _res_file)

    return _res


def __measure_interpolated_metric_landscape(
    _res_file, exp_config, exp_handle, offload_device=None
):
    r"""
    exp_handle.model is expected to be brought to the state of the target parameter of interpolation, _P1.
    """
    if os.path.exists(_res_file):
        _res = torch.load(_res_file)
    else:
        _res = SimpleNamespace()
        torch.save(_res, _res_file)

    _res.p_dimensionality = g_dimensionality(exp_handle.param_dict)
    _res.norm_p1 = g_l2_norm(exp_handle.param_dict)
    _P1 = {
        _n: _p.detach().clone().to(device=offload_device)
        for _n, _p in exp_handle.param_dict.items()
    }
    _reset_params(
        exp_handle.model,
        exp_handle.param_dict,
        os.path.join(exp_config.result_dir, "params"),
    )
    _P0 = {
        _n: _p.detach().clone().to(device=offload_device)
        for _n, _p in exp_handle.param_dict.items()
    }
    _res.norm_p0 = g_l2_norm(_P0)
    _res.norm_diff = g_l2_dist(_P0, _P1)

    # _P0 = {_n: _p.detach().clone() for _n, _p in exp_handle.param_dict.items()}
    # _res.p_dimensionality = g_dimensionality(_P0)
    # _res.norm_p0 = g_l2_norm(_P0)
    # _reset_params(
    #     exp_handle.model,
    #     exp_handle.param_dict,
    #     os.path.join(exp_config.compare_against_result_dir, "params"),
    # )
    # _P1 = {_n: _p.detach().clone() for _n, _p in exp_handle.param_dict.items()}
    # _res.norm_p1 = g_l2_norm(_P1)
    # _res.norm_diff = g_l2_dist(_P0, _P1)

    torch.save(_res, _res_file)

    snr_ = _snr(_res.norm_p0, _res.norm_diff)
    assert SNR_LOW <= snr_ <= SNR_HIGH, f"unexpected SNR = {snr_} dB"
    _res_snr = np.arange(snr_, SNR_HIGH + SNR_DELTA, SNR_DELTA)
    _res_lambs = 10 ** -(_res_snr / 20.0) * _res.norm_p0 / _res.norm_diff

    # if hasattr(_res, "metric"):
    #     __res_metric = _res.metric
    #     __res_snr = _res.snr
    #     __computed = {_k: _v for _k, _v in zip(__res_snr, __res_metric)}
    # else:
    #     _res.metric = {}
    #     __computed = {}

    if (
        hasattr(_res, "metric")
        and len(_res.lambs) == len(_res_lambs)
        and np.allclose(_res.lambs, _res_lambs, atol=1e-6)
    ):
        print(f"Already computed for {_res_file}!")
    else:
        _res.metric = {}

        print(f"--------Computing metric for {_res_file}--------")
        tik = time.time()
        _metric = []
        # __snr, __metric, __lambs = [], [], []
        for _s, _l in tqdm(zip(_res_snr, _res_lambs), desc="Sweeping SNRs"):
            # __snr.append(_s)
            # __lambs.append(_l)
            # if _s in __computed:
            #     __metric.append(__computed[_s])
            # else:
            for _n, _p in exp_handle.param_dict.items():
                _p.data = _P1[_n].data * _l + _P0[_n].data * (1.0 - _l)
            _metric.append(
                _eval_model(
                    exp_config.loss_task_config.tasks,
                    exp_handle.model,
                    exp_handle.tokenizer,
                    exp_config.batch_size,
                    limit=exp_config.loss_task_config.limit,
                )
            )
        _res.metric = _metric
        _res.snr = _res_snr
        _res.lambs = _res_lambs

        torch.save(_res, _res_file)
        print(f"time taken: {time.time() - tik} s")

    del _P0, _P1

    return _res


def do_planning(exp_config):
    if not os.path.exists(exp_config.result_dir):
        os.mkdir(exp_config.result_dir)
    if not os.path.exists(exp_config.compare_against_result_dir):
        os.mkdir(exp_config.compare_against_result_dir)
    exp_config.num_gpus = torch.cuda.device_count()
    fname_exp_config = os.path.join(exp_config.result_dir, "exp_config.pth")
    if os.path.exists(fname_exp_config):
        old_exp_config = torch.load(fname_exp_config)
        old_exp_config.workers_per_gpu = exp_config.workers_per_gpu
        exp_config = SimpleNamespace(
            **{**old_exp_config.__dict__, **exp_config.__dict__}
        )
        if exp_config.num_gpus != torch.cuda.device_count():
            logging.warning(
                f"existing experiment results was run on {exp_config.num_gpus} GPUs, but current system has {torch.cuda.device_count()} GPUs."
            )
            exp_config.num_gpus = torch.cuda.device_count()
            # raise RuntimeError(
            #     f"existing experiment results was run on {exp_config.num_gpus} GPUs, but current system has {torch.cuda.device_count()} GPUs."
            # )
    torch.save(exp_config, fname_exp_config)
    print(exp_config)
    return exp_config


def do_preparation(exp_config):
    tokenizer, model, layer_dict, param_dict = _get_tokenizer_and_model(
        exp_config.model_name
    )
    print(f"Parameter tensor count = {len(param_dict):,}")
    print(f"Parameter count = {sum([_p.numel() for _p in param_dict.values()]):,}")
    _t, _model, _ld, _param_dict = _get_tokenizer_and_model(
        exp_config.compare_against_model_name
    )
    param_dict, _param_dict = _get_changed_param_dict(param_dict, _param_dict)
    layer_dict = {
        _k: _v for _k, _v in layer_dict.items() if f"{_k}.weight" in param_dict.keys()
    }
    _save_or_reset_params(
        model, param_dict, os.path.join(exp_config.result_dir, "params")
    )
    _save_or_reset_params(
        _model,
        _param_dict,
        os.path.join(exp_config.compare_against_result_dir, "params"),
    )

    del _t, _model, _ld, _param_dict

    print(f"Changed parameter tensor count = {len(param_dict):,}")
    print(
        f"Changed parameter count = {sum([_p.numel() for _p in param_dict.values()]):,}"
    )

    print(f"Quantizable layer count = {len(layer_dict):,}")
    print(
        f"Quantizable layer parameter count = {sum([_l.weight.numel() for _l in layer_dict.values()]):,}"
    )
    print(layer_dict.keys())

    data_calib = _get_calib_dataset(exp_config, tokenizer, model)

    # data_train, data_valid, data_test = _get_datasets(exp_config, tokenizer, model)

    return SimpleNamespace(
        tokenizer=tokenizer,
        model=model,
        layer_dict=layer_dict,
        param_dict=param_dict,
        data_calib=data_calib,
        # data_train=data_train,
        # data_valid=data_valid,
        # data_test=data_test,
    )


def do_weight_calibration(exp_config, materials):
    layer_dict = materials.layer_dict
    if not _all_quants_saved(exp_config, layer_dict):
        print(f"======== Weight calibration ({exp_config.model_name}) ========")
        tik = time.time()

        quantizers_dir = os.path.join(exp_config.result_dir, "quantizers")
        if not os.path.exists(quantizers_dir):
            os.mkdir(quantizers_dir)
        import torch.multiprocessing as mp

        mp.set_start_method("spawn", force=True)
        device_buckets = _get_device_buckets(layer_dict)
        print(f"Number of device buckets = {len(device_buckets)}")
        _ps = []
        for _items in device_buckets.values():
            # for _idx in range(exp_config.workers_per_gpu):
            _p = mp.Process(
                target=_calibrate_weight_bucket,
                # [_idx :: exp_config.workers_per_gpu],
                args=(exp_config, _items),
            )
            _p.start()
            _ps.append(_p)
        for _p in _ps:
            _p.join()

        print(
            "Calibration DONE!                                                       "
        )
        print(f"time taken: {time.time() - tik} s")


def do_gptq(exp_config, materials):
    print(f"======== GPTQ ({exp_config.model_name}) ========")
    print(f"--------Computing H--------")
    tik = time.time()
    fdir_H = os.path.join(exp_config.result_dir, f"hessians_gptq")
    if not os.path.exists(fdir_H):
        os.mkdir(fdir_H)
    # accumulate H if not yet done
    if not _all_Hs_or_Qs_saved(materials.layer_dict, fdir_H):
        _reset_weights(exp_config, materials.layer_dict)
        with _accumulate_Hs(
            materials.layer_dict,
            fdir_H,
            accum_hess_on_cpu=exp_config.obc_accum_hess_on_cpu,
        ), torch.no_grad():
            for _d in tqdm(materials.data_calib, desc="Accumulating H"):
                materials.model(**_d)
    print("H computation DONE!")
    print(f"time taken: {time.time() - tik} s")

    print(f"--------Computing Q--------")
    tik = time.time()
    # optimize Q if not yet done
    for _f in exp_config.weight_format:
        fdir_Q = os.path.join(exp_config.result_dir, f"weights_{_f}_gptq")
        if not os.path.exists(fdir_Q):
            os.mkdir(fdir_Q)
    for _f in exp_config.weight_format:
        fdir_Q = os.path.join(exp_config.result_dir, f"weights_{_f}_gptq")
        if not _all_Hs_or_Qs_saved(materials.layer_dict, fdir_Q):
            import torch.multiprocessing as mp

            mp.set_start_method("spawn", force=True)
            device_buckets = _get_device_buckets(materials.layer_dict)
            print(f"Number of device buckets = {len(device_buckets)}")
            _ps = []
            for _items in device_buckets.values():
                for _idx in range(exp_config.workers_per_gpu):
                    _p = mp.Process(
                        target=_compute_Q_bucket,
                        args=(
                            exp_config,
                            _items[_idx :: exp_config.workers_per_gpu],
                            materials.layer_dict,
                            fdir_H,
                        ),
                    )
                    _p.start()
                    _ps.append(_p)
            for _p in _ps:
                _p.join()
        # else:
        #     for _n, _m in tqdm(materials.layer_dict.items(), desc=f"Re-saving Q's for {_f}"):
        #         fname_Q = os.path.join(fdir_Q, f"{_n}.pth")
        #         Q, mse0, mse, percdamp = torch.load(fname_Q)
        #         torch.save(
        #             (Q.to(_m.weight.dtype), mse0, mse, percdamp),
        #             fname_Q,
        #         )
    print(
        f"Q computation DONE!                                                          "
    )
    print(f"time taken: {time.time() - tik} s")


def do_measure_typical_loss_landscape(exp_config, materials):
    _reset_params(
        materials.model,
        materials.param_dict,
        os.path.join(exp_config.result_dir, "params"),
    )

    print(f"========Typical loss landscape measurement for base ({exp_config.model_name}) ========")
    _res_file = os.path.join(exp_config.result_dir, f"loss_landscape.pth")
    _ = _measure_typical_loss_landscape(_res_file, exp_config, materials, overwrite=False)

    for _f in exp_config.weight_format:
        print(
            f"========Typical loss landscape measurement for {_f} ({exp_config.model_name}) ========"
        )
        _res_file = os.path.join(exp_config.result_dir, f"loss_landscape_{_f}.pth")
        _reset_params(
            materials.model,
            materials.param_dict,
            os.path.join(exp_config.result_dir, "params"),
        )
        _apply_quantizers(exp_config, materials.layer_dict, _f, folding=True)
        _ = _measure_typical_loss_landscape(_res_file, exp_config, materials, overwrite=False)

        print(f"========Typical loss landscape measurement for {_f}_gptq ({exp_config.model_name}) ========")
        _res_file = os.path.join(exp_config.result_dir, f"loss_landscape_{_f}_gptq.pth")
        _reset_weights(
            materials.model,
            materials.layer_dict,
            os.path.join(exp_config.result_dir, f"weights_{_f}_gptq"),
        )
        _ = _measure_typical_loss_landscape(_res_file, exp_config, materials, overwrite=False)


def do_measure_typical_loss_landscape_perturbed(exp_config, materials):
    _reset_params(
        materials.model,
        materials.param_dict,
        os.path.join(exp_config.result_dir, "params"),
    )
    for _seed in PERTURB_SEEDS:
        for _snr in PERTURB_DBS:
            print(
                f"========Typical loss landscape measurement for perturbation rand seed {_seed} at SNR {_snr} ({exp_config.model_name}) ========"
            )
            _res_file = os.path.join(
                exp_config.result_dir,
                f"loss_landscape_perturbed_{int(_seed)}_{int(_snr)}.pth",
            )
            _reset_params(
                materials.model,
                materials.param_dict,
                os.path.join(exp_config.result_dir, "params"),
            )
            _perturb_params(
                materials.param_dict,
                seed=_seed,
                snr=_snr,
            )
            _ = _measure_typical_loss_landscape(_res_file, exp_config, materials)


def do_measure_interpolated_loss_landscape(exp_config, materials):
    print(f"========Loss landscape measurement for interpolation to comparison ({exp_config.model_name}) ========")

    _res_file = os.path.join(
        exp_config.result_dir, f"loss_landscape_interp_to_comparison.pth"
    )
    _reset_params(
        materials.model,
        materials.param_dict,
        os.path.join(exp_config.compare_against_result_dir, "params"),
    )
    _ = _measure_interpolated_metric_landscape(_res_file, exp_config, materials)

    for _f in exp_config.weight_format:
        print(
            f"========Loss landscape measurement for interpolation to {_f} ({exp_config.model_name}) ========"
        )
        _res_file = os.path.join(
            exp_config.result_dir, f"loss_landscape_interp_to_{_f}.pth"
        )
        _reset_weights(
            materials.model,
            materials.layer_dict,
            os.path.join(exp_config.result_dir, f"params"),
        )
        _apply_quantizers(exp_config, materials.layer_dict, _f, folding=True)
        _ = _measure_interpolated_metric_landscape(_res_file, exp_config, materials)

        print(
            f"========Loss landscape measurement for interpolation to {_f}_gptq ({exp_config.model_name}) ========"
        )
        _res_file = os.path.join(
            exp_config.result_dir, f"loss_landscape_interp_to_{_f}_gptq.pth"
        )
        _reset_weights(
            materials.model,
            materials.layer_dict,
            os.path.join(exp_config.result_dir, f"weights_{_f}_gptq"),
        )
        _ = _measure_interpolated_metric_landscape(_res_file, exp_config, materials)


def do_result_backup(exp_config, materials):
    _res_files = glob.glob(f"{exp_config.result_dir}/loss_landscape*.pth")
    for _rf in tqdm(_res_files, desc="Back up results"):
        shutil.copyfile(_rf, f"{_rf}.bak")
