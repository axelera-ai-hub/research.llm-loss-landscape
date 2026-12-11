import math
import torch
import os
import time
from types import SimpleNamespace
from copy import deepcopy
from tqdm import tqdm
import numpy as np
from collections import namedtuple
import pyhessian as ph


LAMBS = np.linspace(0.0, 1.0, 16)[1:]
DP_SCALE = 1e3  # scaler on weight perturbation to avoid grad underflow
DBS = np.linspace(10.0, 70.0, 21)
NUM_RAND_SAMP = 3
BLEED_FACTOR = 1.05
SEGMENTS = [
    ("w", "q"),
    ("w", "q_gptq"),
]


Segment = namedtuple("Segment", ["norm_start", "norm_end", "dist", "w_dists", "losses"])

__ALL__ = [
    "g_inner_prod",
    "g_diff",
    "g_l2_dist",
    "g_l2_norm",
    "g_add",
    "g_scale",
    "g_interp",
    "g_normalize",
    "g_dimensionality",
    "g_rand_unit_like",
    "g_zeros_like",
    "g_orthnormal",
    "g_snr",
    "Hessian",
]


def _g_inner_prod(u, v):

    return sum(
        [
            torch.sum(_u * _v.to(_u.device)).item()
            for _u, _v in zip(u.values(), v.values())
        ]
    )

def g_inner_prod(u, v):
    _out = 0.0
    for _u, _v in zip(u.values(), v.values()):
        _out += torch.sum(_u * _v.to(_u.device)).item()
    return _out


def g_diff(u, v):
    return g_add(u, v, alpha=-1)


def g_l2_dist(u, v):
    uv_diff = g_diff(u, v)
    return math.sqrt(g_inner_prod(uv_diff, uv_diff))


def g_l2_norm(u):
    return math.sqrt(g_inner_prod(u, u))


def g_add(u, v, alpha=1):
    return {_n: _u + v[_n].to(_u.device) * alpha for _n, _u in u.items()}


def g_scale(u, a):
    return {_n: a * _u for _n, _u in u.items()}


def g_interp(u, v, lamb=0.0):
    return g_add(g_scale(u, lamb), g_scale(v, 1.0 - lamb))


def g_normalize(u):
    return g_scale(u, 1.0 / g_l2_norm(u))


def g_dimensionality(u):
    return sum((_u.numel() for _u in u.values()))


def g_rand_unit_like(u, seed=None):
    if seed is not None:
        torch.manual_seed(seed)
    v = {_n: torch.randn_like(_u) for _n, _u in u.items()}
    return g_normalize(v)


def g_zeros_like(u):
    return {_n: torch.zeros_like(_u) for _n, _u in u.items()}


def g_orthnormal(u, v_list):
    for v in v_list:
        u = g_add(u, v, alpha=-g_inner_prod(u, v))
    return g_normalize(u)


def g_snr(u, du):
    return math.log10(g_l2_norm(u) / (g_l2_norm(du) + 1e-12)) * 20.0


class Hessian:
    def __init__(
        self,
        model,
        layer_dict,
        dataset=None,
    ):
        self.model = model.eval()
        self.layer_dict = layer_dict
        if dataset is not None:
            self.update_dataset(dataset)

        self.weights = self.get_weights()
        self.grads = self.get_grads()

    def update_dataset(self, dataset):
        assert dataset is not None
        self.dataset = dataset

    def get_weights(self):
        return {
            _n: _m.weight
            for _n, _m in self.layer_dict.items()
            if _m.weight.requires_grad
        }

    def get_grads(self):
        return {
            _n: (0.0 if _m.weight.grad is None else _m.weight.grad + 0.0)
            for _n, _m in self.layer_dict.items()
            if _m.weight.requires_grad
        }

    def get_loss(self):
        from utils import _eval_nll

        taylor0 = _eval_nll(self.model, self.dataset).mean().item()
        return taylor0

    def hessvec_product(self, v):
        THv = g_zeros_like(self.weights)
        for data in tqdm(self.dataset, desc="Computing <v, Hv>/2"):
            self.model.zero_grad()
            out = self.model(**data)
            out.loss.backward(create_graph=True)
            _weights = self.get_weights()
            _grads = self.get_grads()
            self.model.zero_grad()
            Hv = torch.autograd.grad(
                _grads.values(),
                _weights.values(),
                grad_outputs=v.values(),
                only_inputs=True,
                retain_graph=False,
            )
            THv = g_add(THv, {_n: _v for _n, _v in zip(_weights.keys(), Hv)})
        Hv = g_scale(THv, 1.0 / len(self.dataset))
        taylor2 = g_inner_prod(v, Hv) * 0.5
        return taylor2, Hv

    def gradvec_product(self, v):
        self.model.zero_grad()
        for data in tqdm(self.dataset, desc="Computing <g,v>"):
            out = self.model(**data)
            out.loss.backward()
        _grads = self.get_grads()
        _grads = g_scale(_grads, 1.0 / len(self.dataset))
        taylor1 = g_inner_prod(_grads, v)
        return taylor1

    def eigenvalues(self, max_iter=100, tol=1e-3, top_n=1, seed=42):
        """
        compute the top_n eigenvalues using power iteration method
        max_iter: maximum iterations used to compute each single eigenvalue
        tol: the relative tolerance between two consecutive eigenvalue computations from power iteration
        top_n: top top_n eigenvalues will be computed
        """

        assert top_n >= 1

        eigenvalues = []
        eigenvectors = []

        computed_dim = 0

        torch.random.manual_seed(seed)
        while computed_dim < top_n:
            eigenvalue = None
            v = g_rand_unit_like(self.weights)

            for i in range(max_iter):
                v = g_orthnormal(v, eigenvectors)
                self.model.zero_grad()

                tmp_eigenvalue, Hv = self.hessvec_product(v)

                v = g_normalize(Hv)

                if eigenvalue == None:
                    eigenvalue = tmp_eigenvalue
                else:
                    if (
                        abs(eigenvalue - tmp_eigenvalue) / (abs(eigenvalue) + 1e-6)
                        < tol
                    ):
                        break
                    else:
                        eigenvalue = tmp_eigenvalue
            eigenvalues.append(eigenvalue)
            eigenvectors.append(v)
            computed_dim += 1

        return eigenvalues, eigenvectors

    def trace(self, max_iter=100, tol=1e-3, seed=42):
        """
        compute the trace of hessian using Hutchinson's method
        max_iter: maximum iterations used to compute trace
        tol: the relative tolerance
        """

        trace_vhv = []
        trace = 0.0

        torch.random.manual_seed(seed)
        for i in range(max_iter):
            self.model.zero_grad()
            v = g_rand_unit_like(self.weights)

            for v_i in v:
                v_i[v_i == 0] = -1

            _, Hv = self.hessvec_product(v)

            trace_vhv.append(g_inner_prod(Hv, v).cpu().item())
            if abs(np.mean(trace_vhv) - trace) / (trace + 1e-6) < tol:
                return trace_vhv
            else:
                trace = np.mean(trace_vhv)

        return trace_vhv

    def density(self, iter=100, n_v=1):
        """
        compute estimated eigenvalue density using stochastic lanczos algorithm (SLQ)
        iter: number of iterations used to compute trace
        n_v: number of SLQ runs
        """

        device = self.device
        eigen_list_full = []
        weight_list_full = []

        for k in range(n_v):
            v = [
                torch.randint_like(p, high=2, device=device)
                for p in self.weights.values()
            ]
            # generate Rademacher random variables
            for v_i in v:
                v_i[v_i == 0] = -1
            v = ph.normalization(v)

            # standard lanczos algorithm initlization
            v_list = [v]
            w_list = []
            alpha_list = []
            beta_list = []
            ############### Lanczos
            for i in range(iter):
                self.model.zero_grad()
                w_prime = [
                    torch.zeros(p.size()).to(device) for p in self.weights.values()
                ]
                if i == 0:
                    _, w_prime = self.hessvec_product(v)
                    alpha = ph.group_product(w_prime, v)
                    alpha_list.append(alpha.cpu().item())
                    w = ph.group_add(w_prime, v, alpha=-alpha)
                    w_list.append(w)
                else:
                    beta = torch.sqrt(ph.group_product(w, w))
                    beta_list.append(beta.cpu().item())
                    if beta_list[-1] != 0.0:
                        # We should re-orth it
                        v = ph.orthnormal(w, v_list)
                        v_list.append(v)
                    else:
                        # generate a new vector
                        w = [
                            torch.randn(p.size()).to(device)
                            for p in self.weights.values
                        ]
                        v = ph.orthnormal(w, v_list)
                        v_list.append(v)
                    _, w_prime = self.hessvec_product(v)
                    alpha = ph.group_product(w_prime, v)
                    alpha_list.append(alpha.cpu().item())
                    w_tmp = ph.group_add(w_prime, v, alpha=-alpha)
                    w = ph.group_add(w_tmp, v_list[-2], alpha=-beta)

            T = torch.zeros(iter, iter).to(device)
            for i in range(len(alpha_list)):
                T[i, i] = alpha_list[i]
                if i < len(alpha_list) - 1:
                    T[i + 1, i] = beta_list[i]
                    T[i, i + 1] = beta_list[i]
            a_, b_ = torch.eig(T, eigenvectors=True)

            eigen_list = a_[:, 0]
            weight_list = b_[0, :] ** 2
            eigen_list_full.append(list(eigen_list.cpu().numpy()))
            weight_list_full.append(list(weight_list.cpu().numpy()))

        return eigen_list_full, weight_list_full


def _update_weights(layer_dict, w):
    for _n, _w in w.items():
        layer_dict[_n].weight.data = _w


def analyze0(w, stuff, split):
    norm_w = g_l2_norm(w)
    _update_weights(stuff.layer_dict, w)
    from utils import _eval_nll

    loss = _eval_nll(stuff.model, eval(f"stuff.data_{split}")).mean().item()
    return norm_w, loss


def analyze1(w, u, stuff, LAMBS, split):
    norm_u = g_l2_norm(u)
    dist_w_u = g_l2_dist(w, u) * LAMBS
    losses = []
    for _lamb in LAMBS:
        _u = g_interp(u, w, _lamb)
        _update_weights(stuff.layer_dict, _u)
        from utils import _eval_nll

        losses.append(_eval_nll(stuff.model, eval(f"stuff.data_{split}")).mean().item())
    return norm_u, dist_w_u, losses


def analyze2(w, u, v, stuff, LAMBS, split):
    norm_u = g_l2_norm(u)
    norm_v = g_l2_norm(v)
    dist_u_v = g_l2_dist(u, v)
    losses, dist_w_uv = [], []
    for _lamb in LAMBS:
        _uv = g_interp(u, v, _lamb)
        dist_w_uv.append(g_l2_dist(_uv, w))
        _update_weights(stuff.layer_dict, _uv)
        from utils import _eval_nll

        losses.append(_eval_nll(stuff.model, eval(f"stuff.data_{split}")).mean().item())
    return norm_u, norm_v, dist_u_v, dist_w_uv, losses


def _get_weight_by_name(_wn, _f, result_dir, stuff, norm_max=1.0):
    if _wn == "w":
        return {
            _n: torch.load(os.path.join(result_dir, "weight_float", f"W_{_n}.pth"))
            for _n in stuff.layer_dict.keys()
        }
    elif _wn == "q":
        _w = _get_weight_by_name("w", _f, result_dir, stuff)
        return {
            _n: torch.load(os.path.join(result_dir, f"quantizers_{_f}.pth"))[0][_n](_v)
            for _n, _v in _w.items()
        }
    elif _wn == "q_gptq":
        return {
            _n: torch.load(
                os.path.join(result_dir, f"weights_{_f}_{_wn[2:]}", f"Q_{_n}.pth")
            )[0]
            for _n in stuff.layer_dict.keys()
        }
    elif _wn == "rand":
        _w = _get_weight_by_name("w", _f, result_dir, stuff)
        _dw = g_scale(g_rand_unit_like(_w, seed=_f), norm_max * BLEED_FACTOR)
        return g_add(_w, _dw)
    else:
        raise RuntimeError(f"unrecognized weight name {_wn}")


def run_segment(wn_a, wn_b, _f, stuff, result_dir, split, norm_max=1.0):
    if wn_a == "w":
        u = w = _get_weight_by_name("w", _f, result_dir, stuff, norm_max)
        v = _get_weight_by_name(wn_b, _f, result_dir, stuff, norm_max)
        dist_u_v = g_l2_dist(u, v)
        norm_u = norm_w = g_l2_norm(w)
        norm_v, dist_w_v, losses = analyze1(u, v, stuff, LAMBS, split)
        _out = {
            (wn_a, wn_b): Segment(
                norm_u,
                norm_v,
                dist_u_v,
                np.array(dist_w_v),
                np.array(losses),
            ),
        }
    else:
        w = _get_weight_by_name("w", _f, result_dir, stuff, norm_max)
        u = _get_weight_by_name(wn_a, _f, result_dir, stuff, norm_max)
        v = _get_weight_by_name(wn_b, _f, result_dir, stuff, norm_max)
        norm_u, norm_v, dist_u_v, dist_w_uv, losses = analyze2(
            w, u, v, stuff, LAMBS, split
        )
        _out = {
            (wn_a, wn_b): Segment(
                norm_u,
                norm_v,
                dist_u_v,
                np.array(dist_w_uv),
                np.array(losses),
            ),
        }
    print(f"Done with ({wn_a}, {wn_b}) for {_f}!")
    return _out


def _get_norm_max(res_dict):
    seg_dicts = [_v for _v in res_dict.values()]
    return max(
        [
            max([_v.w_dists.max() for _k, _v in _seg_dict.items()])
            for _seg_dict in seg_dicts
        ]
    )


def _check_if_completed(res_dict, exp_config):
    completed = True
    for _f in exp_config.weight_format:
        completed = completed and (_f in res_dict)
        if completed:
            for wn_a, wn_b in SEGMENTS:
                completed = completed and (wn_a, wn_b) in res_dict[_f]
    completed = completed and "rand" in res_dict
    if completed:
        for _s in range(NUM_RAND_SAMP):
            completed = completed and (_s in res_dict["rand"])
    return completed


def _run_analysis(model_name, result_dir, split="train", half=True):
    fname_ll = os.path.join(result_dir, f"ll_results_{split}.pth")
    res_dict = torch.load(fname_ll) if os.path.exists(fname_ll) else {}
    exp_config = torch.load(os.path.join(result_dir, "exp_config.pth"))
    if not _check_if_completed(res_dict, exp_config):
        from utils import do_preparation

        stuff = do_preparation(exp_config)
        if half:
            stuff.model = stuff.model.half()
        for _f in exp_config.weight_format:
            if not _f in res_dict.keys():
                res_dict[_f] = {}
            for wn_a, wn_b in SEGMENTS:
                if not (wn_a, wn_b) in res_dict[_f].keys():
                    res_dict[_f].update(
                        run_segment(wn_a, wn_b, _f, stuff, result_dir, split)
                    )
                    torch.save(res_dict, fname_ll)

        norm_max = _get_norm_max(res_dict)
        res_dict["norm_max"] = norm_max
        if not "rand" in res_dict.keys():
            res_dict["rand"] = {}
            for _s in range(NUM_RAND_SAMP):
                if not _s in res_dict["rand"]:
                    res_dict["rand"][_s] = run_segment(
                        "w", f"rand", _s, stuff, result_dir, split, norm_max
                    )
                    torch.save(res_dict, fname_ll)
    return res_dict


def run_analysis(model_name, result_dir, split="train", half=True):
    fname_ll = os.path.join(result_dir, f"ll_results_{split}.pth")
    res_dict = torch.load(fname_ll) if os.path.exists(fname_ll) else {}
    exp_config = torch.load(os.path.join(result_dir, "exp_config.pth"))
    if True:  # not _check_if_completed(res_dict, exp_config):
        from utils import do_preparation

        stuff = do_preparation(exp_config)
        hess = Hessian(
            model=stuff.model,
            layer_dict=stuff.layer_dict,
            dataset=eval(f"stuff.data_{split}"),
        )

        norm_w, t0 = None, None
        for _f in exp_config.weight_format:
            if not _f in res_dict.keys():
                res_dict[_f] = {}
            for wn_a, wn_b in SEGMENTS:
                assert wn_a == "w"
                if not (wn_a, wn_b) in res_dict[_f].keys():
                    _w = _get_weight_by_name(wn_a, _f, result_dir, stuff)
                    _q = _get_weight_by_name(wn_b, _f, result_dir, stuff)
                    _dw = g_diff(_q, _w)
                    norm_w = g_l2_norm(_w) if norm_w is None else norm_w
                    norm_dw = g_l2_norm(_dw)
                    sqnr = math.log10(norm_w / (norm_dw + 1e-9)) * 20.0
                    t0 = hess.get_loss() if t0 is None else t0
                    t1 = hess.gradvec_product(_dw)
                    t2, Hdw = hess.hessvec_product(_dw)

        if half:
            stuff.model = stuff.model.half()

        if not "model" in res_dict.keys():
            norm_w, loss = analyze0(hess.get_weights(), stuff, split)
            res_dict["model"] = dict(
                norm_w=norm_w,
                loss=loss,
            )
            torch.save(res_dict, fname_ll)

        for _f in exp_config.weight_format:
            if not _f in res_dict.keys():
                res_dict[_f] = {}

            # for wn_a, wn_b in SEGMENTS:
            #     if not (wn_a, wn_b) in res_dict[_f].keys():
            #         res_dict[_f].update(
            #             run_segment(wn_a, wn_b, _f, stuff, result_dir, split)
            #         )
            #         torch.save(res_dict, fname_ll)

        norm_max = _get_norm_max(res_dict)
        res_dict["norm_max"] = norm_max
        if not "rand" in res_dict.keys():
            res_dict["rand"] = {}
            for _s in range(NUM_RAND_SAMP):
                if not _s in res_dict["rand"]:
                    res_dict["rand"][_s] = run_segment(
                        "w", f"rand", _s, stuff, result_dir, split, norm_max
                    )
                    torch.save(res_dict, fname_ll)
    return res_dict


def measure_loss_landscape(model_name, data_split):
    from mlresearch.quant_loss_landscape._experiment import MANIFEST

    result_dir = MANIFEST[model_name]
    exp_config = torch.load(os.path.join(result_dir, "exp_config.pth"))
    results = torch.load(os.path.join(result_dir, "loss_landscape.pth"))
    from utils import do_preparation

    stuff = do_preparation(exp_config)
    dataset = eval(f"stuff.data_{data_split}")
    _w = {_n: deepcopy(_m.weight.data) for _n, _m in stuff.layer_dict.items()}
    norm_w = g_l2_norm(_w)

    if hasattr(results["common"][data_split], "losses_rand"):
        _losses = results["common"][data_split].losses_rand
    else:
        results["common"][data_split].losses_rand = _losses = {}

    for _s in range(NUM_RAND_SAMP):
        print(f"--------Computing for rand seed {_s}--------")
        tik = time.time()
        if not _s in _losses:
            _dw = g_rand_unit_like(_w, seed=_s)
            _losses[_s] = []
            for _db in DBS:
                _lamb = _db_to_lamb(_db)
                for _n, _m in stuff.layer_dict.items():
                    _m.weight.data = _w[_n] + _dw[_n] * _lamb * norm_w
                from utils import _eval_nll

                _losses[_s].append(
                    _eval_nll(stuff.model, dataset, half=True).mean().item()
                )
            _losses[_s] = np.array(_losses[_s])
        print("Time taken: ", time.time() - tik)

    results = torch.load(os.path.join(result_dir, "loss_landscape.pth"))
    results["common"][data_split].norm_w = norm_w
    results["common"][data_split].sqnrs_rand = DBS
    results["common"][data_split].losses_rand = _losses
    torch.save(results, os.path.join(result_dir, "loss_landscape.pth"))


def measure_segments(model_name, data_split, formats):
    from mlresearch.quant_loss_landscape._experiment import MANIFEST

    result_dir = MANIFEST[model_name]
    exp_config = torch.load(os.path.join(result_dir, "exp_config.pth"))
    results = torch.load(os.path.join(result_dir, "loss_landscape.pth"))
    from utils import do_preparation

    stuff = do_preparation(exp_config)
    _w = {_n: _m.weight.detach().clone() for _n, _m in stuff.layer_dict.items()}
    for _f in formats:
        for _meth in ("rtn", "gptq"):
            if True:  # not "segment" in results[(_f, data_split)][_meth]:
                from utils import _get_quant_error

                _dw = _get_quant_error(exp_config, _w, _f, _meth)
                _norm_dw = results[(_f, data_split)][_meth]["norm_dw"]
                _norm_w = results[(_f, data_split)][_meth]["norm_w"]
                # _sqnr = math.log10(_norm_w / (_norm_dw + 1e-12)) * 20.0
                _losses = []
                for _sqnr in DBS:
                    _lamb = _db_to_lamb(_sqnr)
                    for _n, _m in stuff.layer_dict.items():
                        _m.weight.data = _w[_n] + _dw[_n] * _lamb * _norm_w / _norm_dw
                    from utils import _eval_nll

                    _losses.append(
                        _eval_nll(
                            stuff.model, eval(f"stuff.data_{data_split}"), half=True
                        )
                        .mean()
                        .item()
                    )
                results[(_f, data_split)][_meth].update(
                    {
                        "segment": {
                            "sqnr": DBS,
                            "losses": _losses,
                        }
                    }
                )
                torch.save(results, os.path.join(result_dir, "loss_landscape.pth"))
            print(f"Done with {_f}, {_meth}")


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True)
    args = parser.parse_args()

    for _split in ("valid",):
        measure_segments(
            args.model_name,
            _split,
            ["mxint2_128", "mxint3_128", "mxint4_128", "mxint6_128"],
        )
