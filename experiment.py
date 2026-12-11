import os
from types import SimpleNamespace
import configurations as cfg
from utils import *


def run(exp_config):
    exp_config = do_planning(exp_config)
    exp_handle = do_preparation(exp_config)

    do_weight_calibration(exp_config, exp_handle)
    do_gptq(exp_config, exp_handle)

    do_measure_interpolated_loss_landscape(exp_config, exp_handle)
    do_measure_typical_loss_landscape_perturbed(exp_config, exp_handle)
    do_measure_typical_loss_landscape(exp_config, exp_handle)


def backup_results(exp_config, exp_handle):
    do_result_backup(exp_config, exp_handle)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--workers_per_gpu", type=int, default=4)
    parser.add_argument("--obc_accum_hess_on_cpu", type=bool, default=False)

    args = parser.parse_args()

    cfg.GPTQ_PARAMS["obc_accum_hess_on_cpu"] = args.obc_accum_hess_on_cpu

    exp_config = SimpleNamespace(
        model_name=args.model_name,
        compare_against_model_name=cfg.MANIFEST[args.model_name].compare_against,
        result_dir=cfg.MANIFEST[args.model_name].result_dir,
        compare_against_result_dir=cfg.MANIFEST[
            cfg.MANIFEST[args.model_name].compare_against
        ].result_dir,
        batch_size=cfg.MANIFEST[args.model_name].batch_size,
        workers_per_gpu=args.workers_per_gpu,
        tasks=cfg.TASKS,
        loss_task_config=cfg.LOSS_TASK_CONFIG,
        weight_format=cfg.WEIGHT_FORMAT,
        input_format=cfg.INPUT_FORMAT,
        **cfg.CALIB_DATA_PARAMS,
        **cfg.GPTQ_PARAMS,
    )

    run(exp_config)
