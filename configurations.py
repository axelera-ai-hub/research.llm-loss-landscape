import os
from types import SimpleNamespace
import numpy as np
import torch
from functools import partial

torch.load = partial(torch.load, weights_only=False)


RESULTS_DIR_ROOT = os.path.expanduser(os.environ.get("RESULTS_DIR_ROOT", "~/results"))

MANIFEST = {
    "google/gemma-3-270m": SimpleNamespace(
        compare_against="google/gemma-3-270m-it",
        batch_size=4,
        result_dir=os.path.join(RESULTS_DIR_ROOT, "gemma_3_270m"),
    ),
    "google/gemma-3-270m-it": SimpleNamespace(
        compare_against="google/gemma-3-270m",
        batch_size=4,
        result_dir=os.path.join(RESULTS_DIR_ROOT, "gemma_3_270m_it"),
    ),
    "google/gemma-3-1b-pt": SimpleNamespace(
        compare_against="google/gemma-3-1b-it",
        batch_size=4,
        result_dir=os.path.join(RESULTS_DIR_ROOT, "gemma_3_1b_pt"),
    ),
    "google/gemma-3-1b-it": SimpleNamespace(
        compare_against="google/gemma-3-1b-pt",
        batch_size=4,
        result_dir=os.path.join(RESULTS_DIR_ROOT, "gemma_3_1b_it"),
    ),
    "google/gemma-3-4b-pt": SimpleNamespace(
        compare_against="google/gemma-3-4b-it",
        batch_size=4,
        result_dir=os.path.join(RESULTS_DIR_ROOT, "gemma_3_4b_pt"),
    ),
    "google/gemma-3-4b-it": SimpleNamespace(
        compare_against="google/gemma-3-4b-pt",
        batch_size=4,
        result_dir=os.path.join(RESULTS_DIR_ROOT, "gemma_3_4b_it"),
    ),
    "google/gemma-3-12b-pt": SimpleNamespace(
        compare_against="google/gemma-3-12b-it",
        batch_size=4,
        result_dir=os.path.join(RESULTS_DIR_ROOT, "gemma_3_12b_pt"),
    ),
    "google/gemma-3-12b-it": SimpleNamespace(
        compare_against="google/gemma-3-12b-pt",
        batch_size=4,
        result_dir=os.path.join(RESULTS_DIR_ROOT, "gemma_3_12b_it"),
    ),
    "google/gemma-3-27b-pt": SimpleNamespace(
        compare_against="google/gemma-3-27b-it",
        batch_size=4,
        result_dir=os.path.join(RESULTS_DIR_ROOT, "gemma_3_27b_pt"),
    ),
    "google/gemma-3-27b-it": SimpleNamespace(
        compare_against="google/gemma-3-27b-pt",
        batch_size=4,
        result_dir=os.path.join(RESULTS_DIR_ROOT, "gemma_3_27b_it"),
    ),
    "google/gemma-4-E2B": SimpleNamespace(
        compare_against="google/gemma-4-E2B-it",
        batch_size=4,
        result_dir=os.path.join(RESULTS_DIR_ROOT, "gemma_4_E2B"),
    ),
    "google/gemma-4-E2B-it": SimpleNamespace(
        compare_against="google/gemma-4-E2B",
        batch_size=4,
        result_dir=os.path.join(RESULTS_DIR_ROOT, "gemma_4_E2B_it"),
    ),
    "google/gemma-4-E4B": SimpleNamespace(
        compare_against="google/gemma-4-E4B-it",
        batch_size=4,
        result_dir=os.path.join(RESULTS_DIR_ROOT, "gemma_4_E4B"),
    ),
    "google/gemma-4-E4B-it": SimpleNamespace(
        compare_against="google/gemma-4-E4B",
        batch_size=4,
        result_dir=os.path.join(RESULTS_DIR_ROOT, "gemma_4_E4B_it"),
    ),
    "meta-llama/Llama-3.2-1B": SimpleNamespace(
        compare_against="meta-llama/Llama-3.2-1B-Instruct",
        batch_size=4,
        result_dir=os.path.join(RESULTS_DIR_ROOT, "Llama_3_2_1B"),
    ),
    "meta-llama/Llama-3.2-1B-Instruct": SimpleNamespace(
        compare_against="meta-llama/Llama-3.2-1B",
        batch_size=4,
        result_dir=os.path.join(RESULTS_DIR_ROOT, "Llama_3_2_1B_Instruct"),
    ),
    "meta-llama/Llama-3.2-3B": SimpleNamespace(
        compare_against="meta-llama/Llama-3.2-3B-Instruct",
        batch_size=4,
        result_dir=os.path.join(RESULTS_DIR_ROOT, "Llama_3_2_3B"),
    ),
    "meta-llama/Llama-3.2-3B-Instruct": SimpleNamespace(
        compare_against="meta-llama/Llama-3.2-3B",
        batch_size=4,
        result_dir=os.path.join(RESULTS_DIR_ROOT, "Llama_3_2_3B_Instruct"),
    ),
}

TASKS = [
    "hellaswag",
    "mmlu",
    "winogrande",
    "gsm8k",
]

LOSS_TASK_CONFIG = SimpleNamespace(
    tasks=[
        "wikitext",
        "c4",
    ],
    limit=256,
)

# Prompts of the downstream tasks start with the BOS token.  The tokenizers of the Gemma 4
# instruction-tuned models define <bos> but do not add it when encoding (their chat template
# writes it), unlike those of their pretrained counterparts.  For the model families listed
# here, the tokenizer is made to add it while the downstream tasks are evaluated (see
# utils._prompt_bos).  Evaluation of the pretraining loss is not affected.
PROMPT_BOS_FAMILIES = ("google/gemma-4",)

WEIGHT_FORMAT = [
    "int8",
    "int4",
    "mxfp8_e4m3_32",
    "mxfp6_e3m2_32",
    "mxfp4_e2m1_32",
]

INPUT_FORMAT = []

CALIB_DATA_PARAMS = dict(
    calib_dataset="wikitext2",
    calib_num_data=128,
    calib_seq_len=8192,
    calib_skip_data=0,
)

GPTQ_PARAMS = dict(
    obc_percdamps=[1e-3, 1e-2, 1e-1, 1e0, 1e1, 1e2, 1e3, 1e4],
    obc_block_size=128,
    obc_accum_hess_on_cpu=False,  # set True only when GPU OOM during hessian accumulation
)

NUM_RAND_SAMP = 3

DP_SCALE = 1e3  # scaler on weight perturbation to avoid grad underflow

SNR_LOW, SNR_HIGH, SNR_DELTA = 0.0, 100.0, 4.0
DBS = np.arange(SNR_LOW, SNR_HIGH + SNR_DELTA, SNR_DELTA)

PERTURB_SEEDS = [42]
PERTURB_DBS = np.arange(SNR_LOW, SNR_HIGH + SNR_DELTA, 10.0)
PERTURB_SNR_THRESHOLD = 50.0

METRIC_MAP = {
    "wikitext": (
        "word_perplexity,none",
        "word_perplexity_stderr,none",
        "byte_perplexity,none",
        "byte_perplexity_stderr,none",
        "bits_per_byte,none",
        "bits_per_byte_stderr,none",
    ),
    "c4": (
        "word_perplexity,none",
        "word_perplexity_stderr,none",
        "byte_perplexity,none",
        "byte_perplexity_stderr,none",
        "bits_per_byte,none",
        "bits_per_byte_stderr,none",
    ),
    "hellaswag": (
        "acc,none",
        "acc_stderr,none",
        "acc_norm,none",
        "acc_norm_stderr,none",
    ),
    "mmlu": (
        "acc,none",
        "acc_stderr,none",
    ),
    "winogrande": (
        "acc,none",
        "acc_stderr,none",
    ),
    "gsm8k": (
        "exact_match,strict-match",
        "exact_match_stderr,strict-match",
        "exact_match,flexible-extract",
        "exact_match_stderr,flexible-extract",
    ),
}
