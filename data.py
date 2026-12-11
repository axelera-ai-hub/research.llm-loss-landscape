import os
import tempfile
import torch
from typing import Optional
from datasets import load_dataset


class PennTreebank:
    def __init__(self, tokenizer) -> None:
        train_data = load_dataset(
            "ptb_text_only",
            "penn_treebank",
            split="train",
        )
        validation_data = load_dataset(
            "ptb_text_only",
            "penn_treebank",
            split="validation",
        )
        test_data = load_dataset(
            "ptb_text_only",
            "penn_treebank",
            split="test",
        )
        self.train = tokenizer(
            "\n\n".join(train_data["sentence"]),
            return_tensors="pt",
        )
        self.validation = tokenizer(
            "\n\n".join(validation_data["sentence"]),
            return_tensors="pt",
        )
        self.test = tokenizer(
            "\n\n".join(test_data["sentence"]),
            return_tensors="pt",
        )


class Wikitext2:
    def __init__(self, tokenizer) -> None:
        train_data = load_dataset(
            "wikitext",
            "wikitext-2-raw-v1",
            split="train",
        )
        validation_data = load_dataset(
            "wikitext",
            "wikitext-2-raw-v1",
            split="validation",
        )
        test_data = load_dataset(
            "wikitext",
            "wikitext-2-raw-v1",
            split="test",
        )
        self.train = tokenizer(
            "\n\n".join(train_data["text"]),
            return_tensors="pt",
        )
        self.validation = tokenizer(
            "\n\n".join(validation_data["text"]),
            return_tensors="pt",
        )
        self.test = tokenizer(
            "\n\n".join(test_data["text"]),
            return_tensors="pt",
        )


class Wikitext103:
    def __init__(self, tokenizer) -> None:
        train_data = load_dataset(
            "wikitext",
            "wikitext-103-raw-v1",
            split="train",
        )
        validation_data = load_dataset(
            "wikitext",
            "wikitext-103-raw-v1",
            split="validation",
        )
        test_data = load_dataset(
            "wikitext",
            "wikitext-103-raw-v1",
            split="test",
        )
        self.train = tokenizer(
            "\n\n".join(train_data["text"]),
            return_tensors="pt",
        )
        self.validation = tokenizer(
            "\n\n".join(validation_data["text"]),
            return_tensors="pt",
        )
        self.test = tokenizer(
            "\n\n".join(test_data["text"]),
            return_tensors="pt",
        )


class C4:
    def __init__(self, tokenizer) -> None:
        train_data = load_dataset(
            "allenai/c4",
            "en",
            split="train",
        )
        validation_data = load_dataset(
            "allenai/c4",
            "en",
            split="validation",
        )
        self.train = tokenizer(
            "\n\n".join(train_data["text"]),
            return_tensors="pt",
        )
        self.validation = tokenizer(
            "\n\n".join(validation_data["text"]),
            return_tensors="pt",
        )
        self.test = None


def get_data(
    tokenizer,
    model,
    dataset: str,
    split: str,
    seq_len: int = 8192,
    num_examples: Optional[int] = None,
    skip_examples: int = 0,
    result_dir: Optional[str] = None,
):
    if result_dir is None:
        result_dir = tempfile.gettempdir()
    fname = os.path.join(
        result_dir, f"{dataset}-{split}-{num_examples}-{skip_examples}-{seq_len}.pth"
    )
    if os.path.exists(fname):
        data = torch.load(fname)
    else:
        data = []
        if dataset == "ptb":
            encodings = eval(f"PennTreebank(tokenizer).{split}")
        elif dataset == "wikitext2":
            encodings = eval(f"Wikitext2(tokenizer).{split}")
        elif dataset == "wikitext103":
            encodings = eval(f"Wikitext103(tokenizer).{split}")
        else:
            raise (ValueError, f"unrecognized dataset {dataset}")

        max_seq_len = seq_len

        stride = max_seq_len
        seq_len = encodings.input_ids.size(1)
        if num_examples:
            seq_len = min((num_examples - 1) * stride + max_seq_len, seq_len)
        else:
            seq_len = (seq_len // stride) * stride
        prev_end_loc = skip_examples * stride
        for begin_loc in range(
            skip_examples * stride, skip_examples * stride + seq_len, stride
        ):
            end_loc = min(begin_loc + max_seq_len, skip_examples * stride + seq_len)
            trg_len = end_loc - prev_end_loc
            input_ids = encodings.input_ids[:, begin_loc:end_loc]
            target_ids = input_ids.clone()
            target_ids[:, :-trg_len] = -100
            if torch.cuda.is_available():
                if hasattr(model, "hf_device_map"):
                    min_device = min(model.hf_device_map.values())
                    input_ids = input_ids.to(f"cuda:{min_device}")
                    target_ids = target_ids.to(f"cuda:{min_device}")
                else:
                    input_ids = input_ids.cuda()
                    target_ids = target_ids.cuda()
            data.append(
                dict(
                    input_ids=input_ids,
                    labels=target_ids,
                )
            )
        torch.save(data, fname)
    return data
