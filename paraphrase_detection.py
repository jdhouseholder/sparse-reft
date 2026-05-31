import argparse
import contextlib
import json
import os
import random
import shutil
import time
import torch

import numpy as np
import torch.nn.functional as F

from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets import (
    ParaphraseDetectionDataset,
    ParaphraseDetectionTestDataset,
    load_paraphrase_data,
)
from evaluation import model_eval_paraphrase, model_test_paraphrase
from models.gpt2 import GPT2Model

from optimizer import AdamW

from reft import ReftCfg, METHODS
from reft_analysis import (
    collect_layer_data,
    log_sparsity,
    print_sparsity_report,
    plot_gate_heatmap,
    plot_intervention_scale,
    hard_gate_eval,
    get_sparsity_frac,
    get_mean_gate_value,
)


# Fix the random seed.
def seed_everything(seed=11711):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class ParaphraseGPT(nn.Module):
    """Your GPT-2 Model designed for paraphrase detection."""

    def __init__(self, args):
        super().__init__()

        self.gpt = GPT2Model.from_pretrained(
            model=args.model_size, d=args.d, l=args.l, num_heads=args.num_heads
        )

        self.paraphrase_detection_head = nn.Linear(args.d, 2)

        if args.method in ("reft", "small_reft", "l0_reft"):
            self.reft_cfg = ReftCfg(args)
            self.gpt.setup_reft(self.reft_cfg)
            self.reft_cfg.fine_tune_reft_only(self.gpt)
            # re-enable the classification head.
            for p in self.paraphrase_detection_head.parameters():
                p.requires_grad = True
        elif args.method == "frozen":
            for param in self.gpt.parameters():
                param.requires_grad = False
            for param in self.paraphrase_detection_head.parameters():
                param.requires_grad = True
        elif args.method == "full_ft":
            for param in self.gpt.parameters():
                param.requires_grad = True
        else:
            raise ValueError(f"{args.method=}")

    def forward(self, input_ids, attention_mask, prompt_length):
        """
        TODO: Predict the label of the token using the paraphrase_detection_head Linear layer.

        We structure the input as:

          'Is "{s1}" a paraphrase of "{s2}"? Answer "yes" or "no": '

        So you want to find the prediction for the next token at the end of this sentence. Optimistically, it will be the
        token "yes" (byte pair encoding index of 8505) for examples that are paraphrases or "no" (byte pair encoding index
         of 3919) for examples that are not paraphrases.
        """

        "Takes a batch of sentences and produces embeddings for them."
        ### YOUR CODE HERE
        outputs = self.gpt(
            input_ids=input_ids,
            attention_mask=attention_mask,
            prompt_length=prompt_length,
        )
        last_token = outputs["last_token"]
        preds = self.paraphrase_detection_head(last_token)

        b, _ = preds.shape
        out = torch.zeros(b, self.gpt.config.vocab_size, device=preds.device)
        out[:, 3919] = preds[:, 0]
        out[:, 8505] = preds[:, 1]
        return out


def save_model(model, optimizer, args, filepath):
    save_info = {
        "model": model.state_dict(),
        "optim": optimizer.state_dict(),
        "args": args,
        "system_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.random.get_rng_state(),
    }

    torch.save(save_info, filepath)
    print(f"save the model to {filepath}")


def train(args):
    """Train GPT-2 for paraphrase detection on the Quora dataset."""

    device = torch.device("cuda") if args.use_gpu else torch.device("cpu")
    # Create the data and its corresponding datasets and dataloader.
    para_train_data = load_paraphrase_data(args.para_train)
    para_dev_data = load_paraphrase_data(args.para_dev)

    para_train_data = ParaphraseDetectionDataset(para_train_data, args)
    para_dev_data = ParaphraseDetectionDataset(para_dev_data, args)

    para_train_dataloader = DataLoader(
        para_train_data,
        shuffle=True,
        batch_size=args.batch_size,
        collate_fn=para_train_data.collate_fn,
        num_workers=4,
        pin_memory=True,
    )
    para_dev_dataloader = DataLoader(
        para_dev_data,
        shuffle=False,
        batch_size=args.batch_size,
        collate_fn=para_dev_data.collate_fn,
        num_workers=4,
        pin_memory=True,
    )
    model = ParaphraseGPT(args)
    model = model.to(device)

    is_l0 = args.method == "l0_reft"
    if is_l0:
        parameters = model.reft_cfg.gate_optimizer_groups(
            model, args.lr, args.gate_lr_mult
        )
    else:
        parameters = model.parameters()
    optimizer = AdamW(parameters, lr=args.lr, weight_decay=0.0)
    best_dev_acc = 0

    metrics = {"train_loss": [], "dev_acc": [], "dev_f1": [], "wall_time": []}
    if is_l0:
        metrics.update(
            {"task_loss": [], "l0_loss": [], "sparsity_frac": [], "mean_gate_value": []}
        )
    t0 = time.time()

    # Run for the specified number of epochs.
    for epoch in range(args.epochs):
        model.train()
        train_loss = 0
        epoch_task_loss = 0
        epoch_l0_loss = 0
        num_batches = 0
        for batch in tqdm(
            para_train_dataloader, desc=f"train-{epoch}", disable=args.disable_tqdm
        ):
            # Get the input and move it to the gpu (I do not recommend training this model on CPU).
            b_ids, b_mask, labels, prompt_length = (
                batch["token_ids"],
                batch["attention_mask"],
                batch["labels"].flatten(),
                batch["prompt_length"],
            )
            b_ids = b_ids.to(device)
            b_mask = b_mask.to(device)
            labels = labels.to(device)
            prompt_length = prompt_length.to(device)

            # Compute the loss, gradients, and update the model's parameters.
            optimizer.zero_grad()
            logits = model(b_ids, b_mask, prompt_length)
            task_loss = F.cross_entropy(logits, labels, reduction="mean")
            if is_l0:
                warmup_frac = min(
                    1.0,
                    max(
                        0.0,
                        (epoch - args.l0_warmup_epochs)
                        / max(1, args.epochs - 1 - args.l0_warmup_epochs),
                    ),
                )
                l0_lambda = args.l0_lambda * warmup_frac
                l0_loss = model.reft_cfg.l0_penalty_for_interventions(model, device)
                loss = task_loss + l0_lambda * l0_loss
                epoch_task_loss += task_loss.item()
                epoch_l0_loss += l0_loss.item()
            else:
                loss = task_loss
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            num_batches += 1

        train_loss = train_loss / num_batches

        dev_acc, dev_f1, *_ = model_eval_paraphrase(para_dev_dataloader, model, device)

        if dev_acc > best_dev_acc:
            best_dev_acc = dev_acc
            save_model(model, optimizer, args, args.filepath)

        # Log metrics.
        metrics["train_loss"].append(train_loss)
        metrics["dev_acc"].append(dev_acc)
        metrics["dev_f1"].append(dev_f1)
        metrics["wall_time"].append(time.time() - t0)

        if is_l0:
            metrics["task_loss"].append(epoch_task_loss / num_batches)
            metrics["l0_loss"].append(epoch_l0_loss / num_batches)
            layer_data = collect_layer_data(model)
            metrics["sparsity_frac"].append(get_sparsity_frac(layer_data))
            metrics["mean_gate_value"].append(get_mean_gate_value(layer_data))
            suffix = f"   [{log_sparsity(layer_data)}]"
        else:
            suffix = ""
        print(
            f"Epoch {epoch}: train loss :: {train_loss:.3f}, dev acc :: {dev_acc:.3f}{suffix}"
        )

    if is_l0:
        saved = torch.load(args.filepath, weights_only=False)
        model.load_state_dict(saved["model"])
        model.eval()

        layer_data = collect_layer_data(model)
        print_sparsity_report(layer_data)
        plot_gate_heatmap(
            layer_data, save_path=f"predictions/{args.tag}-gate_heatmap.png"
        )
        plot_intervention_scale(
            layer_data, save_path=f"predictions/{args.tag}-intervention_scale.png"
        )

        soft_acc, soft_f1, *_ = model_eval_paraphrase(
            para_dev_dataloader, model, device
        )
        with hard_gate_eval(model):
            hard_acc, hard_f1, *_ = model_eval_paraphrase(
                para_dev_dataloader, model, device
            )
        print(f"Soft gates  - dev acc: {soft_acc:.3f}  f1: {soft_f1:.3f}")
        print(f"Hard pruned - dev acc: {hard_acc:.3f}  f1: {hard_f1:.3f}")
        metrics["dev_acc_hard"] = hard_acc
        metrics["dev_f1_hard"] = hard_f1

    os.makedirs("metrics", exist_ok=True)
    metrics_path = f"metrics/{args.file_root}.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved: {metrics_path}")


@torch.no_grad()
def test(args, dev_out_path, test_out_path, hard_pruned=False):
    """Evaluate your model on the dev and test datasets; save the predictions to disk."""
    device = torch.device("cuda") if args.use_gpu else torch.device("cpu")
    saved = torch.load(args.filepath, weights_only=False)

    model = ParaphraseGPT(saved["args"])
    model.load_state_dict(saved["model"])
    model = model.to(device)
    model.eval()
    print(f"Loaded model to test from {args.filepath}")

    para_dev_data = load_paraphrase_data(args.para_dev)
    para_test_data = load_paraphrase_data(args.para_test, split="test")

    para_dev_data = ParaphraseDetectionDataset(para_dev_data, args)
    para_test_data = ParaphraseDetectionTestDataset(para_test_data, args)

    para_dev_dataloader = DataLoader(
        para_dev_data,
        shuffle=False,
        batch_size=args.batch_size,
        collate_fn=para_dev_data.collate_fn,
    )
    para_test_dataloader = DataLoader(
        para_test_data,
        shuffle=False,
        batch_size=args.batch_size,
        collate_fn=para_test_data.collate_fn,
    )

    if hard_pruned:
        ctx = hard_gate_eval(model)
    else:
        ctx = contextlib.nullcontext()
    with ctx:
        dev_para_acc, _, dev_para_y_pred, _, dev_para_sent_ids = model_eval_paraphrase(
            para_dev_dataloader, model, device
        )
        print(f"dev paraphrase acc :: {dev_para_acc:.3f}")
        test_para_y_pred, test_para_sent_ids = model_test_paraphrase(
            para_test_dataloader, model, device
        )

    os.makedirs(os.path.dirname(dev_out_path), exist_ok=True)
    with open(dev_out_path, "w+") as f:
        f.write(f"id \t Predicted_Is_Paraphrase \n")
        for p, s in zip(dev_para_sent_ids, dev_para_y_pred):
            f.write(f"{p}, {s} \n")

    os.makedirs(os.path.dirname(test_out_path), exist_ok=True)
    with open(test_out_path, "w+") as f:
        f.write(f"id \t Predicted_Is_Paraphrase \n")
        for p, s in zip(test_para_sent_ids, test_para_y_pred):
            f.write(f"{p}, {s} \n")


def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--para_train", type=str, default="data/quora-train.csv")
    parser.add_argument("--para_dev", type=str, default="data/quora-dev.csv")
    parser.add_argument("--para_test", type=str, default="data/quora-test-student.csv")
    parser.add_argument("--out_dir", type=str, default="predictions")

    parser.add_argument("--seed", type=int, default=11711)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--use_gpu", action="store_true")

    parser.add_argument(
        "--batch_size",
        help="sst: 64, cfimdb: 8 can fit a 12GB GPU",
        type=int,
        default=32,
    )
    parser.add_argument("--lr", type=float, help="learning rate", default=1e-5)
    parser.add_argument(
        "--model_size",
        type=str,
        help="The model size as specified on hugging face. DO NOT use the xl model.",
        choices=["gpt2", "gpt2-medium", "gpt2-large"],
        default="gpt2",
    )
    parser.add_argument(
        "--method",
        type=str,
        choices=METHODS,
        default="full_ft",
    )
    parser.add_argument("--disable_tqdm", action="store_true")
    parser.add_argument(
        "--l0_lambda",
        type=float,
        default=None,
        help="Override L0 lambda (for Pareto sweeps)",
    )
    parser.add_argument(
        "--rank", type=int, default=4, help="Rank of ReFT interventions"
    )

    args = parser.parse_args()
    return args


def add_arguments(args):
    """Add arguments that are deterministic on model size."""
    if args.model_size == "gpt2":
        args.d = 768
        args.l = 12
        args.num_heads = 12
    elif args.model_size == "gpt2-medium":
        args.d = 1024
        args.l = 24
        args.num_heads = 16
    elif args.model_size == "gpt2-large":
        args.d = 1280
        args.l = 36
        args.num_heads = 20
    else:
        raise Exception(f"{args.model_size} is not supported.")

    args.l0_warmup_epochs = 0

    if args.method in ("reft", "small_reft", "l0_reft"):
        args.lr = 1e-4
        args.gate_lr_mult = 10
        args.l0_warmup_epochs = 1
        # l0 lambda allows override
        if args.l0_lambda is None:
            args.l0_lambda = 0.3
    else:
        args.l0_lambda = 0.0

    return args


if __name__ == "__main__":
    args = get_args()
    args = add_arguments(args)

    if args.model_size == "gpt2":
        args.tag = f"{args.method}-s{args.seed}"
    else:
        args.tag = f"{args.model_size}-{args.method}-s{args.seed}"
    if args.method == "l0_reft":
        args.tag += f"-lam{args.l0_lambda}"
    args.file_root = f"{args.tag}-{args.epochs}-{args.lr}-paraphrase"
    args.filepath = f"checkpoints/{args.file_root}.pt"
    os.makedirs("checkpoints", exist_ok=True)
    para_dev_out = os.path.join(args.out_dir, f"{args.tag}-para-dev-output.csv")
    para_test_out = os.path.join(args.out_dir, f"{args.tag}-para-test-output.csv")

    seed_everything(args.seed)
    train(args)
    test(args, para_dev_out, para_test_out)

    if args.method == "l0_reft":
        hard_pruned_dev_out = os.path.join(
            args.out_dir, f"{args.tag}-para-dev-output-hard-pruned.csv"
        )
        hard_pruned_test_out = os.path.join(
            args.out_dir, f"{args.tag}-para-test-output-hard-pruned.csv"
        )
        test(args, hard_pruned_dev_out, hard_pruned_test_out, hard_pruned=True)

    if args.method == "full_ft":
        for src, dst in [
            (para_dev_out, "predictions/para-dev-output.txt"),
            (para_test_out, "predictions/para-test-output.csv"),
        ]:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy(src, dst)
            print(f"copied to {dst}")
