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
from transformers import GPT2Tokenizer
from einops import rearrange

from datasets import (
    SonnetsDataset,
)
from models.gpt2 import GPT2Model

from optimizer import AdamW

TQDM_DISABLE = False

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
from evaluation import test_sonnet


# Fix the random seed.
def seed_everything(seed=11711):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class SonnetGPT(nn.Module):
    """GPT-2 model for sonnet generation."""

    def __init__(self, args):
        super().__init__()
        self.gpt = GPT2Model.from_pretrained(
            model=args.model_size, d=args.d, l=args.l, num_heads=args.num_heads
        )

        self.tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        self.tokenizer.pad_token = self.tokenizer.eos_token

        if args.method in ("reft", "small_reft", "l0_reft"):
            self.reft_cfg = ReftCfg(args)
            self.gpt.setup_reft(self.reft_cfg)
            self.reft_cfg.fine_tune_reft_only(self.gpt)
        else:
            # full_ft or frozen: fine-tune or freeze all params.
            for param in self.gpt.parameters():
                param.requires_grad = args.method != "frozen"

    def forward(self, input_ids, attention_mask, prompt_length):
        """
        This is similar to the forward for ParaphraseGPT, but we now want to produce a logit for each token in our sequence;
        not just the last token! This will allow our model to learn the natural language distribution that composes sonnets,
        not just the distribution over next tokens for the last token!
        """
        ### YOUR CODE HERE
        outputs = self.gpt(
            input_ids=input_ids,
            attention_mask=attention_mask,
            prompt_length=prompt_length,
        )
        last_hidden_state = outputs["last_hidden_state"]
        return self.gpt.hidden_state_to_token(last_hidden_state)

    def get_device(self):
        for param in self.gpt.parameters():
            return param.device

    @torch.no_grad()
    def generate(self, encoding, temperature=0.7, top_p=0.9, max_length=128):
        """
        Generates an original sonnet using top-p sampling and softmax temperature.

        TODO: this is probably not ideal. You can look at hugging face's model.generate(...) function for inspiration.
        In particular, generating multiple sequences and choosing the best with beam search is one avenue. Top_k is another;
        there are many.
        """
        token_ids = encoding.to(self.get_device())
        attention_mask = torch.ones(token_ids.shape, dtype=torch.int64).to(
            self.get_device()
        )
        prompt_length = attention_mask.sum(-1)

        for _ in range(max_length):
            # Forward pass to get logits
            logits_sequence = self.forward(token_ids, attention_mask, prompt_length)
            logits_last_token = (
                logits_sequence[:, -1, :] / temperature
            )  # Apply temperature scaling

            # Convert logits to probabilities
            probs = torch.nn.functional.softmax(logits_last_token, dim=-1)

            # Top-p (nucleus) sampling
            sorted_probs, sorted_indices = torch.sort(probs, descending=True)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
            top_p_mask = cumulative_probs <= top_p
            top_p_mask[..., 1:] = top_p_mask[
                ..., :-1
            ].clone()  # Shift mask right for proper thresholding
            top_p_mask[..., 0] = True  # Always include the highest probability token
            filtered_probs = sorted_probs * top_p_mask  # Zero out unlikely tokens
            filtered_probs /= filtered_probs.sum(
                dim=-1, keepdim=True
            )  # Normalize probabilities

            # Sample from filtered distribution
            sampled_index = torch.multinomial(filtered_probs, 1)
            sampled_token = sorted_indices.gather(dim=-1, index=sampled_index)

            # Stop if end-of-sequence token is reached
            if sampled_token.item() == self.tokenizer.eos_token_id:
                break

            # Append sampled token
            token_ids = torch.cat([token_ids, sampled_token], dim=1)
            attention_mask = torch.cat(
                [
                    attention_mask,
                    torch.ones((1, 1), dtype=torch.int64).to(self.get_device()),
                ],
                dim=1,
            )

        generated_output = self.tokenizer.decode(token_ids[0].cpu().numpy().tolist())[
            3:
        ]
        return token_ids, generated_output


def checkpoint_path(args, epoch):
    return f"checkpoints/{args.file_root}-e{epoch}.pt"


def save_model(model, optimizer, args, filepath):
    if optimizer is not None:
        optim = optimizer.state_dict()
    else:
        optim = None
    save_info = {
        "model": model.state_dict(),
        "optim": optim,
        "args": args,
        "system_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.random.get_rng_state(),
    }

    torch.save(save_info, filepath)
    print(f"save the model to {filepath}")


def train(args):
    """Train GPT-2 for sonnet generation."""

    device = torch.device("cuda") if args.use_gpu else torch.device("cpu")
    # Create the data and its corresponding datasets and dataloader.
    sonnet_dataset = SonnetsDataset(args.sonnet_path)

    sonnet_dataloader = DataLoader(
        sonnet_dataset,
        shuffle=True,
        batch_size=args.batch_size,
        collate_fn=sonnet_dataset.collate_fn,
    )
    model = SonnetGPT(args)
    model = model.to(device)

    if args.method == "frozen":
        save_model(model, None, args, checkpoint_path(args, 0))
        args.epochs = 1
        return {}

    is_l0 = args.method == "l0_reft"
    if is_l0:
        parameters = model.reft_cfg.gate_optimizer_groups(
            model, args.lr, args.gate_lr_mult
        )
    else:
        parameters = model.parameters()
    optimizer = AdamW(parameters, lr=args.lr)

    metrics = {"train_loss": [], "wall_time": []}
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
            sonnet_dataloader, desc=f"train-{epoch}", disable=TQDM_DISABLE
        ):
            # Get the input and move it to the gpu (I do not recommend training this model on CPU).
            b_ids, b_mask = batch["token_ids"], batch["attention_mask"]
            prompt_length = batch["prompt_length"]
            b_ids = b_ids.to(device)
            b_mask = b_mask.to(device)
            prompt_length = prompt_length.to(device)

            # Compute the loss, gradients, and update the model's parameters.
            optimizer.zero_grad()
            logits = model(b_ids, b_mask, prompt_length)
            logits = rearrange(
                logits[:, :-1].contiguous(), "b t d -> (b t) d"
            )  # Ignore the last prediction in the sequence.
            labels = (
                b_ids[:, 1:].contiguous().flatten()
            )  # Ignore the first token to compose the labels.
            task_loss = F.cross_entropy(logits, labels, reduction="mean")
            loss = task_loss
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
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            num_batches += 1

        train_loss = train_loss / num_batches
        metrics["train_loss"].append(train_loss)
        metrics["wall_time"].append(time.time() - t0)

        if is_l0:
            metrics["task_loss"].append(epoch_task_loss / num_batches)
            metrics["l0_loss"].append(epoch_l0_loss / num_batches)
            layer_data = collect_layer_data(model)
            metrics["sparsity_frac"].append(get_sparsity_frac(layer_data))
            metrics["mean_gate_value"].append(get_mean_gate_value(layer_data))
            suffix = f"  [{log_sparsity(layer_data)}]"
        else:
            suffix = ""
        print(f"Epoch {epoch}: train loss :: {train_loss:.3f}.{suffix}")

        # TODO: consider a stopping condition to prevent overfitting on the small dataset of sonnets.
        save_model(model, optimizer, args, checkpoint_path(args, epoch))

    if is_l0:
        model.eval()
        layer_data = collect_layer_data(model)
        print_sparsity_report(layer_data)
        plot_gate_heatmap(
            layer_data, save_path=f"predictions/{args.tag}-gate_heatmap.png"
        )
        plot_intervention_scale(
            layer_data, save_path=f"predictions/{args.tag}-intervention_scale.png"
        )

    return metrics


@torch.no_grad()
def generate_submission_sonnets(args, held_out_path, out_path, hard_pruned=False):
    device = torch.device("cuda") if args.use_gpu else torch.device("cpu")
    saved = torch.load(checkpoint_path(args, args.epochs - 1), weights_only=False)

    model = SonnetGPT(saved["args"])
    model.load_state_dict(saved["model"])
    model = model.to(device)
    model.eval()

    # Create the held-out dataset: these only have the first 3 lines. Your job is to fill in the rest!
    held_out_sonnet_dataset = SonnetsDataset(held_out_path)

    generated_sonnets = []
    if hard_pruned:
        ctx = hard_gate_eval(model)
    else:
        ctx = contextlib.nullcontext()
    with ctx:
        for batch in held_out_sonnet_dataset:
            sonnet_id = batch[0]
            encoding = model.tokenizer(
                batch[1], return_tensors="pt", padding=False, truncation=True
            ).to(device)
            output = model.generate(
                encoding["input_ids"], temperature=args.temperature, top_p=args.top_p
            )[0][0]
            decoded_output = model.tokenizer.decode(output)
            full_sonnet = f"{decoded_output}\n\n"
            generated_sonnets.append((sonnet_id, full_sonnet))

    print(f"Saving to {out_path}")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w+") as f:
        f.write(f"--Generated Sonnets-- \n\n")
        for sonnet in generated_sonnets:
            f.write(f"\n{sonnet[0]}\n")
            f.write(sonnet[1])


def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--sonnet_path", type=str, default="data/sonnets.txt")
    parser.add_argument("--out_dir", type=str, default="predictions")

    parser.add_argument("--seed", type=int, default=11711)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--use_gpu", action="store_true")

    # Generation parameters.
    parser.add_argument(
        "--temperature", type=float, help="softmax temperature.", default=1.2
    )
    parser.add_argument(
        "--top_p",
        type=float,
        help="Cumulative probability distribution for nucleus sampling.",
        default=0.9,
    )

    parser.add_argument(
        "--batch_size", help="The training batch size.", type=int, default=8
    )
    parser.add_argument("--lr", type=float, help="learning rate", default=1e-5)
    parser.add_argument(
        "--model_size",
        type=str,
        help="The model size as specified on hugging face.",
        choices=["gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"],
        default="gpt2",
    )
    parser.add_argument(
        "--method",
        type=str,
        choices=METHODS,
        default="full_ft",
    )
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
        args.gate_lr_mult = 100
        args.l0_warmup_epochs = 4
        if args.l0_lambda is None:
            args.l0_lambda = 2.5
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
    args.file_root = f"{args.tag}-{args.epochs}-{args.lr}-sonnet"
    sonnet_dev_out = os.path.join(args.out_dir, f"{args.tag}-generated_sonnets_dev.txt")
    sonnet_test_out = os.path.join(args.out_dir, f"{args.tag}-generated_sonnets.txt")
    os.makedirs("checkpoints", exist_ok=True)

    seed_everything(args.seed)
    metrics = train(args)

    generate_submission_sonnets(args, "data/sonnets_held_out_dev.txt", sonnet_dev_out)
    chrf = test_sonnet(
        test_path=sonnet_dev_out, gold_path="./data/TRUE_sonnets_held_out_dev.txt"
    )
    print(f"ChrF: {chrf:.2f}")
    metrics["chrf"] = chrf

    generate_submission_sonnets(args, "data/sonnets_held_out.txt", sonnet_test_out)

    if args.method == "l0_reft":
        hard_pruned_dev_out = os.path.join(
            args.out_dir, f"{args.tag}-generated_sonnets_dev-hard-pruned.txt"
        )
        hard_pruned_test_out = os.path.join(
            args.out_dir, f"{args.tag}-generated_sonnets-hard-pruned.txt"
        )
        generate_submission_sonnets(
            args, "data/sonnets_held_out_dev.txt", hard_pruned_dev_out, hard_pruned=True
        )
        hard_chrf = test_sonnet(
            test_path=hard_pruned_dev_out,
            gold_path="./data/TRUE_sonnets_held_out_dev.txt",
        )
        print(f"Hard-pruned ChrF: {hard_chrf:.2f}")
        metrics["chrf_hard"] = hard_chrf
        generate_submission_sonnets(
            args, "data/sonnets_held_out.txt", hard_pruned_test_out, hard_pruned=True
        )

    os.makedirs("metrics", exist_ok=True)
    metrics_path = f"metrics/{args.file_root}.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to {metrics_path}")
