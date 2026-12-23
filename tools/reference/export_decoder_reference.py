# export_decoder_reference.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Writes the tensors of a small torch decoder for test_decoder_reference.cpp.

Usage: python tools/reference/export_decoder_reference.py OUTPUT_DIR [--seed N]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Sequence
from functools import partial
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional

K_VOCABULARY = 32
K_WINDOW = 8
K_DIM = 16
K_HEADS = 2
K_BLOCKS = 2
K_HIDDEN = 4 * K_DIM
K_EPSILON = 1e-5
K_INIT_STD = 0.3
K_PROMPT = (1, 2, 3)
K_GENERATED = 12
K_BLOCK_WINDOW = (5, 9, 13, 2, 30, 7, 0, 21)
K_BATCH = 2
K_LEARNING_RATE = 0.5
K_WEIGHT_DECAY = 0.1
K_MAX_GRADIENT_NORM = 0.5
K_DECAYED = ("in_proj_weight", "out_proj.weight", "linear1.weight", "linear2.weight")
K_MINIMUM_MARGIN = 0.02
K_SEED_ATTEMPTS = 100
K_THREAD_COUNT = 2
K_MANIFEST_FORMAT_VERSION = 1


class ExportError(Exception):
    """Reports a reference that cannot be written as the test reads it."""


class Decoder(nn.Module):
    """Composes torch's embeddings and pre-norm encoder with a head tied to the token table."""

    def __init__(self) -> None:
        """Builds the parts; initialise() gives them their values."""
        super().__init__()
        self.token = nn.Embedding(K_VOCABULARY, K_DIM)
        self.position = nn.Embedding(K_WINDOW, K_DIM)
        layer = nn.TransformerEncoderLayer(
            K_DIM,
            K_HEADS,
            K_HIDDEN,
            dropout=0.0,
            activation=partial(functional.gelu, approximate="tanh"),
            layer_norm_eps=K_EPSILON,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            K_BLOCKS,
            norm=nn.LayerNorm(K_DIM, K_EPSILON),
            enable_nested_tensor=False,
        )

    def initialise(self, seed: int) -> None:
        """Draws every parameter from a normal distribution under the seed."""
        generator = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for parameter in self.parameters():
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * K_INIT_STD)

    def first_block(self, ids: torch.Tensor) -> torch.Tensor:
        """Returns the output of the first encoder layer over the ids [N, T]."""
        mask = nn.Transformer.generate_square_subsequent_mask(ids.shape[1])
        return self.encoder.layers[0](self._embed(ids), src_mask=mask)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """Returns the logits [N, T, V] of the ids [N, T]."""
        mask = nn.Transformer.generate_square_subsequent_mask(ids.shape[1])
        return self.encoder(self._embed(ids), mask=mask) @ self.token.weight.T

    def _embed(self, ids: torch.Tensor) -> torch.Tensor:
        """Returns the token rows plus the position rows of the ids."""
        return self.token(ids) + self.position(torch.arange(ids.shape[1]))


def generate(model: Decoder, prompt: Sequence[int], count: int) -> tuple[list[int], float]:
    """Continues the prompt greedily over its last window of ids.

    Returns:
        The tokens made and the smallest gap between the best and the second logit.
    """
    ids = list(prompt)
    margin = math.inf
    with torch.no_grad():
        for _ in range(count):
            logits = model(torch.tensor([ids[-K_WINDOW:]]))[0, -1]
            best = torch.topk(logits, 2).values
            margin = min(margin, float(best[0] - best[1]))
            ids.append(int(torch.argmax(logits)))
    return ids[len(prompt) :], margin


def seeded_decoder(first_seed: int) -> tuple[Decoder, int, list[int]]:
    """Returns the first decoder from first_seed whose greedy choices are all clear.

    Raises:
        ExportError: No seed of the attempts keeps every gap above K_MINIMUM_MARGIN.
    """
    for seed in range(first_seed, first_seed + K_SEED_ATTEMPTS):
        model = Decoder()
        model.initialise(seed)
        model.eval()
        tokens, margin = generate(model, K_PROMPT, K_GENERATED)
        if margin > K_MINIMUM_MARGIN:
            return model, seed, tokens
    raise ExportError(f"no seed from {first_seed} gives clear greedy choices")


def train_once(model: Decoder, inputs: torch.Tensor, targets: torch.Tensor) -> tuple[float, float]:
    """Applies one clipped, weight-decayed SGD update to the model.

    Returns:
        The loss before the update and the gradient norm before the clip.

    Raises:
        ExportError: The gradient is too small for the clip to act.
    """
    logits = model(inputs)
    loss = functional.cross_entropy(logits.reshape(-1, K_VOCABULARY), targets.reshape(-1))
    loss.backward()
    parameters = dict(model.named_parameters())
    norm = math.sqrt(sum(float(p.grad.double().pow(2).sum()) for p in parameters.values()))
    if norm <= K_MAX_GRADIENT_NORM:
        raise ExportError(f"the gradient norm {norm} is not above the clip")

    with torch.no_grad():
        for name, parameter in parameters.items():
            gradient = parameter.grad * (K_MAX_GRADIENT_NORM / norm)
            if name.endswith(K_DECAYED):
                gradient = gradient + K_WEIGHT_DECAY * parameter
            parameter -= K_LEARNING_RATE * gradient
    return loss.item(), norm


def rename_rules() -> list[dict[str, str]]:
    """Returns the prefix rules from torch's names to the records of the SushiAI model."""
    rules = [{"from": "token.", "to": "0."}, {"from": "position.", "to": "1."}]
    parts = (
        ("norm1.", "norm1."),
        ("self_attn.in_proj_", "attn.qkv."),
        ("self_attn.out_proj.", "attn.proj."),
        ("norm2.", "norm2."),
        ("linear1.", "ff.expand."),
        ("linear2.", "ff.project."),
    )
    for block in range(K_BLOCKS):
        for source, target in parts:
            rules.append(
                {"from": f"encoder.layers.{block}.{source}", "to": f"{block + 2}.{target}"},
            )
    rules.append({"from": "encoder.norm.", "to": f"{K_BLOCKS + 2}.norm."})
    return rules


def weights_of(model: Decoder) -> dict[str, torch.Tensor]:
    """Returns a contiguous copy of every tensor of the model's state."""
    return {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}


def export(output: Path, first_seed: int) -> None:
    """Writes the weights, the name maps, the reference tensors and the manifest into output."""
    model, seed, tokens = seeded_decoder(first_seed)
    output.mkdir(parents=True, exist_ok=True)
    weights = weights_of(model)
    block_window = torch.tensor([K_BLOCK_WINDOW])
    with torch.no_grad():
        block_output = model.first_block(block_window)

    generator = torch.Generator().manual_seed(seed + 1)
    shape = (K_BATCH, K_WINDOW)
    inputs = torch.randint(K_VOCABULARY, shape, generator=generator)
    targets = torch.randint(K_VOCABULARY, shape, generator=generator)
    loss, norm = train_once(model, inputs, targets)

    save_file(weights, output / "decoder.safetensors")
    save_file(weights_of(model), output / "updated.safetensors")
    reference = {
        "prompt": torch.tensor(K_PROMPT),
        "tokens": torch.tensor(tokens),
        "block_window": block_window,
        "block_output": block_output,
        "train_inputs": inputs,
        "train_targets": targets,
        "loss": torch.tensor([loss]),
    }
    save_file(
        {name: tensor.float().contiguous() for name, tensor in reference.items()},
        output / "reference.safetensors",
    )
    write_json(output / "name_map.json", {"rename": rename_rules()})
    dropped = [n for n in weights if n.startswith(("encoder.layers.1.", "encoder.norm."))]
    write_json(output / "block_name_map.json", {"rename": rename_rules(), "drop": dropped})

    files = sorted(p for p in output.iterdir() if p.name != "MANIFEST.json")
    write_json(
        output / "MANIFEST.json",
        {
            "format_version": K_MANIFEST_FORMAT_VERSION,
            "torch": torch.__version__,
            "seed": seed,
            "gradient_norm": norm,
            "files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        },
    )


def write_json(path: Path, value: object) -> None:
    """Writes the value as indented JSON with one final newline."""
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8", newline="\n")


def main(arguments: Sequence[str] | None = None) -> int:
    """Parses the command line and writes the reference; returns the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    options = parser.parse_args(arguments)
    torch.set_num_threads(K_THREAD_COUNT)
    torch.use_deterministic_algorithms(True)
    try:
        export(options.output, options.seed)
    except (ExportError, OSError) as error:
        print(f"export_decoder_reference: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
