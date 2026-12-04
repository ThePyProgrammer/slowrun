"""Build and train your own tiny GPT on synthetic data, with no downloads."""

import argparse
from dataclasses import replace
import json

import torch

from slowrun import build_gpt, recipes, specs as S
from slowrun.models.checkpoint import save_model
from slowrun.runtime import seed_everything
from slowrun.training import Trainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", default="tiny_baseline", help="A source-traced recipe name")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--context", type=int, default=32)
    parser.add_argument(
        "--squared-relu", action="store_true", help="Replace the recipe's MLP as an ablation"
    )
    parser.add_argument(
        "--checkpoint", help="Optional destination for architecture and model weights"
    )
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    torch.set_num_threads(2)
    seed_everything(42)
    recipe = recipes.get(args.recipe)
    spec = recipe.model_spec(
        width=args.width,
        depth=args.depth,
        heads=args.heads,
        context_length=args.context,
        vocab_size=128
    )
    if args.squared_relu:
        spec = replace(spec, block=replace(spec.block, mlp=S.SquaredReLU()))
    model = build_gpt(spec)
    training = recipe.training_spec(epochs=1)
    batches = []
    for _ in range(args.steps):
        sequence = torch.randint(spec.vocab_size, (2, spec.context_length + 1))
        batches.append((sequence[:, :-1], sequence[:, 1:]))

    result = Trainer(model, training).fit(batches)
    if args.checkpoint:
        save_model(
            args.checkpoint,
            model,
            metadata={
                "recipe": recipe.name,
                "source": recipe.source["commit"]
            }
        )
    print(
        json.dumps(
            dict(
                model=model.describe(), source=recipe.source["source_url"], history=result.history
            ),
            indent=2
        )
    )


if __name__ == "__main__":
    main()
