"""Step 1: sample the source checkpoint and record the AFHQ cat split."""
import argparse
import json
import urllib.request
from pathlib import Path

import torch
from torchvision.utils import save_image

from dcgan import NZ, Generator, load_weights

URL = "https://huggingface.co/arzumanabbasov/DCGAN_CELEBA/resolve/main/generator.pt"
SEED = 42


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--afhq", type=Path, required=True, help="Folder with train/ and val/")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    weights = args.out / "generator_celeba.pt"
    if not weights.exists():
        urllib.request.urlretrieve(URL, weights)
    model = load_weights(Generator(), weights).eval()

    z = torch.randn(64, NZ, 1, 1, generator=torch.Generator().manual_seed(SEED))
    with torch.inference_mode():
        images = model(z)
    save_image(images, args.out / "source_celeba_64.png", nrow=8,
               normalize=True, value_range=(-1, 1))

    split = {name: sorted(p.name for p in (args.afhq / name / "cat").iterdir())
             for name in ("train", "val")}
    (args.out / "split.json").write_text(json.dumps(split, indent=1))
    params = sum(p.numel() for p in model.parameters())
    print(f"Generator parameters: {params:,}")
    print({name: len(files) for name, files in split.items()})


if __name__ == "__main__":
    main()
