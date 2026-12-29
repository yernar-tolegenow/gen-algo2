"""Source DCGAN generator (CelebA, 64x64) and checkpoint loading."""
import torch
from torch import nn

NZ, NGF = 100, 64


def block(c_in, c_out, stride, padding):
    return [nn.ConvTranspose2d(c_in, c_out, 4, stride, padding, bias=False),
            nn.BatchNorm2d(c_out), nn.ReLU(True)]


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.main = nn.Sequential(
            *block(NZ, NGF * 8, 1, 0),       # 4x4
            *block(NGF * 8, NGF * 4, 2, 1),  # 8x8
            *block(NGF * 4, NGF * 2, 2, 1),  # 16x16
            *block(NGF * 2, NGF, 2, 1),      # 32x32
            nn.ConvTranspose2d(NGF, 3, 4, 2, 1, bias=False),  # 64x64
            nn.Tanh())

    def forward(self, z):
        return self.main(z)


def load_weights(model, path):
    """Copy checkpoint tensors by order, so layer names may differ."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    ckpt = ckpt.get("state_dict", ckpt)
    own = model.state_dict()
    for name, value in ckpt.items():
        print(f"  {name:40s} {tuple(value.shape)}")
    if len(own) != len(ckpt):
        raise ValueError(f"Expected {len(own)} tensors, checkpoint has {len(ckpt)}")
    for key, (name, value) in zip(own, ckpt.items()):
        if own[key].shape != value.shape:
            raise ValueError(f"Shape mismatch: {key} vs {name}")
        own[key] = value
    model.load_state_dict(own)
    return model
