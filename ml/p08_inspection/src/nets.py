"""The networks of this project, all small enough to train on a laptop processor in seconds.

Nothing is downloaded: every weight is learned here, from the pictures the simulator draws.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def block(cin: int, cout: int, norm: bool = True, stride: int = 1, kernel: int = 3) -> nn.Sequential:
    """Convolution, optional batch normalisation, ReLU: the brick everything below is built from."""
    layers = [nn.Conv2d(cin, cout, kernel, stride, kernel // 2, bias=not norm)]
    if norm:
        layers.append(nn.BatchNorm2d(cout))
    layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class PlateNet(nn.Module):
    """A plain convolutional classifier: four convolution blocks, then one number per class.

    The picture is halved three times (64 -> 32 -> 16 -> 8), the channels grow (16 -> 32 -> 64 -> 64), and the 8 x 8
    map that is left is summarised by its mean and its maximum, because a defect is a small thing somewhere.
    """

    def __init__(self, classes: int = 4, width: int = 16, norm: bool = True, dropout: float = 0.2):
        super().__init__()
        w = width
        self.features = nn.Sequential(block(1, w, norm, stride=2, kernel=5), nn.MaxPool2d(2), block(w, 2 * w, norm), nn.MaxPool2d(2), block(2 * w, 4 * w, norm), block(4 * w, 4 * w, norm))
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(8 * w, classes)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        maps = self.features(x)
        return torch.cat([maps.mean(dim=(2, 3)), maps.amax(dim=(2, 3))], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.drop(self.embed(x)))


class Residual(nn.Module):
    """Two convolutions whose result is ADDED to their input: the layer only has to learn a correction."""

    def __init__(self, cin: int, cout: int, stride: int = 1):
        super().__init__()
        self.a = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn_a = nn.BatchNorm2d(cout)
        self.b = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn_b = nn.BatchNorm2d(cout)
        self.short = None if stride == 1 and cin == cout else nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.bn_b(self.b(F.relu(self.bn_a(self.a(x)))))
        return F.relu(out + (x if self.short is None else self.short(x)))


class MiniResNet(nn.Module):
    """A residual network in miniature (a stem and three residual stages), the idea of ResNet at a size that trains here."""

    def __init__(self, classes: int = 4, width: int = 16, dropout: float = 0.2):
        super().__init__()
        w = width
        self.features = nn.Sequential(block(1, w, True, stride=2, kernel=5), nn.MaxPool2d(2), Residual(w, w), Residual(w, 2 * w, 2), Residual(2 * w, 4 * w))
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(8 * w, classes)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        maps = self.features(x)
        return torch.cat([maps.mean(dim=(2, 3)), maps.amax(dim=(2, 3))], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.drop(self.embed(x)))


class UNet(nn.Module):
    """Segmentation: squeeze the picture to see context, expand it back to mark pixels, and pass detail across with skips."""

    def __init__(self, classes: int = 1, width: int = 8, skips: bool = True):
        super().__init__()
        w, self.skips = width, skips
        self.d1, self.d2, self.d3 = block(1, w), block(w, 2 * w), block(2 * w, 4 * w)
        self.up2 = nn.ConvTranspose2d(4 * w, 2 * w, 2, 2)
        self.u2 = block(4 * w if skips else 2 * w, 2 * w)
        self.up1 = nn.ConvTranspose2d(2 * w, w, 2, 2)
        self.u1 = block(2 * w if skips else w, w)
        self.out = nn.Conv2d(w, classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.d1(x)  # 64 x 64: fine detail
        b = self.d2(F.max_pool2d(a, 2))  # 32 x 32
        c = self.d3(F.max_pool2d(b, 2))  # 16 x 16: context
        up = self.up2(c)
        up = self.u2(torch.cat([up, b], 1) if self.skips else up)
        up = self.up1(up)
        up = self.u1(torch.cat([up, a], 1) if self.skips else up)
        return self.out(up)


class Detector(nn.Module):
    """A one-shot detector in the manner of YOLO: the picture is cut into an 8 x 8 grid and every cell answers
    'is the centre of a defect in me, where is its box, and what kind is it'. Channels: 1 objectness, 4 box, `kinds` classes."""

    GRID = 8

    def __init__(self, kinds: int = 3, width: int = 16):
        super().__init__()
        w = width
        self.features = nn.Sequential(block(1, w, stride=2, kernel=5), nn.MaxPool2d(2), block(w, 2 * w), nn.MaxPool2d(2), block(2 * w, 4 * w), block(4 * w, 4 * w), block(4 * w, 4 * w))
        self.head = nn.Conv2d(4 * w, 5 + kinds, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


class AutoEncoder(nn.Module):
    """Learns to redraw sound plates through a narrow middle; what it cannot redraw is suspicious."""

    def __init__(self, width: int = 16, code: int = 8):
        super().__init__()
        w = width
        self.enc = nn.Sequential(block(1, w, stride=2, kernel=5), block(w, 2 * w, stride=2), block(2 * w, 2 * w, stride=2), nn.Conv2d(2 * w, code, 1))  # 64 -> 8 x 8 x code
        self.dec = nn.Sequential(nn.ConvTranspose2d(code, 2 * w, 2, 2), nn.ReLU(True), block(2 * w, 2 * w), nn.ConvTranspose2d(2 * w, w, 2, 2), nn.ReLU(True), block(w, w), nn.ConvTranspose2d(w, w, 2, 2), nn.ReLU(True), nn.Conv2d(w, 1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dec(self.enc(x))


# ------------------------------------------------------------------------ three ways to draw new 32 x 32 patches
class VAE(nn.Module):
    """Variational autoencoder: every patch becomes a small cloud in a space of `latent` numbers; new patches are decoded from random points."""

    def __init__(self, latent: int = 16, width: int = 16):
        super().__init__()
        w, self.latent = width, latent
        self.enc = nn.Sequential(block(1, w, stride=2), block(w, 2 * w, stride=2), block(2 * w, 4 * w, stride=2), nn.Flatten())  # 32 -> 4 x 4
        self.mu, self.logvar = nn.Linear(4 * w * 16, latent), nn.Linear(4 * w * 16, latent)
        self.up = nn.Linear(latent, 4 * w * 16)
        self.dec = nn.Sequential(nn.ConvTranspose2d(4 * w, 2 * w, 2, 2), nn.ReLU(True), block(2 * w, 2 * w), nn.ConvTranspose2d(2 * w, w, 2, 2), nn.ReLU(True), block(w, w), nn.ConvTranspose2d(w, w, 2, 2), nn.ReLU(True), nn.Conv2d(w, 1, 3, 1, 1))
        self.w = w

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.dec(self.up(z).view(-1, 4 * self.w, 4, 4))

    def forward(self, x: torch.Tensor):
        h = self.enc(x)
        mu, logvar = self.mu(h), self.logvar(h)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)  # the reparameterisation trick: noise outside, so gradients can pass
        return self.decode(z), mu, logvar


class Generator(nn.Module):
    """GAN, the forger: turns random numbers into a patch. It enlarges with 'resize, then convolve', which avoids the checkerboard that transposed convolutions print."""

    def __init__(self, latent: int = 32, width: int = 16):
        super().__init__()
        w, self.latent, self.w = width, latent, width
        self.up = nn.Linear(latent, 4 * w * 16)
        grow = lambda cin, cout: nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(cin, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True))  # noqa: E731
        self.net = nn.Sequential(nn.BatchNorm2d(4 * w), nn.ReLU(True), grow(4 * w, 2 * w), grow(2 * w, w), grow(w, w), nn.Conv2d(w, 1, 3, 1, 1))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(self.up(z).view(-1, 4 * self.w, 4, 4))


class Critic(nn.Module):
    """GAN, the detective: says how real a patch looks. Also used alone as the small patch classifier of chapter 12."""

    def __init__(self, width: int = 16, out: int = 1):
        super().__init__()
        w = width
        self.net = nn.Sequential(nn.Conv2d(1, w, 4, 2, 1), nn.LeakyReLU(0.2, True), nn.Conv2d(w, 2 * w, 4, 2, 1), nn.LeakyReLU(0.2, True), nn.Conv2d(2 * w, 4 * w, 4, 2, 1), nn.LeakyReLU(0.2, True), nn.Flatten(), nn.Dropout(0.2),
                                 nn.Linear(4 * w * 16, out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Denoiser(nn.Module):
    """Diffusion: given a noisy patch and how noisy it is (the step t), guess the noise that was added."""

    def __init__(self, width: int = 12):
        super().__init__()
        w = width
        self.time = nn.Sequential(nn.Linear(32, 4 * w), nn.SiLU(), nn.Linear(4 * w, 4 * w))
        self.inp = nn.Conv2d(1, w, 3, 1, 1)  # 32 x 32
        self.down1 = nn.Conv2d(w, 2 * w, 3, 2, 1)  # 16 x 16
        self.down2 = nn.Conv2d(2 * w, 4 * w, 3, 2, 1)  # 8 x 8
        self.mid = nn.ModuleList([nn.Conv2d(4 * w, 4 * w, 3, 1, 1) for _ in range(2)])
        self.norms = nn.ModuleList([nn.GroupNorm(4, 4 * w) for _ in range(2)])
        self.up2 = nn.ConvTranspose2d(4 * w, 2 * w, 2, 2)
        self.merge2 = nn.Conv2d(4 * w, 2 * w, 3, 1, 1)
        self.up1 = nn.ConvTranspose2d(2 * w, w, 2, 2)
        self.out = nn.Sequential(nn.Conv2d(2 * w, w, 3, 1, 1), nn.SiLU(), nn.Conv2d(w, 1, 3, 1, 1))

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        freq = torch.exp(-math.log(1000.0) * torch.arange(16) / 16)
        angle = t.float()[:, None] * freq[None, :]
        emb = self.time(torch.cat([angle.sin(), angle.cos()], 1))[:, :, None, None]  # the step, as a vector added at the narrowest point
        a = F.silu(self.inp(x))
        b = F.silu(self.down1(a))
        h = F.silu(self.down2(b))
        for conv, norm in zip(self.mid, self.norms):
            h = h + F.silu(norm(conv(h + emb)))
        h = F.silu(self.merge2(torch.cat([self.up2(h), b], 1)))
        return self.out(torch.cat([self.up1(h), a], 1))


class GlyphNet(nn.Module):
    """Reads one printed character (a crop of 20 x 16 pixels) and says which of the symbols it is."""

    def __init__(self, symbols: int = 16, width: int = 16):
        super().__init__()
        w = width
        self.net = nn.Sequential(block(1, w), nn.MaxPool2d(2), block(w, 2 * w), nn.MaxPool2d(2), nn.Flatten(), nn.Dropout(0.2), nn.Linear(2 * w * 5 * 4, symbols))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def count(model: nn.Module) -> int:
    """Number of weights and biases that training adjusts."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build(kind, seed: int, **options) -> nn.Module:
    """Create a network with its starting weights drawn from a named seed, so that the same call always gives the same network."""
    torch.manual_seed(seed)
    return kind(**options)
