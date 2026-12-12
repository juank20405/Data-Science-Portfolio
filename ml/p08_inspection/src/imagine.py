"""Networks that redraw or invent pictures: an autoencoder that flags what it cannot redraw, and three generators
(a variational autoencoder, a GAN and a diffusion model) that are asked for new examples of a rare defect.
All of them are miniatures trained here in seconds; none is a downloaded model.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

from . import nets


def centre(x: torch.Tensor) -> torch.Tensor:
    """Subtract from every picture its own mean grey, so that a dimmer lamp is not mistaken for a defect."""
    return x - x.mean(dim=(2, 3), keepdim=True)


# ------------------------------------------------------------------------------------------------ autoencoder
def fit_autoencoder(model: nets.AutoEncoder, x: torch.Tensor, epochs: int = 8, lr: float = 2e-3, batch: int = 64, seed: int = 0) -> dict:
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * int(np.ceil(len(x) / batch)))
    history, start = [], time.time()
    for _ in range(epochs):
        model.train()
        order, running = torch.randperm(len(x), generator=rng), 0.0
        for i in range(0, len(x), batch):
            xb = x[order[i : i + batch]]
            if torch.rand(1, generator=rng) < 0.5:
                xb = xb.flip(3)
            loss = F.mse_loss(model(xb), xb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            running += loss.item() * len(xb)
        history.append(running / len(x))
    return {"loss": history, "seconds": time.time() - start}


@torch.no_grad()
def redraw_error(model: nets.AutoEncoder, x: torch.Tensor, batch: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Per picture: the map of squared redraw error (lightly smoothed) and a single score, the mean of its 20 worst pixels."""
    model.eval()
    maps = torch.cat([F.avg_pool2d((model(x[i : i + batch]) - x[i : i + batch]) ** 2, 3, 1, 1) for i in range(0, len(x), batch)])[:, 0]
    score = maps.flatten(1).topk(20, dim=1).values.mean(1)
    return maps.numpy(), score.numpy()


# ------------------------------------------------------------------------------------------------------- VAE
def fit_vae(model: nets.VAE, x: torch.Tensor, steps: int = 900, lr: float = 2e-3, batch: int = 48, beta: float = 1.0, seed: int = 0) -> dict:
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history, start = [], time.time()
    model.train()
    for step in range(steps):
        xb = x[torch.randint(0, len(x), (batch,), generator=rng)]
        out, mu, logvar = model(xb)
        redraw = F.mse_loss(out, xb, reduction="sum") / batch  # how badly the patch is redrawn
        kl = -0.5 * (1 + logvar - mu**2 - logvar.exp()).sum() / batch  # how far each patch's cloud is from the standard bell: the price of a tidy space
        loss = redraw + beta * min(1.0, step / (0.3 * steps)) * kl
        opt.zero_grad()
        loss.backward()
        opt.step()
        history.append((redraw.item(), kl.item()))
    return {"loss": history, "seconds": time.time() - start}


@torch.no_grad()
def sample_vae(model: nets.VAE, n: int, seed: int = 0) -> torch.Tensor:
    model.eval()
    return model.decode(torch.randn(n, model.latent, generator=torch.Generator().manual_seed(seed)))


# ------------------------------------------------------------------------------------------------------- GAN
def _jiggle(x: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
    """The same random mirror and slide for a whole batch. Applied to real and forged patches alike before the detective sees them."""
    if torch.rand(1, generator=rng) < 0.5:
        x = x.flip(3)
    dy, dx = (int(v) for v in torch.randint(-4, 5, (2,), generator=rng))
    return torch.roll(x, (dy, dx), (2, 3))


def fit_gan(gen: nets.Generator, critic: nets.Critic, x: torch.Tensor, steps: int = 700, lr: float = 3e-4, batch: int = 48, seed: int = 0) -> dict:
    """The forger and the detective train in turns: one step for the detective (tell real from forged), one for the forger (fool it).

    With a hundred real patches the detective would simply learn them by heart and the forger would get no useful hint, so both
    real and forged patches are mirrored and slid at random before the detective sees them (differentiable augmentation).
    """
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    opt_g = torch.optim.Adam(gen.parameters(), lr=lr, betas=(0.5, 0.999))
    opt_c = torch.optim.Adam(critic.parameters(), lr=lr / 2, betas=(0.5, 0.999))
    history, start = [], time.time()
    gen.train(), critic.train()
    for _ in range(steps):
        real = x[torch.randint(0, len(x), (batch,), generator=rng)]
        fake = gen(torch.randn(batch, gen.latent, generator=rng))
        state = rng.get_state()
        seen_real = _jiggle(real, rng)
        rng.set_state(state)  # the forged batch gets exactly the same mirror and slide
        seen_fake = _jiggle(fake, rng)
        loss_c = F.binary_cross_entropy_with_logits(critic(seen_real), torch.full((batch, 1), 0.9)) + F.binary_cross_entropy_with_logits(critic(seen_fake.detach()), torch.zeros(batch, 1))
        opt_c.zero_grad()
        loss_c.backward()
        opt_c.step()
        loss_g = F.binary_cross_entropy_with_logits(critic(seen_fake), torch.ones(batch, 1))
        opt_g.zero_grad()
        loss_g.backward()
        opt_g.step()
        history.append((loss_c.item(), loss_g.item()))
    return {"loss": history, "seconds": time.time() - start}


@torch.no_grad()
def sample_gan(gen: nets.Generator, n: int, seed: int = 0) -> torch.Tensor:
    gen.eval()
    return gen(torch.randn(n, gen.latent, generator=torch.Generator().manual_seed(seed)))


# -------------------------------------------------------------------------------------------------- diffusion
def noise_schedule(steps: int = 100) -> dict:
    """How much noise is mixed in at each of the steps: a little at first, almost only noise at the end."""
    beta = torch.linspace(1e-4, 0.06, steps)
    alpha = 1 - beta
    kept = torch.cumprod(alpha, 0)  # share of the original picture's variance still there after t steps
    return {"beta": beta, "alpha": alpha, "kept": kept, "steps": steps}


def fit_diffusion(model: nets.Denoiser, x: torch.Tensor, schedule: dict, steps: int = 900, lr: float = 2e-3, batch: int = 48, seed: int = 0) -> dict:
    """Training is one sentence: add a known amount of noise to a real patch and ask the network which noise it was."""
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    history, start = [], time.time()
    model.train()
    for _ in range(steps):
        xb = x[torch.randint(0, len(x), (batch,), generator=rng)]
        if torch.rand(1, generator=rng) < 0.5:
            xb = xb.flip(3)
        t = torch.randint(0, schedule["steps"], (batch,), generator=rng)
        noise = torch.randn(xb.shape, generator=rng)
        kept = schedule["kept"][t][:, None, None, None]
        loss = F.mse_loss(model(kept.sqrt() * xb + (1 - kept).sqrt() * noise, t), noise)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        history.append(loss.item())
    return {"loss": history, "seconds": time.time() - start}


@torch.no_grad()
def sample_diffusion(model: nets.Denoiser, schedule: dict, n: int, seed: int = 0, keep: tuple[int, ...] = ()) -> tuple[torch.Tensor, dict]:
    """Start from pure noise and remove a little of it, step after step. `keep` lists steps whose intermediate pictures are returned too."""
    model.eval()
    rng = torch.Generator().manual_seed(seed)
    x, frames = torch.randn(n, 1, 32, 32, generator=rng), {}
    for t in range(schedule["steps"] - 1, -1, -1):
        guess = model(x, torch.full((n,), t))
        beta, alpha, kept = schedule["beta"][t], schedule["alpha"][t], schedule["kept"][t]
        x = (x - beta / (1 - kept).sqrt() * guess) / alpha.sqrt()
        if t > 0:
            x = x + beta.sqrt() * torch.randn(x.shape, generator=rng)
        if t in keep:
            frames[t] = x[:8].clone()
    return x, frames
