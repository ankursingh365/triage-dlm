"""
TraceDet, reimplemented from the paper - no code was released.
===============================================================

Chang, Yu, Wang, Chen, Yu, Torr, Gu. "TraceDet: Hallucination Detection from
the Decoding Trace of Diffusion Large Language Models." ICLR 2026,
arXiv 2510.01274.

    from src import tracedet
    scores = tracedet.fit_predict(A_train, y_train, A_test, seed=1)

A is the "token-wise entropy trace": for every question, the (steps x
positions) matrix `Trajectory.entropy` - one Shannon entropy per generated
position per denoising step. y is 1 for a hallucinated (wrong) answer.

What the paper specifies (quoted from v1)
-----------------------------------------
  trace       "the token-wise entropy trace derived from P_theta" - a
              fixed-size T x D matrix; D = the generated positions (64 here),
              padding included, as at step 20
  extractor   the trace, "concatenated ... with sinusoidal time embeddings",
              through a Transformer encoder -> emb; the mask logit of step t
              is "Linear(attn(emb, A))" with emb as the query; "a temporal
              binary mask M in {0, 1}^T is then sampled" with the Gumbel-
              Softmax trick; A_sub = M (.) A
  predictor   "Aggregate temporally: A'_sub = Mean(A_sub)" over steps, then
              "ReLU-MLP(A'_sub)" -> hallucination probability
  loss        L = L_cls + beta * L_ext, L_ext the KL divergence between each
              step's Bernoulli(p_t) and a Bernoulli(tau) prior
  ablation    "TraceDet w/o Masking" removes the extraction and its loss:
              A_sub = A
  grid        lr 1e-5..1e-3, batch {8, 64}, dropout 0..0.4, layers {2, 3, 4},
              beta 0..2, tau 0.1..0.4; best tau 0.2-0.3, beta 0.8-1.6

What the paper leaves open, fixed here BEFORE any result
--------------------------------------------------------
  hyperparameters  tau 0.25 and beta 1.2 (centres of the reported best
                   ranges); layers 2, dropout 0.1, lr 1e-3, batch 8 (grid
                   values). No search: a search on 200 training questions
                   selects on noise, and TraceDet reports none of its winners.
  sizes            d_model 32, 4 heads, feed-forward 64, time embedding 16,
                   MLP hidden 64 - small, because 200 training questions
                   cannot support more, and because a CPU fit must take
                   seconds, not minutes
  cross-attention  query = emb; key = value = a linear projection of A
  L_ext            averaged over steps. Eq. 6 is written as a sum; with beta
                   in [0, 2] only a per-step mean keeps it commensurate with
                   the classification loss - the same form as GSAT's
                   Bernoulli-prior KL (Miao et al., ICML 2022)
  Gumbel           binary concrete, temperature 0.5, straight-through: the
                   forward pass uses the binary mask, the gradient the soft one
  inference        the EXPECTED mask p_t. A sampled test mask would make every
                   score random; a thresholded one can switch every step off
  training         Adam, no weight decay, plain BCE. 20% of the training
                   rows (stratified by label) are held out for early
                   stopping on their BCE - the paper selects "on validation
                   performance" - at most 100 epochs, patience 15, the best
                   epoch's weights restored. The output bias starts at the
                   training base rate's log-odds (prior-probability
                   initialisation, Lin et al., ICCV 2017).
                   (Amended before any real-data run. The first choice - 60
                   epochs at batch 64, no early stopping, i.e. 240 Adam steps
                   - left the model under-trained in a synthetic end-to-end
                   test: its TRAINING AUROC stayed below a logistic
                   regression's test AUROC, and early-training rankings were
                   inverted, giving test AUROCs below 50. The inversion is
                   an optimisation artefact of class imbalance - the first
                   gradient steps push the weights along minus the mean
                   input - and the prior-probability initialisation removes
                   it.)
  w/o Masking      the same predictor on Mean(A) - the literal reading of
                   "A_sub = A". The paper also calls this variant "a
                   transformer detector"; the algorithm has no transformer in
                   the predictor, so none is added.

Every choice above is a reason a reimplementation can differ from the
original. Step 21b therefore reports it only next to TraceDet's own published
numbers, under TraceDet's own 200 / 200 protocol.
"""

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class Config:
    tau: float = 0.25
    beta: float = 1.2
    layers: int = 2
    dropout: float = 0.1
    lr: float = 1e-3
    batch: int = 8
    max_epochs: int = 100
    patience: int = 15
    val_frac: float = 0.2
    d_model: int = 32
    heads: int = 4
    d_ff: int = 64
    time_dim: int = 16
    mlp_hidden: int = 64
    gumbel_temp: float = 0.5


DEFAULT = Config()


def sinusoidal(steps: int, dim: int) -> np.ndarray:
    """Transformer sinusoidal position encoding (Vaswani et al., 2017), one
    row per denoising step."""
    pos = np.arange(steps, dtype=np.float64)[:, None]
    i = np.arange(dim // 2, dtype=np.float64)[None, :]
    angle = pos / np.power(10000.0, 2 * i / dim)
    out = np.zeros((steps, dim))
    out[:, 0::2] = np.sin(angle)
    out[:, 1::2] = np.cos(angle)
    return out.astype(np.float32)


class TraceDet(nn.Module):
    """Extractor g (transformer + cross-attention -> per-step mask) and
    predictor f (temporal mean of the masked trace -> ReLU-MLP)."""

    def __init__(self, n_steps: int, n_positions: int, cfg: Config = DEFAULT,
                 masking: bool = True):
        super().__init__()
        self.cfg = cfg
        self.masking = masking
        if masking:
            self.register_buffer("time", torch.from_numpy(
                sinusoidal(n_steps, cfg.time_dim)))
            self.inp = nn.Linear(n_positions + cfg.time_dim, cfg.d_model)
            layer = nn.TransformerEncoderLayer(
                cfg.d_model, cfg.heads, cfg.d_ff, cfg.dropout, batch_first=True)
            self.encoder = nn.TransformerEncoder(layer, cfg.layers,
                                                 enable_nested_tensor=False)
            self.kv = nn.Linear(n_positions, cfg.d_model)
            self.cross = nn.MultiheadAttention(cfg.d_model, cfg.heads,
                                               dropout=cfg.dropout, batch_first=True)
            self.mask_head = nn.Linear(cfg.d_model, 1)
        self.predictor = nn.Sequential(
            nn.Linear(n_positions, cfg.mlp_hidden), nn.ReLU(),
            nn.Dropout(cfg.dropout), nn.Linear(cfg.mlp_hidden, 1))

    def mask_logits(self, A: torch.Tensor) -> torch.Tensor:
        """(batch, steps) logits of each step's selection probability."""
        b, t, _ = A.shape
        x = torch.cat([A, self.time.expand(b, t, -1)], dim=-1)
        emb = self.encoder(self.inp(x))
        kv = self.kv(A)
        att, _ = self.cross(emb, kv, kv, need_weights=False)
        return self.mask_head(att).squeeze(-1)

    def forward(self, A: torch.Tensor, sample: bool):
        """Returns (hallucination logit, selection probabilities or None)."""
        if not self.masking:
            return self.predictor(A.mean(dim=1)).squeeze(-1), None
        logits = self.mask_logits(A)
        p = torch.sigmoid(logits)
        if sample:
            u = torch.rand_like(p).clamp(1e-6, 1 - 1e-6)
            soft = torch.sigmoid((logits + torch.log(u) - torch.log1p(-u))
                                 / self.cfg.gumbel_temp)
            m = (soft > 0.5).float() + soft - soft.detach()     # straight-through
        else:
            m = p                                               # expected mask
        a_sub = m.unsqueeze(-1) * A
        return self.predictor(a_sub.mean(dim=1)).squeeze(-1), p


def bernoulli_kl(p: torch.Tensor, tau: float) -> torch.Tensor:
    """KL(Bernoulli(p) || Bernoulli(tau)), elementwise."""
    p = p.clamp(1e-6, 1 - 1e-6)
    return p * torch.log(p / tau) + (1 - p) * torch.log((1 - p) / (1 - tau))


def early_stopping_split(y, frac: float, seed: int):
    """(fit, validation) indices: `frac` of each class held out, at least one
    row of each class on each side. Deterministic under `seed`."""
    y = np.asarray(y, dtype=bool)
    rng = np.random.default_rng(seed)
    val = []
    for cls in (np.flatnonzero(y), np.flatnonzero(~y)):
        k = min(max(1, int(round(frac * cls.size))), cls.size - 1)
        val.append(rng.permutation(cls)[:k])
    val = np.sort(np.concatenate(val))
    return np.setdiff1d(np.arange(y.size), val), val


def fit_predict(A_train, y_train, A_test, seed: int, cfg: Config = DEFAULT,
                masking: bool = True):
    """Train on (A_train, y_train); score A_test.

    Returns (P(hallucinated) for every row of A_test; the per-step mean
    selection probability on A_test - a length-T array, or None without
    masking; the epoch whose weights were kept). Deterministic under `seed`.
    """
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    A_all = np.asarray(A_train, dtype=np.float32)
    y_all = np.asarray(y_train, dtype=bool)
    fit, val = early_stopping_split(y_all, cfg.val_frac, seed)
    A_tr = torch.as_tensor(A_all[fit])
    y_tr = torch.as_tensor(y_all[fit].astype(np.float32))
    A_va = torch.as_tensor(A_all[val])
    y_va = torch.as_tensor(y_all[val].astype(np.float32))
    A_te = torch.as_tensor(np.asarray(A_test, dtype=np.float32))

    model = TraceDet(A_tr.shape[1], A_tr.shape[2], cfg, masking)
    # Prior-probability initialisation of the output bias (Lin et al., 2017):
    # start at the training base rate, so the first gradient steps move the
    # weights along the difference between classes rather than along the
    # mean input - which, under class imbalance, ranks the larger-entropy
    # (more often wrong) traces BELOW the rest before learning begins.
    base = float(y_tr.mean().clamp(1e-3, 1 - 1e-3))
    with torch.no_grad():
        model.predictor[-1].bias.fill_(math.log(base / (1 - base)))
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    best_loss, best_state, best_epoch, waited = math.inf, None, 0, 0
    n = A_tr.shape[0]
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        order = torch.randperm(n, generator=gen)
        for start in range(0, n, cfg.batch):
            idx = order[start:start + cfg.batch]
            logit, p = model(A_tr[idx], sample=True)
            loss = F.binary_cross_entropy_with_logits(logit, y_tr[idx])
            if masking:
                loss = loss + cfg.beta * bernoulli_kl(p, cfg.tau).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(F.binary_cross_entropy_with_logits(
                model(A_va, sample=False)[0], y_va))
        if val_loss < best_loss - 1e-6:
            best_loss, best_epoch, waited = val_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            waited += 1
            if waited >= cfg.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logit, p = model(A_te, sample=False)
    profile = p.mean(dim=0).numpy().astype(np.float64) if p is not None else None
    return torch.sigmoid(logit).numpy().astype(np.float64), profile, best_epoch
