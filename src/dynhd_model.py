"""
DynHD part 2 - reference generator and detector, reimplemented from the paper.
=============================================================================

Qian, Tan, Liu, Wang Yu, Pan. "DynHD: Hallucination Detection for Diffusion
Large Language Models via Denoising Dynamics Deviation Learning."
arXiv 2603.16459. No code was released. Part 1 (the evidence a_t) is
`src/dynhd.py`; this module learns on top of it.

    from src import dynhd_model
    scores, info = dynhd_model.fit_predict(A_tr, y_tr, Q_tr, A_va, y_va, Q_va,
                                           A_te, Q_te, seed=1)

A is (rows, steps, 3) evidence in GENERATION order (our round 0 = the most
masked step); Q is the query embedding; y is 1 for a hallucinated answer.

What the paper specifies (Eqs. 4-11, Algorithm 1)
-------------------------------------------------
  stage 1   a reference generator h_t = g_theta(q, e_t) - query embedding q,
            timestep embedding e_t - trained on FACTUAL samples only, loss
            SmoothL1(a_t, h_t)
  stage 2   g_theta frozen. x_t = [a_t ; h_t ; delta a_t], delta a_t the
            change to the next denoising step; z_t = f_phi(x_t) (an MLP);
            u_t = w' tanh(U z_t + b_u), omega = softmax over steps;
            prediction = MLP(sum_t omega_t z_t)
            s_path = sum_t omega_t sum_d |a_td - h_td|
            s_reb  = sum_t omega_t sum_d max(0, next_td - a_td)^2 - the
                     uncertainty "rebounds" when the next step is higher
            L_hinge(s; m) = (1 - y) s + y max(0, m - s)
            m_batch = Quantile({s_i : y_i = 0}, q); m <- (1 - beta) m +
            beta m_batch, updated before each step's loss
            L = L_cls + lambda1 L_hinge(s_path) + lambda2 L_hinge(s_reb)
  grid      lr1 {3e-4, 1e-3}, lr2 {1e-4, 3e-4, 1e-3}, wd1 {0, 0.01, 0.05},
            wd2 {0, 1e-4, 1e-3}, lambda1, lambda2 in [0, 0.4], warm-up {0, 0.3}

What it leaves open, fixed here BEFORE any result
-------------------------------------------------
  q              TF-IDF (word 1-2 grams, sublinear tf) of the question,
                 reduced by truncated SVD to 32 dimensions and L2-normalised;
                 fitted on each draw's TRAINING questions only. The paper
                 names "the input query embedding" and no encoder.
  e_t            sinusoidal, 16 dimensions
  g_theta        MLP [q ; e_t] -> 64 -> 64 -> 3, ReLU
  f_phi          MLP 9 -> 64, ReLU; attention U: 64 -> 32; head 64 -> 32 -> 1
  delta at the   the last step has no next step: 0
  last step
  q, beta        quantile 0.9 (the margin sits at the 90th percentile of
                 factual scores), EMA momentum 0.1, started from the first
                 batch that contains a factual sample
  lambdas        lambda1 = lambda2 = 0.2 (centre of [0, 0.4]); warm-up 0
  optimisation   Adam; stage 1 lr 1e-3, wd 0; stage 2 lr 1e-3, wd 1e-4 (grid
                 values); batch 32; no search
  stopping       each stage early-stops on its own loss over DynHD's
                 validation split (stage 1: factual SmoothL1; stage 2: BCE),
                 at most 100 epochs, patience 10, best weights restored
  output bias    initialised to the training base rate's log-odds (the fix
                 step 21b needed for class imbalance; Lin et al., 2017)
  inputs         raw nats, no normalisation (the paper states none)
"""

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass(frozen=True)
class Config:
    q_dim: int = 32
    time_dim: int = 16
    gen_hidden: int = 64
    hidden: int = 64
    att_dim: int = 32
    head_hidden: int = 32
    quantile: float = 0.9
    ema: float = 0.1
    lambda_path: float = 0.2
    lambda_reb: float = 0.2
    lr1: float = 1e-3
    wd1: float = 0.0
    lr2: float = 1e-3
    wd2: float = 1e-4
    batch: int = 32
    max_epochs: int = 100
    patience: int = 10


DEFAULT = Config()


# ---------------------------------------------------------------------------
#  Query embedding
# ---------------------------------------------------------------------------

def query_embedding(train_text, other_texts, dim: int, seed: int):
    """TF-IDF + truncated SVD fitted on the training questions only; returns
    the embedded training questions and each other list, L2-normalised."""
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    X = vec.fit_transform(list(train_text))
    k = max(1, min(dim, X.shape[1] - 1, X.shape[0] - 1))
    svd = TruncatedSVD(n_components=k, random_state=seed)
    Z = svd.fit_transform(X)

    def finish(M):
        out = np.zeros((M.shape[0], dim), dtype=np.float32)
        out[:, :M.shape[1]] = M
        norm = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norm > 0, norm, 1.0)

    return finish(Z), [finish(svd.transform(vec.transform(list(t))))
                       for t in other_texts]


def sinusoidal(steps: int, dim: int) -> np.ndarray:
    pos = np.arange(steps, dtype=np.float64)[:, None]
    i = np.arange(dim // 2, dtype=np.float64)[None, :]
    angle = pos / np.power(10000.0, 2 * i / dim)
    out = np.zeros((steps, dim))
    out[:, 0::2] = np.sin(angle)
    out[:, 1::2] = np.cos(angle)
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
#  The two networks
# ---------------------------------------------------------------------------

class ReferenceGenerator(nn.Module):
    """h_t = g_theta(q, e_t): the evidence a factual answer to this question
    is expected to show at step t."""

    def __init__(self, steps: int, cfg: Config = DEFAULT):
        super().__init__()
        self.register_buffer("time", torch.from_numpy(sinusoidal(steps, cfg.time_dim)))
        self.net = nn.Sequential(
            nn.Linear(cfg.q_dim + cfg.time_dim, cfg.gen_hidden), nn.ReLU(),
            nn.Linear(cfg.gen_hidden, cfg.gen_hidden), nn.ReLU(),
            nn.Linear(cfg.gen_hidden, 3))

    def forward(self, q: torch.Tensor) -> torch.Tensor:        # (B, q) -> (B, T, 3)
        b, t = q.shape[0], self.time.shape[0]
        x = torch.cat([q[:, None, :].expand(b, t, -1),
                       self.time[None].expand(b, t, -1)], dim=-1)
        return self.net(x)


def velocity(a: torch.Tensor) -> torch.Tensor:
    """delta a at every step: the next step minus this one; 0 at the last."""
    d = torch.zeros_like(a)
    d[:, :-1] = a[:, 1:] - a[:, :-1]
    return d


class Detector(nn.Module):
    """x_t = [a_t; h_t; delta a_t] -> z_t -> attention omega -> MLP."""

    def __init__(self, cfg: Config = DEFAULT):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(9, cfg.hidden), nn.ReLU())
        self.U = nn.Linear(cfg.hidden, cfg.att_dim)
        self.w = nn.Linear(cfg.att_dim, 1, bias=False)
        self.head = nn.Sequential(nn.Linear(cfg.hidden, cfg.head_hidden), nn.ReLU(),
                                  nn.Linear(cfg.head_hidden, 1))

    def forward(self, a, h):
        z = self.f(torch.cat([a, h, velocity(a)], dim=-1))          # (B, T, H)
        omega = torch.softmax(self.w(torch.tanh(self.U(z))).squeeze(-1), dim=1)
        logit = self.head((omega.unsqueeze(-1) * z).sum(dim=1)).squeeze(-1)
        s_path = (omega * (a - h).abs().sum(dim=-1)).sum(dim=1)
        rise = torch.clamp(velocity(a), min=0.0) ** 2
        s_reb = (omega * rise.sum(dim=-1)).sum(dim=1)
        return logit, s_path, s_reb, omega


def hinge(s: torch.Tensor, y: torch.Tensor, margin: float) -> torch.Tensor:
    """(1 - y) s + y max(0, m - s), averaged over the batch."""
    return ((1 - y) * s + y * torch.clamp(margin - s, min=0.0)).mean()


class EmaMargin:
    """The adaptive factual margin: EMA of a quantile of factual scores."""

    def __init__(self, quantile: float, momentum: float):
        self.q, self.beta, self.value = quantile, momentum, None

    def update(self, s: torch.Tensor, y: torch.Tensor) -> None:
        factual = s[y == 0].detach()
        if factual.numel() == 0:
            return
        m = float(torch.quantile(factual, self.q))
        self.value = m if self.value is None else (1 - self.beta) * self.value + self.beta * m


# ---------------------------------------------------------------------------
#  Training
# ---------------------------------------------------------------------------

def _batches(n: int, size: int, gen: torch.Generator):
    order = torch.randperm(n, generator=gen)
    for start in range(0, n, size):
        yield order[start:start + size]


def fit_reference(A_f, Q_f, A_fv, Q_fv, seed: int, cfg: Config = DEFAULT):
    """Stage 1 on factual rows; early stop on factual validation SmoothL1."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    A_f, Q_f = torch.as_tensor(A_f), torch.as_tensor(Q_f)
    A_fv, Q_fv = torch.as_tensor(A_fv), torch.as_tensor(Q_fv)
    g = ReferenceGenerator(A_f.shape[1], cfg)
    opt = torch.optim.Adam(g.parameters(), lr=cfg.lr1, weight_decay=cfg.wd1)
    best, best_state, best_epoch, waited = math.inf, None, 0, 0
    for epoch in range(1, cfg.max_epochs + 1):
        g.train()
        for idx in _batches(A_f.shape[0], cfg.batch, gen):
            loss = F.smooth_l1_loss(g(Q_f[idx]), A_f[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        g.eval()
        with torch.no_grad():
            val = float(F.smooth_l1_loss(g(Q_fv), A_fv))
        if val < best - 1e-7:
            best, best_state, best_epoch, waited = val, copy.deepcopy(g.state_dict()), epoch, 0
        else:
            waited += 1
            if waited >= cfg.patience:
                break
    g.load_state_dict(best_state)
    g.eval()
    return g, best_epoch


def fit_detector(A_tr, H_tr, y_tr, A_va, H_va, y_va, seed: int,
                 cfg: Config = DEFAULT, deviation: bool = True):
    """Stage 2; early stop on validation BCE. `deviation=False` drops the two
    hinge terms (exists only for the regression tests)."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    A_tr, H_tr = torch.as_tensor(A_tr), torch.as_tensor(H_tr)
    A_va, H_va = torch.as_tensor(A_va), torch.as_tensor(H_va)
    y_tr = torch.as_tensor(np.asarray(y_tr, dtype=np.float32))
    y_va = torch.as_tensor(np.asarray(y_va, dtype=np.float32))
    det = Detector(cfg)
    base = float(y_tr.mean().clamp(1e-3, 1 - 1e-3))
    with torch.no_grad():
        det.head[-1].bias.fill_(math.log(base / (1 - base)))
    opt = torch.optim.Adam(det.parameters(), lr=cfg.lr2, weight_decay=cfg.wd2)
    m_path = EmaMargin(cfg.quantile, cfg.ema)
    m_reb = EmaMargin(cfg.quantile, cfg.ema)
    best, best_state, best_epoch, waited = math.inf, None, 0, 0
    for epoch in range(1, cfg.max_epochs + 1):
        det.train()
        for idx in _batches(A_tr.shape[0], cfg.batch, gen):
            logit, s_path, s_reb, _ = det(A_tr[idx], H_tr[idx])
            y = y_tr[idx]
            loss = F.binary_cross_entropy_with_logits(logit, y)
            if deviation:
                m_path.update(s_path, y)
                m_reb.update(s_reb, y)
                if m_path.value is not None:
                    loss = (loss + cfg.lambda_path * hinge(s_path, y, m_path.value)
                            + cfg.lambda_reb * hinge(s_reb, y, m_reb.value))
            opt.zero_grad()
            loss.backward()
            opt.step()
        det.eval()
        with torch.no_grad():
            val = float(F.binary_cross_entropy_with_logits(det(A_va, H_va)[0], y_va))
        if val < best - 1e-7:
            best, best_state, best_epoch, waited = val, copy.deepcopy(det.state_dict()), epoch, 0
        else:
            waited += 1
            if waited >= cfg.patience:
                break
    det.load_state_dict(best_state)
    det.eval()
    return det, best_epoch


def fit_predict(A_tr, y_tr, text_tr, A_va, y_va, text_va, A_te, text_te,
                seed: int, cfg: Config = DEFAULT):
    """The whole DynHD pipeline on one split. Returns (P(hallucinated) on the
    test rows, dict of diagnostics)."""
    A_tr = np.asarray(A_tr, dtype=np.float32)
    A_va = np.asarray(A_va, dtype=np.float32)
    A_te = np.asarray(A_te, dtype=np.float32)
    y_tr = np.asarray(y_tr, dtype=bool)
    y_va = np.asarray(y_va, dtype=bool)
    Q_tr, (Q_va, Q_te) = query_embedding(text_tr, (text_va, text_te), cfg.q_dim, seed)

    g, ep1 = fit_reference(A_tr[~y_tr], Q_tr[~y_tr], A_va[~y_va], Q_va[~y_va],
                           seed, cfg)
    with torch.no_grad():
        H = [g(torch.as_tensor(Q)).numpy() for Q in (Q_tr, Q_va, Q_te)]
    det, ep2 = fit_detector(A_tr, H[0], y_tr, A_va, H[1], y_va, seed, cfg)
    with torch.no_grad():
        logit, _s1, _s2, omega = det(torch.as_tensor(A_te), torch.as_tensor(H[2]))
    om = omega.numpy()
    info = dict(epochs_reference=ep1, epochs_detector=ep2,
                attention_peak_step=float(np.mean(om.argmax(axis=1))),
                attention_max=float(om.max(axis=1).mean()))
    return torch.sigmoid(logit).numpy().astype(np.float64), info
