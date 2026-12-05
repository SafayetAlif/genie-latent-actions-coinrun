"""Minimal Genie (Bruce et al., 2024): ST-ViViT tokenizer, VQ latent action model, MaskGIT dynamics.
Scaled for one T4. Every train_* call resumes from <out>.pt and is a no-op once finished.
"""
import json, math, os, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
AMP = DEV == 'cuda'  # T4 has no bf16 -> fp16 autocast + GradScaler; VQ always runs in fp32
L2_NAMES = ['L/nojump', 'L/jump', '0/nojump', '0/jump', 'R/nojump', 'R/jump']


# ---------------- labels (work on numpy arrays and torch tensors) ----------------
def l1(a):  # 9 movement actions; Procgen 9-14 = stand still in CoinRun
    return a * (a < 9) + 4 * (a >= 9)


def l2(a):  # 6 classes: {L,0,R} x {no-jump, jump}; DOWN merged into no-jump
    m = l1(a)
    return (m // 3) * 2 + (m % 3 == 2)


def l2_to_l1(c):  # representative movement action of an L2 class
    return (c // 2) * 3 + 1 + (c % 2)


# ---------------- data ----------------
class Frames:
    """T-frame windows from gen_data.py output that never cross an episode reset."""

    def __init__(s, root, T):
        s.x = np.load(f'{root}/frames.npy', mmap_mode='r')
        s.a = np.load(f'{root}/actions.npy').astype(np.int64)
        s.eq = np.load(f'{root}/effect_mask.npy') if os.path.exists(f'{root}/effect_mask.npy') else None
        s.T, n = T, len(s.a)
        bad = np.concatenate([[0], np.cumsum(s.a < 0)])
        s.starts = np.nonzero(bad[T - 1:n] - bad[:n - T + 1] == 0)[0]

    def get(s, idx):
        x = torch.from_numpy(np.stack([s.x[j:j + s.T] for j in idx])).to(DEV).float().div(255)
        a = torch.from_numpy(np.stack([s.a[j:j + s.T - 1] for j in idx])).to(DEV)
        return x, a

    def batch(s, B, rng):
        return s.get(rng.choice(s.starts, B))


def patchify(x, p):  # (B,T,H,W,C) -> (B,T,N,p*p*C)
    B, T, H, W, C = x.shape
    return x.reshape(B, T, H // p, p, W // p, p, C).permute(0, 1, 2, 4, 3, 5, 6).reshape(B, T, -1, p * p * C)


def unpatchify(x, p, H=64, W=64):
    B, T = x.shape[:2]
    return x.reshape(B, T, H // p, W // p, p, p, -1).permute(0, 1, 2, 4, 3, 5, 6).reshape(B, T, H, W, -1)


# ---------------- ST-transformer ----------------
class Attn(nn.Module):
    def __init__(s, d, h):
        super().__init__()
        s.h, s.qkv, s.o = h, nn.Linear(d, 3 * d), nn.Linear(d, d)
        s.qn, s.kn = nn.LayerNorm(d // h), nn.LayerNorm(d // h)  # QK-norm (Genie p.6), also keeps fp16 stable

    def forward(s, x, causal=False):
        B, L, d = x.shape
        q, k, v = s.qkv(x).view(B, L, 3, s.h, d // s.h).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(s.qn(q), s.kn(k), v, is_causal=causal)
        return s.o(x.transpose(1, 2).reshape(B, L, d))


class STBlock(nn.Module):
    """Spatial attention within a frame, causal temporal attention per patch, one FFW (Genie Fig. 4)."""

    def __init__(s, d, h):
        super().__init__()
        s.n1, s.n2, s.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        s.sa, s.ta = Attn(d, h), Attn(d, h)
        s.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(s, x):  # (B,T,N,d)
        B, T, N, d = x.shape
        x = x + s.sa(s.n1(x).reshape(B * T, N, d)).view(B, T, N, d)
        y = s.n2(x).transpose(1, 2).reshape(B * N, T, d)
        x = x + s.ta(y, causal=True).view(B, N, T, d).transpose(1, 2)
        return x + s.ff(s.n3(x))


class ST(nn.Module):
    def __init__(s, d, L, h, N, T):
        super().__init__()
        s.blocks = nn.ModuleList(STBlock(d, h) for _ in range(L))
        s.ps, s.pt = nn.Parameter(torch.randn(N, d) * .02), nn.Parameter(torch.randn(T, d) * .02)
        s.norm = nn.LayerNorm(d)

    def forward(s, x):
        x = x + s.ps[:x.shape[2]] + s.pt[:x.shape[1], None]
        for b in s.blocks:
            x = b(x)
        return s.norm(x)


class VQ(nn.Module):
    """VQ-VAE quantizer. Codes unused for ~700 steps are restarted from current encoder outputs
    (Lancucki et al., 2020): without this the LAM collapsed to a single code from step 0 in testing.
    Not in Genie -> restart=False reproduces Genie as written (run it as an ablation)."""

    def __init__(s, K, D, norm=False, beta=.25, restart=True):
        super().__init__()
        s.K, s.D, s.norm, s.beta, s.restart = K, D, norm, beta, restart
        s.emb = nn.Embedding(K, D)
        nn.init.normal_(s.emb.weight)
        s.register_buffer('use', torch.full((K,), 1 / K))  # EMA of code usage

    def codes(s):
        w = s.emb.weight.float()
        return F.normalize(w, dim=-1) if s.norm else w

    def lookup(s, idx):
        return s.codes()[idx]

    def forward(s, z):
        with torch.autocast(DEV, enabled=False):
            z = z.float()
            z = F.normalize(z, dim=-1) if s.norm else z
            flat = z.reshape(-1, s.D)
            if s.training and s.restart:
                dead = (s.use < 1e-3 / s.K).nonzero()[:, 0]
                if len(dead):
                    with torch.no_grad():
                        s.emb.weight[dead] = flat[torch.randint(len(flat), (len(dead),), device=z.device)].detach()
                        s.use[dead] = 1 / s.K
            w = s.codes()
            idx = torch.cdist(flat, w).argmin(-1)
            if s.training:
                s.use.mul_(.99).add_(torch.bincount(idx, minlength=s.K).float() / len(idx), alpha=.01)
            idx = idx.view(z.shape[:-1])
            q = w[idx]
            loss = F.mse_loss(q, z.detach()) + s.beta * F.mse_loss(z, q.detach())
            return z + (q - z).detach(), idx, loss


# ---------------- the three Genie components ----------------
class Tokenizer(nn.Module):
    def __init__(s, d=256, L=4, h=8, p=8, K=1024, D=32, T=8):
        super().__init__()
        s.p, s.N = p, (64 // p) ** 2
        s.inp, s.enc, s.pre = nn.Linear(p * p * 3, d), ST(d, L, h, s.N, T), nn.Linear(d, D)
        s.vq = VQ(K, D, norm=True)  # cosine VQ (Genie does not specify the VQ variant)
        s.post, s.dec, s.out = nn.Linear(D, d), ST(d, L, h, s.N, T), nn.Linear(d, p * p * 3)

    def encode(s, x):  # -> quantized, ids (B,T,N), vq loss
        return s.vq(s.pre(s.enc(s.inp(patchify(x, s.p)))))

    def decode(s, q):
        return unpatchify(torch.sigmoid(s.out(s.dec(s.post(q)))), s.p)

    def decode_ids(s, z):
        return s.decode(s.vq.lookup(z))


class LAM(nn.Module):
    """Encoder sees x_1..x_{t+1} and emits a_t; decoder sees x_1..x_t plus a_t and predicts x_{t+1}."""

    def __init__(s, k, d=256, L=4, h=8, p=16, D=32, T=8, norm=False, restart=True):
        super().__init__()
        s.p, N = p, (64 // p) ** 2
        s.inp, s.enc, s.pre = nn.Linear(p * p * 3, d), ST(d, L, h, N, T), nn.Linear(d, D)
        s.vq = VQ(k, D, norm=norm, restart=restart)  # plain VQ-VAE as in Genie
        s.inp2, s.act = nn.Linear(p * p * 3, d), nn.Linear(D, d)
        s.dec, s.out = ST(d, L, h, N, T), nn.Linear(d, p * p * 3)

    def actions(s, x):  # -> quantized (B,T-1,D), ids (B,T-1), vq loss
        return s.vq(s.pre(s.enc(s.inp(patchify(x, s.p)))[:, 1:].mean(2)))

    def recon(s, x, q):  # next-frame MSE given actions q
        h = s.inp2(patchify(x[:, :-1], s.p)) + s.act(q)[:, :, None]  # additive action embedding (Genie p.5)
        return F.mse_loss(torch.sigmoid(s.out(s.dec(h))).float(), patchify(x[:, 1:], s.p))

    def loss(s, x):
        q, idx, vq = s.actions(x)
        return s.recon(x, q) + vq, q, idx


class Dynamics(nn.Module):
    """MaskGIT over tokenizer ids; latent action a_{t-1} conditions frame t (additive, or prepended token)."""

    def __init__(s, K=1024, D=32, d=256, L=8, h=8, N=64, T=8, prepend=False):
        super().__init__()
        s.K, s.prepend = K, prepend
        s.tok, s.act = nn.Embedding(K + 1, d), nn.Linear(D, d)  # id K = [MASK]
        s.net, s.out = ST(d, L, h, N + prepend, T), nn.Linear(d, K)

    def forward(s, z, a):  # z (B,T,N), a (B,T-1,D) -> logits (B,T,N,K)
        h = s.tok(z)
        e = F.pad(s.act(a), (0, 0, 1, 0))[:, :, None]  # frame 0 has no incoming action
        h = torch.cat([e, h], 2) if s.prepend else h + e
        return s.out(s.net(h)[:, :, int(s.prepend):])

    def loss(s, z, a):
        B, T, N = z.shape
        rate = torch.rand(B, 1, 1, device=z.device) * .5 + .5  # Bernoulli mask, rate ~ U(0.5, 1) (Genie p.5)
        m = torch.rand(B, T, N, device=z.device) < rate
        m[:, 0] = False
        return F.cross_entropy(s(z.masked_fill(m, s.K), a)[m].float(), z[m])

    @torch.no_grad()
    def sample_next(s, z, a, steps=25, temp=1.0):  # z (B,t,N) context ids, a (B,t,D) -> next frame ids (B,N)
        B, t, N = z.shape
        nz = torch.full((B, N), s.K, device=z.device)
        for i in range(steps):
            probs = F.softmax(s(torch.cat([z, nz[:, None]], 1), a)[:, -1].float() / temp, -1)
            pred = torch.multinomial(probs.view(-1, s.K), 1).view(B, N)
            unknown = nz == s.K
            conf = torch.where(unknown, probs.gather(-1, pred[..., None])[..., 0], torch.inf)
            nz = torch.where(unknown, pred, nz)
            n_mask = int(N * math.cos(math.pi / 2 * (i + 1) / steps))  # cosine schedule
            if n_mask > 0:
                nz.scatter_(1, conf.argsort(-1)[:, :n_mask], s.K)  # least confident stay masked
        return nz


class IDM(nn.Module):
    """Supervised inverse-dynamics oracle: same encoder as the LAM, trained on true L2 labels (ceiling)."""

    def __init__(s, n_cls=6, d=256, L=4, h=8, p=16, T=8):
        super().__init__()
        s.p = p
        s.inp, s.enc, s.head = nn.Linear(p * p * 3, d), ST(d, L, h, (64 // p) ** 2, T), nn.Linear(d, n_cls)

    def forward(s, x):  # -> logits (B,T-1,n_cls)
        return s.head(s.enc(s.inp(patchify(x, s.p)))[:, 1:].mean(2))


@torch.no_grad()
def rollout(tok, dyn, x0, acts, steps=25):  # x0 (B,1,64,64,3), acts (B,n,D) -> decoded frames (B,n+1,...)
    z = tok.encode(x0)[1]
    for j in range(acts.shape[1]):
        z = torch.cat([z, dyn.sample_next(z, acts[:, :j + 1], steps)[:, None]], 1)
    return tok.decode_ids(z)


# ---------------- checkpoints & training ----------------
def make(cls, **kw):
    m = globals()[cls](**kw).to(DEV)
    m.cfg = (cls, kw)
    return m


def load(path, name):
    ck = torch.load(path, map_location=DEV, weights_only=False)
    cls, kw = ck['cfg'][name]
    m = make(cls, **kw)
    m.load_state_dict(ck['models'][name])
    return m.eval().requires_grad_(False)


def perplexity(idx, K):
    p = torch.bincount(idx.flatten(), minlength=K).float()
    p = p[p > 0] / p.sum()
    return torch.exp(-(p * p.log()).sum())


def fit(out, models, loss_fn, data, steps, B=32, lr=3e-4, warmup=1000, seed=0, log_every=100, save_min=15):
    path = out + '.pt'
    params = [p for m in models.values() for p in m.parameters()]
    opt = torch.optim.AdamW(params, lr, betas=(.9, .9), weight_decay=1e-4)  # betas/wd: Genie Tables 8-9
    sch = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1, (i + 1) / warmup) * .5 * (1 + math.cos(math.pi * min(i, steps) / steps)))
    scaler = torch.amp.GradScaler(DEV, enabled=AMP)
    step = 0
    if os.path.exists(path):
        ck = torch.load(path, map_location=DEV, weights_only=False)
        for n, m in models.items():
            m.load_state_dict(ck['models'][n])
        opt.load_state_dict(ck['opt']); sch.load_state_dict(ck['sch']); scaler.load_state_dict(ck['scaler'])
        step = ck['step']
        print(f'resumed {path} at step {step}/{steps}')

    def save():  # write-then-rename: a disconnect or time-out mid-save cannot corrupt the checkpoint
        torch.save(dict(cfg={n: m.cfg for n, m in models.items()}, models={n: m.state_dict() for n, m in models.items()},
                        opt=opt.state_dict(), sch=sch.state_dict(), scaler=scaler.state_dict(), step=step), path + '.tmp')
        os.replace(path + '.tmp', path)

    rng = np.random.default_rng(seed + step)  # ponytail: reseed on resume instead of saving RNG state
    torch.manual_seed(seed + step)
    for m in models.values():
        m.train()
    acc, n, t0, last = {}, 0, time.time(), time.time()
    while step < steps:
        with torch.autocast(DEV, dtype=torch.float16, enabled=AMP):
            loss, logs = loss_fn(*data.batch(B, rng))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt); scaler.update(); sch.step()
        step, n = step + 1, n + 1
        for k, v in logs.items():
            acc[k] = acc.get(k, 0) + v.detach().float()
        if step % log_every == 0 or step == steps:
            rec = {'step': step, 's_per_step': round((time.time() - t0) / n, 4),
                   **{k: (v / n).item() if v.dim() == 0 else v.tolist() for k, v in acc.items()}}
            with open(out + '.log.jsonl', 'a') as f:
                f.write(json.dumps(rec) + '\n')
            print({k: round(v, 4) for k, v in rec.items() if not isinstance(v, list)})
            acc, n, t0 = {}, 0, time.time()
        if step == steps or time.time() - last > save_min * 60:
            save(); last = time.time()
    return models


def train_tokenizer(data, out, steps, B=32, T=8, seed=0, **kw):
    torch.manual_seed(seed)
    tok = make('Tokenizer', T=T, **kw)

    def loss_fn(x, a):
        q, idx, vq = tok.encode(x)
        rec = F.mse_loss(tok.decode(q).float(), x)
        return rec + vq, {'rec': rec, 'vq': vq, 'perplexity': perplexity(idx, tok.vq.K)}

    return fit(out, {'tok': tok}, loss_fn, Frames(data, T), steps, B, seed=seed)


def train_lam_dyn(data, tok_path, out, k, steps, B=32, T=8, seed=0, prepend=False,
                  lam_path=None, train_dyn=True, lam_kw={}, dyn_kw={}):
    """Default: co-train LAM + dynamics (Genie). lam_path=<ckpt>: frozen LAM, dynamics only.
    train_dyn=False: LAM only. Those two together give the 'separate training' ablation."""
    torch.manual_seed(seed)
    tok = load(tok_path, 'tok')
    lam = load(lam_path, 'lam') if lam_path else make('LAM', k=k, T=T, **lam_kw)
    models = {} if lam_path else {'lam': lam}
    if train_dyn:
        models['dyn'] = make('Dynamics', K=tok.vq.K, D=lam.vq.D, N=tok.N, T=T, prepend=prepend, **dyn_kw)

    def loss_fn(x, a):
        loss, logs = 0, {}
        if 'lam' in models:
            l, q, idx = lam.loss(x)
            loss, logs['lam'], logs['usage'] = l, l, torch.bincount(idx.flatten(), minlength=lam.vq.K)
        else:
            with torch.no_grad():
                q = lam.actions(x)[0]
        if train_dyn:
            with torch.no_grad():
                z = tok.encode(x)[1]
            l = models['dyn'].loss(z, q.detach())  # stopgrad latent actions (Genie p.5)
            loss, logs['dyn'] = loss + l, l
        return loss, logs

    return fit(out, models, loss_fn, Frames(data, T), steps, B, seed=seed)


def train_idm(data, out, steps, B=32, T=8, seed=0, **kw):
    torch.manual_seed(seed)
    idm = make('IDM', T=T, **kw)

    def loss_fn(x, a):
        logits, y = idm(x), l2(a)
        ce = F.cross_entropy(logits.reshape(-1, 6).float(), y.reshape(-1))
        return ce, {'ce': ce, 'acc': (logits.argmax(-1) == y).float().mean()}

    return fit(out, {'idm': idm}, loss_fn, Frames(data, T), steps, B, seed=seed)


if __name__ == '__main__':  # shape self-check on random tensors, CPU-safe
    x = torch.rand(2, 4, 64, 64, 3, device=DEV)
    tok, lam = make('Tokenizer', d=32, L=1, h=2, T=4), make('LAM', k=6, d=32, L=1, h=2, T=4)
    q, z, _ = tok.encode(x)
    assert z.shape == (2, 4, 64) and tok.decode(q).shape == x.shape
    l, qa, idx = lam.loss(x)
    assert qa.shape == (2, 3, 32) and idx.max() < 6
    for pre in (False, True):
        dyn = make('Dynamics', d=32, L=1, h=2, T=4, prepend=pre)
        assert dyn(z, qa).shape == (2, 4, 64, 1024) and dyn.loss(z, qa).isfinite()
        assert rollout(tok, dyn, x[:, :1], qa, steps=3).shape == (2, 4, 64, 64, 3)
    a = np.arange(15)
    assert list(l2(a)) == [0, 0, 1, 2, 2, 3, 4, 4, 5] + [2] * 6 and all(l2(l2_to_l1(np.arange(6))) == np.arange(6))
    print('genie.py self-check ok')
