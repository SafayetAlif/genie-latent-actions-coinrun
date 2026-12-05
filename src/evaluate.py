"""Four-axis evaluation of a trained LAM (+ dynamics): alignment, controllability, utilization, mapping efficiency."""
import json
import numpy as np
import torch
import torch.nn.functional as F
from sklearn import metrics
import genie as G


def utilization(codes, k):
    p = np.bincount(codes, minlength=k) / len(codes)
    nz = p[p > 0]
    H = -(nz * np.log(nz)).sum()
    return dict(perplexity=float(np.exp(H)), norm_entropy=float(H / np.log(k)),
                active_frac=float((p > 1 / (10 * k)).mean()), freq=p.tolist())


def alignment(codes, y, rng, n_perm=100):
    h, c, v = metrics.homogeneity_completeness_v_measure(y, codes)
    return dict(homogeneity=h, completeness=c, v_measure=v,
                v_perm=float(np.mean([metrics.v_measure_score(y, rng.permutation(codes)) for _ in range(n_perm)])),
                ari=metrics.adjusted_rand_score(y, codes), nmi=metrics.normalized_mutual_info_score(y, codes))


def code_map(codes, y, k):  # Genie App. E dictionary: code -> majority label; unseen code -> overall majority
    fb = np.bincount(y).argmax()
    return np.array([np.bincount(y[codes == c]).argmax() if (codes == c).any() else fb for c in range(k)])


def mapping_efficiency(codes, y, k, rng, ceiling, budgets=(10, 25, 50, 100, 200, 500, 1000), reps=10):
    perm = rng.permutation(len(codes))
    fit_i, ev_i = perm[:len(perm) // 2], perm[len(perm) // 2:]
    curve = {}
    for n in [b for b in budgets if b < len(fit_i)] + ['all']:
        accs = [metrics.balanced_accuracy_score(y[ev_i], code_map(codes[s], y[s], k)[codes[ev_i]])
                for s in ([fit_i] if n == 'all' else [rng.choice(fit_i, n, replace=False) for _ in range(reps)])]
        curve[n] = (float(np.mean(accs)), float(np.std(accs)))
    hit = [n for n, (m, _) in curve.items() if n != 'all' and m >= .9 * ceiling]
    return dict(curve=curve, labels_to_90pct_ceiling=hit[0] if hit else None)


def effect_accuracy(pred_l1, eq, y2):  # correct if the predicted movement gives the same next frame (L3)
    ok = (eq >> pred_l1) & 1
    return float(np.mean([ok[y2 == c].mean() for c in np.unique(y2)]))  # balanced over L2 classes


def psnr(a, b):
    return -10 * torch.log10(((a - b) ** 2).flatten(1).mean(1).clamp_min(1e-10))


@torch.no_grad()
def delta_psnr(tok, lam, dyn, x, t=4, steps=25):
    """Genie's ΔtPSNR: prompt x_1, roll out with LAM-inferred vs uniformly random codes, compare at frame t.
    ponytail: 'frame t' read as the t-th frame of the window (t-1 generated steps); the paper leaves this implicit."""
    q, idx, _ = lam.actions(x[:, :t])
    rand = lam.vq.lookup(torch.randint(lam.vq.K, idx.shape, device=G.DEV))
    gt, rd = G.rollout(tok, dyn, x[:, :1], q, steps)[:, -1], G.rollout(tok, dyn, x[:, :1], rand, steps)[:, -1]
    return psnr(x[:, t - 1], gt) - psnr(x[:, t - 1], rd)


@torch.no_grad()
def shuffle_gap(lam, x):
    """LAM next-frame error with codes swapped between windows minus with its own codes.
    ~0 means the decoder ignores the latent action: the codes carry no transition information."""
    q = lam.actions(x)[0]
    return (lam.recon(x, q[torch.randperm(len(q), device=q.device)]) - lam.recon(x, q)).item(), \
        lam.recon(x, q).item(), F.mse_loss(x[:, :-1], x[:, 1:]).item()


@torch.no_grad()
def code_effects(tok, lam, dyn, idm, x0, steps=25):
    """Apply each code once from the same prompts; the oracle IDM names what the generated move looks like."""
    gens, labels = [], []
    for c in range(lam.vq.K):
        f = G.rollout(tok, dyn, x0, lam.vq.lookup(torch.full((len(x0), 1), c, device=G.DEV)), steps)
        gens.append(f[:, 1])
        labels.append(idm(f).argmax(-1)[:, 0].cpu().numpy())
    modal = [int(np.bincount(l, minlength=6).argmax()) for l in labels]
    pair = [psnr(gens[i], gens[j]).mean().item() for i in range(len(gens)) for j in range(i + 1, len(gens))]
    return dict(modal_action=[G.L2_NAMES[m] for m in modal],
                consistency=[float((l == m).mean()) for l, m in zip(labels, modal)],
                mean_pairwise_psnr=float(np.mean(pair)))  # lower = codes produce more distinct frames


@torch.no_grad()
def evaluate_run(test, tok_path, lam_path, idm_path, out_json, dyn_path=None, n_ctrl=128, steps=25, T=8, seed=0, B=32, ctrl=True):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    tok, lam, idm = G.load(tok_path, 'tok'), G.load(lam_path, 'lam'), G.load(idm_path, 'idm')
    dyn = G.load(dyn_path or lam_path, 'dyn') if ctrl else None  # ctrl=False: LAM-only run, skip generation metrics
    k, d = lam.vq.K, G.Frames(test, T)
    st, last = [], -T  # non-overlapping windows: each test transition counted once
    for s in d.starts:
        if s >= last + T - 1:
            st.append(s); last = s
    st = np.array(st)

    codes, idm_pred, acts = [], [], []
    with torch.autocast(G.DEV, dtype=torch.float16, enabled=G.AMP):
        for i in range(0, len(st), B):
            x, a = d.get(st[i:i + B])
            codes.append(lam.actions(x)[1].cpu()); idm_pred.append(idm(x).argmax(-1).cpu()); acts.append(a.cpu())
        codes, idm_pred, acts = [torch.cat(v).flatten().numpy() for v in (codes, idm_pred, acts)]
        y1, y2 = G.l1(acts), G.l2(acts)
        ceiling = metrics.balanced_accuracy_score(y2, idm_pred)
        r = dict(k=k, n_transitions=len(codes), utilization=utilization(codes, k),
                 align_L1=alignment(codes, y1, rng), align_L2=alignment(codes, y2, rng),
                 majority_baseline_L2=float(np.bincount(y2).max() / len(y2)),
                 idm_balanced_acc_L2=ceiling, mapping_L2=mapping_efficiency(codes, y2, k, rng, ceiling))
        if d.eq is not None:
            eq = np.concatenate([d.eq[s:s + T - 1] for s in st]).astype(np.int64)
            perm = rng.permutation(len(codes))
            fi, ev = perm[:len(perm) // 2], perm[len(perm) // 2:]
            r['align_L3'] = alignment(codes, eq, rng)
            r['effect_acc_lam'] = effect_accuracy(code_map(codes[fi], y1[fi], k)[codes[ev]], eq[ev], y2[ev])
            r['effect_acc_idm'] = effect_accuracy(G.l2_to_l1(idm_pred), eq, y2)

        sel = rng.choice(st, min(n_ctrl, len(st)), replace=False)
        dp, gaps = [], []
        for i in range(0, len(sel), B):
            x, _ = d.get(sel[i:i + B])
            if ctrl: dp.append(delta_psnr(tok, lam, dyn, x, steps=steps).cpu())
            gaps.append(shuffle_gap(lam, x))
        r['lam_shuffle_gap'], r['lam_rec'], r['copy_frame_rec'] = [float(v) for v in np.mean(gaps, 0)]
        if ctrl:
            r['delta_psnr_t4'] = (float(torch.cat(dp).mean()), float(torch.cat(dp).std()))
            r['code_effects'] = code_effects(tok, lam, dyn, idm, d.get(sel[:B])[0][:, :1], steps)
    with open(out_json, 'w') as f:
        json.dump(r, f, indent=1, default=float)
    return r


if __name__ == '__main__':  # metric self-check on synthetic codes
    rng = np.random.default_rng(0)
    y = rng.integers(6, size=3000)
    assert abs(alignment(y, y, rng)['v_measure'] - 1) < 1e-9 and alignment(y, y, rng)['v_perm'] < .05
    u = utilization(np.zeros(100, int), 8)
    assert u['perplexity'] == 1 and u['active_frac'] == 1 / 8
    assert mapping_efficiency(y, y, 6, rng, ceiling=1.0)['curve']['all'][0] == 1
    assert effect_accuracy(np.array([4, 7]), np.array([1 << 4, 1 << 4]), np.array([2, 4])) == .5
    print('evaluate.py self-check ok')
