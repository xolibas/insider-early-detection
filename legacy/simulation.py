"""Simulation study for the IDAACS 2027 paper.

Synthetic corporate network: users with roles, information resources with
confidentiality levels, staged insider scenarios (q1 reconnaissance, q2
collection, q3 preparation, q4 exfiltration) and benign bursts of activity.

Compared detectors (user-level false positive rate fixed at 5 %):
  1. DLP rule              - alert on a transfer of confidential data outside
  2. Daily anomaly score   - sum of positive role-profile deviations per day
  3. Rule-based automaton  - stage tracking by fixed indicator rules
  4. GRU, behavior only    - recurrent stage estimator, input o_u(t) and z-scores
  5. Proposed system       - GRU stage estimator with resource-state input y_u(t),
                             automaton constraint and alert predicate (14)
"""
import json, sys
import numpy as np
import jax, jax.numpy as jnp

T, TR_T, H = 90, 30, 3          # days, profile period, forecast horizon
N_USERS, N_MAL = 400, 24
ROLES = np.array([                # off-hour logons, new resources, copies, archives, external transfers
    [0.2, 0.4, 2.0, 0.10, 0.02],  # office staff
    [0.6, 1.2, 6.0, 0.40, 0.05],  # developers
    [0.3, 0.8, 3.0, 0.20, 0.10],  # managers
    [1.0, 2.0, 4.0, 0.60, 0.05],  # administrators
])


def generate(rng):
    role = rng.integers(0, len(ROLES), N_USERS)
    base = ROLES[role] * rng.gamma(6.0, 1 / 6.0, size=(N_USERS, 5))
    X = rng.poisson(base[:, None, :] * np.ones((1, T, 1))).astype(float)
    # resource-state aggregates y: max confidentiality, copies of confidential
    # resources, volume moved to staging storage, permission changes
    Y = np.zeros((N_USERS, T, 4))
    Y[..., 0] = rng.choice([0.2, 0.5, 0.8], size=(N_USERS, T), p=[0.6, 0.3, 0.1])
    Y[..., 1] = rng.poisson(0.15, size=(N_USERS, T))
    Y[..., 2] = rng.poisson(0.05, size=(N_USERS, T))
    Y[..., 3] = rng.poisson(0.02, size=(N_USERS, T))
    # benign bursts: deadlines, migrations, audits (5 % of user-days)
    burst = rng.random((N_USERS, T)) < 0.05
    X[burst] += rng.poisson([0.8, 2.5, 12, 1.5, 0.3], size=(burst.sum(), 5))
    mig = rng.random((N_USERS, T)) < 0.02       # sanctioned bulk copying of confidential data
    Y[mig, 1] += rng.poisson(3, mig.sum()); Y[mig, 2] += rng.poisson(1.0, mig.sum()); Y[mig, 0] = 0.8
    S = np.zeros((N_USERS, T), int)
    mal = rng.choice(N_USERS, N_MAL, replace=False); t4 = {}
    for u in mal:
        d = [rng.integers(2, 6), rng.integers(2, 5), rng.integers(1, 4)]
        t = rng.integers(TR_T + 5, T - sum(d) - 2)
        for st, dur in zip([1, 2, 3], d):
            for _ in range(dur):
                S[u, t] = st; k = rng.uniform(0.5, 1.5)
                if st == 1:
                    X[u, t] += rng.poisson(np.array([0.6, 1.5, 0, 0, 0]) * k); Y[u, t, 0] = 0.8
                elif st == 2:
                    X[u, t] += rng.poisson(np.array([0.3, 0.5, 5, 0.2, 0]) * k)
                    Y[u, t, 0] = 0.8; Y[u, t, 1] += rng.poisson(2 * k)
                else:
                    X[u, t] += rng.poisson(np.array([0.3, 0.3, 2, 1.0, 0]) * k)
                    Y[u, t, 0] = 0.8; Y[u, t, 2] += rng.poisson(2 * k); Y[u, t, 3] += rng.poisson(0.7 * k)
                t += 1
        S[u, t:] = 4; t4[u] = t
        X[u, t] += rng.poisson([0.5, 0, 2, 0.5, 3]) + np.array([0, 0, 0, 0, 1]); Y[u, t, 0] = 0.8
    return role, X, Y, S, mal, t4


def role_zscores(X, role):
    Z = np.zeros_like(X)
    for l in np.unique(role):
        idx = role == l
        m = X[idx, :TR_T].mean((0, 1)); s = X[idx, :TR_T].std((0, 1)) + 0.5
        Z[idx] = (X[idx] - m) / s
    return Z


# ---------------- GRU stage estimator (formulas (10)-(12)) ----------------
def init(key, n_in, n_h=16):
    ks = jax.random.split(key, 4); sc = 0.3
    p = {k: jax.random.normal(kk, (n_in + n_h, n_h)) * sc for k, kk in zip(['z', 'r', 'n'], ks[:3])}
    p.update(bz=jnp.zeros(n_h), br=jnp.zeros(n_h), bn=jnp.zeros(n_h))
    p['V'] = jax.random.normal(ks[3], (n_h, 6)) * sc; p['bv'] = jnp.zeros(6)
    return p


def gru_seq(p, xs):
    n_h = p['bz'].shape[0]
    def cell(h, x):
        xh = jnp.concatenate([x, h])
        z = jax.nn.sigmoid(xh @ p['z'] + p['bz']); r = jax.nn.sigmoid(xh @ p['r'] + p['br'])
        n = jnp.tanh(jnp.concatenate([x, r * h]) @ p['n'] + p['bn'])
        h = (1 - z) * h + z * n
        return h, h @ p['V'] + p['bv']
    _, out = jax.lax.scan(cell, jnp.zeros(n_h), xs)
    return out


def loss(p, X, S, E):
    out = jax.vmap(gru_seq, (None, 0))(p, X)
    ls = jax.nn.log_softmax(out[..., :5]); ce = -jnp.take_along_axis(ls, S[..., None], -1).mean()
    pe = out[..., 5]; bce = jnp.mean(jnp.logaddexp(0, pe) - E * pe)
    return ce + 2.0 * bce


def train(X, S, E, seed, steps=400, lr=0.02):
    p = init(jax.random.PRNGKey(seed), X.shape[-1])
    m = jax.tree_util.tree_map(jnp.zeros_like, p); v = jax.tree_util.tree_map(jnp.zeros_like, p)
    g_fn = jax.jit(jax.value_and_grad(loss))
    X, S, E = jnp.array(X), jnp.array(S), jnp.array(E)
    for i in range(1, steps + 1):
        _, g = g_fn(p, X, S, E)
        m = jax.tree_util.tree_map(lambda a, b: 0.9 * a + 0.1 * b, m, g)
        v = jax.tree_util.tree_map(lambda a, b: 0.999 * a + 0.001 * b * b, v, g)
        p = jax.tree_util.tree_map(lambda w, a, b: w - lr * (a / (1 - 0.9 ** i)) / (jnp.sqrt(b / (1 - 0.999 ** i)) + 1e-8), p, m, v)
    return p


def infer(p, X):
    """Stage probabilities with the automaton constraint (11) and P_u(t)."""
    out = np.array(jax.vmap(gru_seq, (None, 0))(p, jnp.array(X)))
    n, Tn, _ = out.shape; prob = np.zeros((n, Tn, 5)); q = np.zeros((n, Tn), int)
    for t in range(Tn):
        prev = q[:, t - 1] if t else np.zeros(n, int)
        allowed = (np.arange(5)[None, :] >= prev[:, None]) | (np.arange(5)[None, :] == 0)
        allowed[prev == 4] = np.arange(5) == 4
        e = np.exp(out[:, t, :5] - out[:, t, :5].max(1, keepdims=True)) * allowed
        prob[:, t] = e / e.sum(1, keepdims=True); q[:, t] = prob[:, t].argmax(1)
    P = 1 / (1 + np.exp(-out[..., 5]))
    return prob, q, P


def remaining_time(S, t4, users):
    """l_j, mean remaining days to exfiltration from stage q_j (labeled data)."""
    acc = {j: [] for j in range(5)}
    for u in users:
        for t in range(t4[u] + 1):
            acc[S[u, t]].append(t4[u] - t)
    return np.array([np.mean(acc[j]) if acc[j] else 0 for j in range(5)])


def evaluate(score, users, mal, t4, fpr=0.05):
    norm = [u for u in users if u not in mal]; ins = [u for u in users if u in mal]
    mx = np.array([score[u, TR_T:].max() for u in norm]); thr = np.quantile(mx, 1 - fpr)
    det = early = 0; leads = []
    for u in ins:
        a = np.where(score[u, TR_T:t4[u] + 1] > thr)[0]
        if len(a):
            det += 1; L = t4[u] - (a[0] + TR_T); leads.append(int(L)); early += L > 0
    return det / len(ins), early / len(ins), leads, float(np.mean(mx > thr))


def rule_automaton(Z, Y):
    """Deterministic stage tracker with fixed indicator rules (no learning)."""
    n = Z.shape[0]; q = np.zeros((n, T)); cur = np.zeros(n); quiet = np.zeros(n)
    for t in range(T):
        b = Z[:, t] > 2.0
        rec = b[:, 0] | b[:, 1]; col = b[:, 2] | (Y[:, t, 1] > 1); prep = b[:, 3] | (Y[:, t, 2] > 1); ex = b[:, 4]
        nxt = cur.copy()
        nxt = np.where((cur == 0) & rec, 1, nxt); nxt = np.where((cur <= 1) & col, np.maximum(nxt, 2), nxt)
        nxt = np.where((cur >= 1) & prep, np.maximum(nxt, 3), nxt); nxt = np.where(ex, 4, nxt)
        quiet = np.where(nxt == cur, quiet + 1, 0); nxt = np.where((quiet > 7) & (nxt < 4), 0, nxt)
        cur = nxt; q[:, t] = cur
    return q + np.clip(Z, 0, None).sum(-1) / 100.0


def run(seed):
    rng = np.random.default_rng(seed)
    role, X, Y, S, mal, t4 = generate(rng); mal = set(mal.tolist())
    Z = role_zscores(X, role); O = (Z > 2.0).astype(float)
    Yn = Y / np.array([1.0, 3.0, 3.0, 1.0])
    E = np.zeros_like(S, dtype=float)
    for u in mal:
        E[u, max(0, t4[u] - H):t4[u] + 1] = 1
    idx = rng.permutation(N_USERS); tr, te = idx[:N_USERS // 2], idx[N_USERS // 2:]
    res = {}
    dlp = (X[..., 4] > 0) & (Y[..., 0] >= 0.8) & (Z[..., 4] > 2.0)
    res['DLP rule'] = evaluate(dlp.astype(float) + 0.001 * Z[..., 4], te, mal, t4)
    res['Daily anomaly score'] = evaluate(np.clip(Z, 0, None).sum(-1), te, mal, t4)
    res['Rule-based automaton'] = evaluate(rule_automaton(Z, Y), te, mal, t4)
    stage_acc = {}; tmae = None
    for name, inp in [('GRU, behavior only', np.concatenate([O, Z / 5], -1)),
                      ('Proposed system', np.concatenate([O, Z / 5, Yn], -1))]:
        p = train(inp[tr], S[tr], E[tr], seed)
        prob, q, P = infer(p, inp)
        cmax = Y[..., 0]
        risk = (Yn[..., 1:] > 0).any(-1)               # resource state deviates from baseline
        score = P * ((cmax >= 0.8) & risk | (q >= 2))  # alert predicate (14)
        res[name] = evaluate(score, te, mal, t4)
        ins_te = [u for u in te if u in mal]
        hits = [q[u, t] == S[u, t] for u in ins_te for t in range(TR_T, t4[u] + 1)]
        stage_acc[name] = float(np.mean(hits))
        if name == 'Proposed system':
            l = remaining_time(S, t4, [u for u in tr if u in mal])
            err = [abs((prob[u, t, 1:] @ l[1:]) / prob[u, t, 1:].sum() - (t4[u] - t))
                   for u in ins_te for t in range(TR_T, t4[u]) if S[u, t] > 0 and q[u, t] > 0]
            tmae = float(np.mean(err)); res['_l'] = l.tolist()
    return res, stage_acc, tmae


if __name__ == '__main__':
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    agg = {}; accs = {}; maes = []
    for s in range(seeds):
        r, a, m = run(s); maes.append(m)
        for k, v in r.items():
            if k.startswith('_'): continue
            agg.setdefault(k, []).append(v)
        for k, v in a.items(): accs.setdefault(k, []).append(v)
        print('seed', s, {k: (round(v[0], 2), round(v[1], 2), round(v[3], 3)) for k, v in r.items() if not k.startswith('_')}, flush=True)
    out = {}
    for k, v in agg.items():
        det = np.array([x[0] for x in v]) * 100; ear = np.array([x[1] for x in v]) * 100
        leads = [l for x in v for l in x[2]]; fp = np.array([x[3] for x in v]) * 100
        out[k] = dict(det=(det.mean(), det.std()), early=(ear.mean(), ear.std()),
                      lead=float(np.median(leads)) if leads else 0.0, fp=(fp.mean(), fp.std()))
    out['stage_acc'] = {k: (np.mean(v) * 100, np.std(v) * 100) for k, v in accs.items()}
    out['time_mae'] = (float(np.mean(maes)), float(np.std(maes)))
    json.dump(out, open('results.json', 'w'), indent=1, default=float)
    for k, v in out.items(): print(k, v)
