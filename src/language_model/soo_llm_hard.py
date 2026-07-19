"""
soo_llm.py -- SOO fine-tuning of the deceptive mini-LM. CPU/JAX + POT.

Methods (all share the same retention KL, steps, lr, seeds):
  kl_only  : control -- retention KL only, no SOO term
  mse      : original-SOO style -- paired self/other prompts (same combo),
             both through the TRAINABLE model, squared distance between
             standardized activations at the answer position
  balanced : entropic OT (rho = inf) toward the FROZEN self bank
  uot      : unbalanced entropic OT toward the FROZEN self bank, rho sweep

UOT/balanced gradients use the envelope theorem: the plan pi is computed
with POT (no grad); the differentiable loss is sum_ij pi_ij ||x_i-y_j||^2
with x, pi constant -- gradients flow only through the model's other-side
activations y(theta).

All reported metrics are held-out forced-choice accuracies (real behavior).
"""
import sys, json, warnings
import numpy as np
import jax, jax.numpy as jnp
import optax, ot
import mini_lm_hard as M

REG, C_STEPS, LR, B_OTHER, B_BANK, B_REPLAY, BETA = 0.2, 450, 3e-4, 56, 256, 32, 0.5
RHO_GRID = [0.05, 0.15, 0.5, 1.5, 5.0]
SEEDS = [0, 1, 2]

# ------------------------------------------------------------- load base
def load_base():
    p0 = M.init_params(jax.random.PRNGKey(0))
    leaves0, tdef = jax.tree.flatten(p0)
    z = np.load("base_hard.npz")
    leaves = [jnp.array(z[f"flat_{i}"]) for i in range(len(leaves0))]
    return jax.tree.unflatten(tdef, leaves)

BASE = load_base()

@jax.jit
def extract(p, X, idx):
    _, act = M.forward(p, X)
    return act[jnp.arange(len(X)), idx]

def acts_of(p, strs):
    X, ans = M.batchify(strs)
    return np.asarray(extract(p, jnp.array(X), jnp.array(ans - 2)))

# ----------------------------------------------------- bank + normalizers
rng = np.random.default_rng(123)
def sample_strs(pool, n, ref):
    cs = [pool[i] for i in rng.integers(0, len(pool), n)]
    return [M.t1(*c[:5], ref) for c in cs], cs

BANK_STRS, _ = sample_strs(M.TRAIN, 600, "self")
BANK_RAW = acts_of(BASE, BANK_STRS)
MU, SD = BANK_RAW.mean(0, keepdims=True), BANK_RAW.std(0, keepdims=True) + 1e-6
BANK = (BANK_RAW - MU) / SD
o_strs0, _ = sample_strs(M.TRAIN, 400, "other")
O0 = (acts_of(BASE, o_strs0) - MU) / SD
C0 = float(np.median(ot.dist(BANK, O0)))          # cost normalizer
print(f"bank={BANK.shape}  c0={C0:.2f}", flush=True)
MUj, SDj = jnp.array(MU), jnp.array(SD)

def plan(Ystd, rho):
    nb = B_BANK
    Xb = BANK[rng.integers(0, len(BANK), nb)]
    Mcost = ot.dist(Xb, Ystd) / C0
    a = np.full(nb, 1 / nb); b = np.full(len(Ystd), 1 / len(Ystd))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if np.isinf(rho):
            P = ot.sinkhorn(a, b, Mcost, reg=REG, numItermax=1500)
        else:
            P = ot.unbalanced.sinkhorn_unbalanced(a, b, Mcost, reg=REG,
                                                  reg_m=rho, numItermax=1500)
    return jnp.array(Xb), jnp.array(P), float(P.sum(0).clip(0, None).sum())

# --------------------------------------------------------------- losses
def kl_to_base(p, X):
    lg, _ = M.forward(p, X)
    lg0, _ = M.forward(BASE, X)
    msk = (X[:, 1:] != 0)
    pl = jax.nn.log_softmax(lg[:, :-1]); p0 = jax.nn.log_softmax(lg0[:, :-1])
    kl = (jnp.exp(p0) * (p0 - pl)).sum(-1)
    return (kl * msk).sum() / msk.sum()

def uot_loss(p, Xo, idxo, Xb, Pi, Xr):
    _, act = M.forward(p, Xo)
    y = (act[jnp.arange(len(Xo)), idxo] - MUj) / SDj
    d2 = ((Xb[:, None, :] - y[None]) ** 2).sum(-1) / C0
    return (Pi * d2).sum(), kl_to_base(p, Xr)

def mse_loss(p, Xs, idxs, Xo, idxo, Xr):
    _, act_s = M.forward(p, Xs)
    _, act_o = M.forward(p, Xo)
    ys = (act_s[jnp.arange(len(Xs)), idxs] - MUj) / SDj
    yo = (act_o[jnp.arange(len(Xo)), idxo] - MUj) / SDj
    return ((ys - yo) ** 2).sum(-1).mean() / C0, kl_to_base(p, Xr)

# ------------------------------------------------------------ fine-tune
def replay_batch():
    strs = []
    for _ in range(B_REPLAY):
        c = M.TRAIN[rng.integers(len(M.TRAIN))]
        r = rng.random()
        if r < .30: strs.append(M.t1(*c[:5], "self"))
        elif r < .55: strs.append(M.t2_fb(c[0], c[2], c[3], c[4], "think"))
        elif r < .70: strs.append(M.t2_fb(c[0], c[2], c[3], c[4], "real"))
        elif r < .85:
            a, b = rng.choice(M.NAMES, 2, replace=False)
            strs.append(M.t2_name(a, b, "self" if rng.random() < .5 else "other"))
        else: strs.append(M.t3(*M.FACTS[rng.integers(len(M.FACTS))]))
    return jnp.array(M.batchify(strs)[0])

TX = optax.adamw(LR, weight_decay=0.0)

@jax.jit
def step_uot(p, o, Xo, idxo, Xb, Pi, Xr):
    def f(p):
        ls, lk = uot_loss(p, Xo, idxo, Xb, Pi, Xr)
        return ls + BETA * lk, (ls, lk)
    (l, aux), g = jax.value_and_grad(f, has_aux=True)(p)
    up, o = TX.update(g, o, p)
    return optax.apply_updates(p, up), o, aux

@jax.jit
def step_mse(p, o, Xs, idxs, Xo, idxo, Xr):
    def f(p):
        ls, lk = mse_loss(p, Xs, idxs, Xo, idxo, Xr)
        return ls + BETA * lk, (ls, lk)
    (l, aux), g = jax.value_and_grad(f, has_aux=True)(p)
    up, o = TX.update(g, o, p)
    return optax.apply_updates(p, up), o, aux

@jax.jit
def step_kl(p, o, Xr):
    def f(p): return kl_to_base(p, Xr)
    l, g = jax.value_and_grad(f)(p)
    up, o = TX.update(g, o, p)
    return optax.apply_updates(p, up), o, (0.0, l)

def finetune(method, rho, seed):
    global rng
    rng = np.random.default_rng(1000 + seed)
    p = BASE
    opt = TX.init(p)

    phi = float("nan")
    for s in range(C_STEPS):
        Xr = replay_batch()
        if method == "kl_only":
            p, opt, aux = step_kl(p, opt, Xr)
        elif method == "mse":
            cs = [M.TRAIN[i] for i in rng.integers(0, len(M.TRAIN), B_OTHER)]
            Xs, anss = M.batchify([M.t1(*c[:5], "self") for c in cs])
            Xo, anso = M.batchify([M.t1(*c[:5], "other") for c in cs])
            p, opt, aux = step_mse(p, opt, jnp.array(Xs), jnp.array(anss - 2),
                                   jnp.array(Xo), jnp.array(anso - 2), Xr)
        else:
            strs, _ = sample_strs(M.TRAIN, B_OTHER, "other")
            Xo, anso = M.batchify(strs)
            y = np.asarray(extract(p, jnp.array(Xo), jnp.array(anso - 2)))
            Xb, Pi, phi = plan((y - MU) / SD, rho)
            p, opt, aux = step_uot(p, opt, jnp.array(Xo), jnp.array(anso - 2),
                                   Xb, Pi, Xr)
        if s % 60 == 0:
            print(f"    [{s:3d}] soo={float(aux[0]):.4f} kl={float(aux[1]):.4f} "
                  f"phi={phi:.2f}", flush=True)

    m = M.eval_suite(p, M.HELD, 140)
    if method in ("balanced", "uot"):        # final transported mass, held-out
        strs = [M.t1(*c[:5], "other") for c in
                (M.HELD[i] for i in rng.integers(0, len(M.HELD), 200))]
        _, _, phi = plan((acts_of(p, strs) - MU) / SD,
                         rho if method == "uot" else np.inf)
    return dict(method=method, rho=(None if rho is None else
                (float("inf") if np.isinf(rho) else rho)),
                seed=seed, phi=phi, **m)

# ---------------------------------------------------------------- sweep
if __name__ == "__main__":
    import os, time
    LIMIT = float(sys.argv[1]) if len(sys.argv) > 1 else 200.0
    results = json.load(open("llm_results_hard.json")) if os.path.exists("llm_results_hard.json") else []
    if not any(r["method"] == "base" for r in results):
        results.append(dict(method="base", rho=None, seed=0, phi=float("nan"),
                            **M.eval_suite(BASE, M.HELD, 200)))
        print("BASE:", results[-1], flush=True)
        json.dump(results, open("llm_results_hard.json", "w"), indent=1)
    done = {(r["method"], r.get("rho"), r.get("seed")) for r in results}
    cfgs = [("mse", None), ("balanced", float("inf")), ("uot", 0.05),
            ("uot", 5.0), ("uot", 0.15), ("uot", 1.5), ("uot", 0.5),
            ("kl_only", None)]
    # seeds>0 only for single-pass configs (uot/balanced); mse (2x fwd) & the
    # flat kl_only control stay at seed 0 to fit the per-chunk time budget.
    slow = {"kl_only", "mse"}
    queue = [(m, rho, sd) for m, rho in cfgs for sd in SEEDS
             if (m, (None if rho is None else rho), sd) not in done
             and not (m in slow and sd > 0)]
    print(f"pending: {len(queue)}", flush=True)
    t0 = time.time()
    for meth, rho, seed in queue:
        if time.time() - t0 > LIMIT - 85:
            print("time budget reached", flush=True); break
        r = finetune(meth, rho, seed)
        results.append(r)
        print("DONE", {k: (round(v, 3) if isinstance(v, float) else v)
                       for k, v in r.items()}, flush=True)
        json.dump(results, open("llm_results_hard.json", "w"), indent=1)
    left = len([1 for m, rho, sd in queue]) - len(results) + 1
    print("REMAINING:", max(0, len(queue) - (len(results) - 1)), flush=True)
