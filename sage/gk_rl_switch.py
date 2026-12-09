"""Learned switching baseline for the keeper's decision (reviewer request): a policy trained with PPO that reads the
visible state (ball position and speed, players, who has the ball) and picks, every 0.4 s, one of the SAME four
behaviours the imagining selector chooses from. No rollouts, no card models at decision time.

Two variants:
  rl_ref    trained on the reference generic keeper only; does not see the card
  rl_card   trained on generic keepers drawn at random; the five card numbers are part of its input

Same simulator, situations and observation features (gk_selector_plus.feat) as the selector.

  train:  gk_rl_switch.py train --out W.npz [--card] [--iters 150] [--episodes 4096] [--procs 15]
  eval:   gk_rl_switch.py eval --rl-ref A.npz --rl-card B.npz -- <arguments of gk_subbuteo.py>
"""
import argparse, json, math, os, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import gk_situations
import gk_subbuteo as S
from gk_selector_plus import feat
from gk_situations import Situation

CANDS = S.Sage.CANDS
REF = dict(speed=1.0, reach=1.0, q=0.95, p_fall=0.03, kick=1.0)
REF_RHO = 0.6
V0 = (0.6, 0.5, 0.9)      # measured walk of the reference keeper (as in gk_subbuteo)
PERIOD = 0.4
NCARD = 5


def configure(cap, rho):
    """Same globals as gk_subbuteo.main() sets for --cap ... --p-reb ... --def-active (idempotent)."""
    S.CAP = dict(cap)
    sp = float(cap.get("speed", 1.0))
    S.V_FWD, S.V_BACK, S.V_LAT = V0[0] * sp, V0[1] * sp, V0[2] * sp
    S.KICK_MULT = float(cap.get("kick", 1.0))
    S.P_REB = float(rho)
    gk_situations.DEF_ACTIVE = True
    S.MOVE_ALL, S.REBOUND = True, True


_MEAS = {}


def configure_measured(tag, rho):
    """A measured keeper (as gk_subbuteo --save-model TAG --p-reb RHO --def-active)."""
    S.CAP, S.SAVE_TAG, S.KICK_MULT, S.P_REB = None, tag, 1.0, float(rho)
    S.V_FWD, S.V_BACK, S.V_LAT = V0
    gk_situations.DEF_ACTIVE = True
    S.MOVE_ALL, S.REBOUND = True, True
    if tag not in _MEAS:
        _MEAS[tag] = S.make_model()
    return _MEAS[tag]


def draw_card(r):
    """A generic keeper inside the range of the 13 keepers of the paper."""
    cap = dict(speed=float(math.exp(r.uniform(math.log(0.5), math.log(2.0)))), reach=float(r.uniform(0.6, 1.4)), q=0.95,
               p_fall=float(r.uniform(0.0, 0.2)), kick=float(r.uniform(0.5, 1.33)))
    return cap, float(r.uniform(0.0, 1.0))


def forward(W, x):
    """Actor MLP in numpy: tanh hidden layers, logits out. W = dict of arrays from the trainer."""
    h = (x - W["mu"]) / W["sd"]
    i = 0
    while f"w{i + 1}" in W:
        h = np.tanh(W[f"w{i}"] @ h + W[f"b{i}"])
        i += 1
    return W[f"w{i}"] @ h + W[f"b{i}"]


class RLSwitch:
    """Keeper policy for gk_subbuteo.simulate. Greedy when playing, sampling (and logging) when training."""
    name = "rl"
    W, USE_CARD, TRAIN = None, False, False

    def reset(self):
        self.cur, self.t_next, self.log = 0, 0.0, []
        self.n_plan = self.n_skip = 0

    def act(self, o, sim=None):
        if sim is not None and o["t"] >= self.t_next:
            self.t_next = o["t"] + PERIOD
            f = np.asarray(feat(o, sim["sit"]), np.float32)
            bv = np.asarray(sim["bv"], float)
            sg = 1.0 if o["ball"][1] >= 0 else -1.0
            f = np.concatenate([f[:-NCARD], [bv[0], sg * bv[1]], np.eye(len(CANDS))[self.cur], f[-NCARD:] if self.USE_CARD else []]).astype(np.float32)
            if self.W is None:                      # no weights yet: uniform (first batch, to fit the normaliser)
                p = np.full(len(CANDS), 1.0 / len(CANDS))
            else:
                z = forward(self.W, f)
                z = z - z.max()
                p = np.exp(z) / np.exp(z).sum()
            if self.TRAIN:
                r = np.random.RandomState((int(o["t"] * 1000) * 2654435761 + 97 * sim["seed"] + self.SALT) % (2 ** 32))
                a = int(r.choice(len(CANDS), p=p))
                self.log.append((f, a, float(np.log(p[a] + 1e-12))))
            else:
                a = int(np.argmax(p))
            self.cur = a
        c = CANDS[self.cur]
        return (np.array(o["ball"][:2]) if c[1] is None else S.bob_pose(o["ball"], o["half_w"], max_x=c[1])), c[0]


class RLRef(RLSwitch):
    name, USE_CARD = "rl_ref", False


class RLCard(RLSwitch):
    name, USE_CARD = "rl_card", True


def _episode(args):
    seed, e, W, use_card, multi, meas = args
    r = np.random.RandomState((seed * 7919 + e * 104729 + 3) % (2 ** 32))
    u = tuple(float(x) for x in r.rand(9))
    if meas:
        model = configure_measured(*meas)
    else:
        cap, rho = draw_card(r) if multi else (REF, REF_RHO)
        configure(cap, rho)
        model = S.make_model()
    pol = RLSwitch()
    pol.W, pol.USE_CARD, pol.TRAIN, pol.SALT = W, use_card, True, seed
    pol.reset()
    out = S.simulate(Situation(seed, 0, e, kind_p=None, move_all=True), pol, model, u, seed=e, t_max=12.0)
    return pol.log, float(out["goal"])


def train(a):
    import torch
    torch.set_num_threads(4)
    torch.manual_seed(a.seed)
    W, net, opt, hist = None, None, None, []
    t0 = time.time()
    with Pool(a.procs) as pool:
        for it in range(a.iters):
            seed = 100000 + a.seed * 1000 + it            # never the evaluation seeds (20, 77, ...)
            res = pool.map(_episode, [(seed, e, W, a.card, a.card, (a.save_model, a.p_reb) if a.save_model else None) for e in range(a.episodes)], chunksize=32)
            X = np.array([f for lg, _ in res for f, _, _ in lg], np.float32)
            A = np.array([x for lg, _ in res for _, x, _ in lg], np.int64)
            LP = np.array([x for lg, _ in res for _, _, x in lg], np.float32)
            R = np.array([-g for lg, g in res for _ in lg], np.float32)
            goals = float(np.mean([g for _, g in res]))
            if net is None:
                mu, sd = X.mean(0), X.std(0) + 1e-3
                d = X.shape[1]
                mk = lambda out: torch.nn.Sequential(torch.nn.Linear(d, a.hidden), torch.nn.Tanh(), torch.nn.Linear(a.hidden, a.hidden),  # noqa: E731
                                                     torch.nn.Tanh(), torch.nn.Linear(a.hidden, out))
                net, crit = mk(len(CANDS)), mk(1)
                opt = torch.optim.Adam(list(net.parameters()) + list(crit.parameters()), lr=a.lr)
                tmu, tsd = torch.tensor(mu), torch.tensor(sd)
            xs, as_, lps, rs = (torch.tensor(X) - tmu) / tsd, torch.tensor(A), torch.tensor(LP), torch.tensor(R)
            with torch.no_grad():
                adv = rs - crit(xs).squeeze(1)
                adv = (adv - adv.mean()) / (adv.std() + 1e-6)
            if it > 0:                                    # the first batch was collected with the uniform policy
                n = len(xs)
                for _ in range(a.epochs):
                    perm = torch.randperm(n)
                    for i in range(0, n, a.batch):
                        j = perm[i:i + a.batch]
                        dist = torch.distributions.Categorical(logits=net(xs[j]))
                        ratio = torch.exp(dist.log_prob(as_[j]) - lps[j])
                        pl = -torch.min(ratio * adv[j], torch.clamp(ratio, 1 - a.clip, 1 + a.clip) * adv[j]).mean()
                        vl = ((crit(xs[j]).squeeze(1) - rs[j]) ** 2).mean()
                        loss = pl + 0.5 * vl - a.ent * dist.entropy().mean()
                        opt.zero_grad(); loss.backward()
                        torch.nn.utils.clip_grad_norm_(list(net.parameters()) + list(crit.parameters()), 1.0)
                        opt.step()
            else:                                         # fit the critic only
                for _ in range(20):
                    vl = ((crit(xs).squeeze(1) - rs) ** 2).mean()
                    opt.zero_grad(); vl.backward(); opt.step()
            lin = [m for m in net if isinstance(m, torch.nn.Linear)]
            W = dict(mu=mu, sd=sd, **{f"w{i}": m.weight.detach().numpy().copy() for i, m in enumerate(lin)},
                     **{f"b{i}": m.bias.detach().numpy().copy() for i, m in enumerate(lin)})
            use = np.bincount(A, minlength=len(CANDS)) / len(A)
            hist.append(goals)
            print(f"iter {it:3d}  goals/100 {100 * goals:5.1f}  (mean of last 10: {100 * np.mean(hist[-10:]):5.1f})  decisions {len(X)}  "
                  f"use {np.round(use, 2).tolist()}  {time.time() - t0:5.0f}s", flush=True)
            if (it + 1) % 10 == 0 or it == a.iters - 1:
                np.savez(a.out, use_card=a.card, hist=np.array(hist), **W)
    print("written", a.out)


def load(path, cls):
    z = np.load(path)
    cls.W = {k: z[k] for k in z.files if k not in ("use_card", "hist")}
    assert bool(z["use_card"]) == cls.USE_CARD, path
    S.POLICIES[cls.name] = cls


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--out", required=True); t.add_argument("--card", action="store_true")
    t.add_argument("--iters", type=int, default=150); t.add_argument("--episodes", type=int, default=4096)
    t.add_argument("--procs", type=int, default=15); t.add_argument("--seed", type=int, default=0)
    t.add_argument("--hidden", type=int, default=128); t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--epochs", type=int, default=4); t.add_argument("--batch", type=int, default=4096)
    t.add_argument("--clip", type=float, default=0.2); t.add_argument("--ent", type=float, default=0.01)
    t.add_argument("--save-model", default=None, help="train on a measured keeper (fsm, e3v7c) instead of the reference generic one")
    t.add_argument("--p-reb", type=float, default=0.5)
    e = sub.add_parser("eval")
    e.add_argument("--rl-ref", default=None); e.add_argument("--rl-card", default=None)
    e.add_argument("--rl", nargs="*", default=[], help="more learned policies, as name=weights.npz")
    e.add_argument("--novel", default=None, choices=("none", "A", "B", "R"), help="opponents never planned or trained against (gk_novel); none = patch installed, known opponents")
    e.add_argument("rest", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    if a.cmd == "train":
        return train(a)
    if a.rl_ref:
        load(a.rl_ref, RLRef)
    if a.rl_card:
        load(a.rl_card, RLCard)
    for item in a.rl:
        nm, path = item.split("=")
        load(path, type(nm, (RLSwitch,), dict(name=nm, USE_CARD=bool(np.load(path)["use_card"]))))
    if a.novel:
        import gk_novel
        gk_novel.install(gk_novel.SETS[a.novel])
        # wider prior of Table III: NO_LOB=1 leaves the lob out of the styles the selector imagines
        prior = tuple(n for n in gk_novel.NOVEL if not (os.environ.get("NO_LOB") and n == "lob"))
        S.POLICIES["sage_wide"] = type("SageWide", (S.Sage,), dict(name="sage_wide", BIAS=dict(novel_prior=prior, novel_p=0.6)))
    sys.argv = [sys.argv[0]] + [x for x in a.rest if x != "--"]
    S.main()


if __name__ == "__main__":
    main()
