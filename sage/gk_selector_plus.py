"""Extensions of the selector (same simulator and situations as gk_subbuteo.py):
  sage_k30      more imagined futures
  sage_fine     more depths to choose from
  sage_def      the keeper also tells the defenders what to do first (shooting lane / mark the free attackers)
  sage_oracle*  the same choices made knowing the opponents' true intentions (upper bound for a better predictor)
  sage_learn    learned selector: regressors of the goal probability of each choice from the visible state and the card
Run like gk_subbuteo.py; extra modes: --collect N (training data for sage_learn), --learn-model PKL."""
import copy, json, math, pickle, sys
from pathlib import Path
import numpy as np
import gk_subbuteo as S
from gk_subbuteo import Sage, _Fixed, simulate, GOAL_AREA_L

BASE = (("linea", 0.45), ("area", GOAL_AREA_L), ("esce", 3.0), ("palla", None))
FINE = (("linea", 0.45), ("area", GOAL_AREA_L), ("esce2", 2.0), ("esce", 3.0), ("esce4", 4.5), ("palla", None))


class SageX(Sage):
    name = "sage_x"
    CANDS, DEFM, ORACLE, KX = BASE, ("lane",), False, 10

    def __init__(self):
        super().__init__(K=self.KX)
        self.combo = [(c, m) for m in self.DEFM for c in self.CANDS]

    def values(self, o, sim):
        if self.ORACLE:
            hyps = [sim["sit"]]
        else:
            rng = np.random.RandomState(int(o["t"] * 1000) + 17 * sim["seed"])
            hyps = [sim["sit"].hypothesis(rng, pos_sigma=0.10, bias=self.BIAS) for _ in range(self.K)]
        val = []
        for c, m in self.combo:
            v = []
            for h in hyps:
                h2 = copy.deepcopy(h)
                h2.def_mode = m
                v.append(simulate(h2, _Fixed(c), sim["model"], None, keeper0=o["keeper"], down0=o["down"], bp0=sim["bp"], bv0=sim["bv"])["p_goal"])
            val.append(float(np.mean(v)))
        return val

    def choose(self, val):
        best = int(np.argmin(val))
        if val[best] < val[self.cur] - self.margin:
            self.cur = best

    def act(self, o, sim=None):
        if sim is not None and o["t"] >= self.t_next:
            self.t_next = o["t"] + self.period
            self.n_plan += 1
            self.choose(self.values(o, sim))
        c, m = self.combo[self.cur]
        if sim is not None:
            sim["sit"].def_mode = m
        return self._target(o, c), c[0]


class SageTeam(SageX):
    """The keeper also gives each defender a task. Alternating choice: the assignment given the keeper's behaviour,
    then the keeper's behaviour given the assignment."""
    name = "sage_team"

    def reset(self):
        super().reset()
        self.asg = None

    def _val(self, hyps, o, sim, c, asg):
        v = []
        for h in hyps:
            h2 = copy.deepcopy(h)
            h2.def_assign = asg
            v.append(simulate(h2, _Fixed(c), sim["model"], None, keeper0=o["keeper"], down0=o["down"], bp0=sim["bp"], bv0=sim["bv"])["p_goal"])
        return float(np.mean(v))

    def act(self, o, sim=None):
        if sim is not None and o["t"] >= self.t_next:
            import itertools
            self.t_next = o["t"] + self.period
            self.n_plan += 1
            sit = sim["sit"]
            if self.ORACLE:
                hyps = [sit]
            else:
                rng = np.random.RandomState(int(o["t"] * 1000) + 17 * sim["seed"])
                hyps = [sit.hypothesis(rng, pos_sigma=0.10, bias=self.BIAS) for _ in range(self.K)]
            nd = sum(a.team == "mate" and a.role in ("back", "defender") for a in sit.agents)
            keys = list(sit.def_tasks(np.asarray(sim["bp"], float)[:2]))
            if self.asg is not None and any(k not in keys for k in self.asg):
                self.asg = None
            if nd and sit.def_active:
                opts = [None] + [p for p in itertools.product(keys, repeat=nd)
                                 if len({k for k in p if k != "back"}) == sum(k != "back" for k in p)]
                c = self.CANDS[self.cur]
                va = [self._val(hyps, o, sim, c, a_) for a_ in opts]
                cur = va[opts.index(self.asg)] if self.asg in opts else va[0]
                b = int(np.argmin(va))
                if va[b] < cur - self.margin:
                    self.asg = opts[b]
            val = [self._val(hyps, o, sim, c, self.asg) for c in self.CANDS]
            best = int(np.argmin(val))
            if val[best] < val[self.cur] - self.margin:
                self.cur = best
            sit.def_assign = self.asg
        c = self.CANDS[self.cur]
        return self._target(o, c), c[0]


def mk(nm, **kw):
    return type(nm, (SageX,), dict(name=nm, **kw))


# ------------------------------------------------------------------ learned selector
def card_vec():
    c = S.CAP or {}
    return [c.get("speed", 1.0), c.get("reach", 0.9), c.get("p_fall", 0.0), c.get("kick", 1.0), S.P_REB]


def feat(o, sit):
    """Visible state, mirrored so that the ball is on the left (y >= 0). The same information the imagining selector
    copies into its hypotheses: positions, who has the ball, who is running at it, who is waiting for a pass."""
    b = np.asarray(o["ball"], float)
    sg = 1.0 if b[1] >= 0 else -1.0
    m = lambda p: [float(p[0]), float(sg * p[1])]  # noqa: E731
    k = o["keeper"]
    own = sit.owner
    f = m(b) + m(k) + [float(o["down"] > 0), float(o["down"]), sit.half_w, float(o["ball_speed"]),
                       float(own is not None and own.team == "opp"), float(own.speed) if own is not None else 0.0,
                       min(o["t_gk"], 20.0), min(o["t_mate"], 20.0), min(o["t_opp"], 20.0), float(o["defenders_between"]),
                       float(o["teammate_covers"]), float(sit.passed), float(sit.shot_done)]
    rc = sit.receiver
    f += (m(rc.p) + [1.0]) if rc is not None else [20.0, 0.0, 0.0]
    opps = sorted([a for a in sit.agents if a.team == "opp" and a is not own], key=lambda a: float(np.linalg.norm(a.p)))
    for i in range(3):
        f += (m(opps[i].p) + [opps[i].speed, float(np.linalg.norm(opps[i].p - b[:2])), float(opps[i].role == "chaser")]) if i < len(opps) \
            else [20.0, 0.0, 0.0, 20.0, 0.0]
    mates = sorted([a for a in sit.agents if a.team == "mate"], key=lambda a: float(np.linalg.norm(a.p - b[:2])))
    for i in range(3):
        f += (m(mates[i].p) + [mates[i].speed, float(mates[i].role == "chaser")]) if i < len(mates) else [20.0, 0.0, 0.0, 0.0]
    return f + card_vec()


COMBO_L = [(c, m) for m in ("lane", "mark") for c in BASE]


class Collector(SageX):
    """Plays with the true-intention values (epsilon-greedy) and logs (features, value of every choice)."""
    name = "collect"
    CANDS, DEFM, ORACLE = BASE, ("lane", "mark"), True
    EPS, MODEL = 0.3, None

    def reset(self):
        super().reset()
        self.log = []

    def act(self, o, sim=None):
        if sim is not None and o["t"] >= self.t_next:
            self.t_next = o["t"] + self.period
            val = self.values(o, sim)
            self.log.append((feat(o, sim["sit"]), val))
            r = np.random.RandomState(int(o["t"] * 977) + 31 * sim["seed"])
            if self.MODEL is not None and r.rand() > self.EPS:
                self.choose(list(predict(self.MODEL, feat(o, sim["sit"]))))
            elif r.rand() < self.EPS:
                self.cur = int(r.randint(len(self.combo)))
            else:
                self.choose(val)
        c, m = self.combo[self.cur]
        if sim is not None:
            sim["sit"].def_mode = m
        return self._target(o, c), c[0]


def predict(model, f):
    return model.predict(np.asarray(f, float)[None])[0]


class SageLearn(SageX):
    name = "sage_learn"
    CANDS, DEFM = BASE, ("lane", "mark")
    PKL, _MODEL, NCOMBO = None, None, 8

    def __init__(self):
        super().__init__()
        self.combo = self.combo[: self.NCOMBO]

    def values(self, o, sim):
        cls = type(self)
        if cls._MODEL is None:
            cls._MODEL = pickle.load(open(cls.PKL, "rb"))
        return list(predict(cls._MODEL, feat(o, sim["sit"]))[: self.NCOMBO])


class MultiReg:
    def __init__(self, ms): self.ms = ms
    def predict(self, X): return np.stack([m.predict(X) for m in self.ms], 1)


S.POLICIES.update({
    "sage_k30": mk("sage_k30", KX=30),
    "sage_fine": mk("sage_fine", CANDS=FINE),
    "sage_def": mk("sage_def", DEFM=("lane", "mark")),
    "sage_fine_def": mk("sage_fine_def", CANDS=FINE, DEFM=("lane", "mark")),
    "sage_oracle": mk("sage_oracle", ORACLE=True),
    "sage_oracle_fine": mk("sage_oracle_fine", ORACLE=True, CANDS=FINE),
    "sage_oracle_def": mk("sage_oracle_def", ORACLE=True, DEFM=("lane", "mark")),
    "sage_oracle_fine_def": mk("sage_oracle_fine_def", ORACLE=True, CANDS=FINE, DEFM=("lane", "mark")),
    "sage_team": SageTeam,
    "sage_oracle_team": type("sage_oracle_team", (SageTeam,), dict(name="sage_oracle_team", ORACLE=True)),
    "sage_learn": SageLearn,
    "sage_learn_nodef": type("sage_learn_nodef", (SageLearn,), dict(name="sage_learn_nodef", NCOMBO=4)),
})


# ------------------------------------------------------------------ training data: random cards
def _cwork(args):
    seed, e, model_pkl = args
    r = np.random.RandomState((seed * 1009 + e * 7) % (2 ** 32))
    cap = dict(speed=float(r.uniform(0.5, 2.0)), reach=float(r.uniform(0.6, 1.4)), q=0.95, p_fall=float(r.uniform(0.0, 0.2)),
               kick=float(r.uniform(0.5, 1.33)))
    S.CAP, S.P_REB, S.KICK_MULT = cap, float(r.uniform(0.0, 1.0)), cap["kick"]
    S.V_FWD, S.V_BACK, S.V_LAT = 0.6 * cap["speed"], 0.5 * cap["speed"], 0.9 * cap["speed"]
    model = S.ParamSave(R=cap["reach"], q=0.95, p_fall=cap["p_fall"])
    if model_pkl and Collector.MODEL is None:
        Collector.MODEL = pickle.load(open(model_pkl, "rb"))
    pol = Collector()
    pol.reset()
    u = tuple(float(x) for x in r.rand(9))
    sit = S.Situation(seed, 0, e, move_all=True)
    simulate(sit, pol, model, u, seed=e, t_max=S.T_MAX)
    return pol.log


def collect(n, seed, out, procs, model_pkl):
    from multiprocessing import Pool
    import gk_situations
    gk_situations.DEF_ACTIVE = True
    X, Y = [], []
    with Pool(procs) as pool:
        for log in pool.imap_unordered(_cwork, [(seed, e, model_pkl) for e in range(n)], chunksize=16):
            for f, v in log:
                X.append(f); Y.append(v)
    np.savez_compressed(out, X=np.array(X, np.float32), Y=np.array(Y, np.float32))
    print("scritto", out, len(X), "decisioni")


def fit(files, out):
    from sklearn.ensemble import HistGradientBoostingRegressor
    D = [np.load(f) for f in files]
    X, Y = np.concatenate([d["X"] for d in D]), np.concatenate([d["Y"] for d in D])
    n = len(X); cut = int(0.9 * n)
    ms = []
    for j in range(Y.shape[1]):
        m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.08, max_leaf_nodes=63, l2_regularization=1.0)
        m.fit(X[:cut], Y[:cut, j]); ms.append(m)
    M = MultiReg(ms)
    P = M.predict(X[cut:]); Yv = Y[cut:]
    pick = P.argmin(1)
    print(f"{n} decisioni; validazione: R2 medio {np.mean([1 - ((P[:, j] - Yv[:, j]) ** 2).mean() / Yv[:, j].var() for j in range(Y.shape[1])]):.2f}; "
          f"gol attesi scelta appresa {100 * Yv[np.arange(len(pick)), pick].mean():.1f}, migliore {100 * Yv.min(1).mean():.1f}, "
          f"sempre la prima {100 * Yv[:, 0].mean():.1f}, migliore fissa {100 * Yv.mean(0).min():.1f}")
    pickle.dump(M, open(out, "wb"))


if __name__ == "__main__":
    av = sys.argv
    if "--collect" in av:
        i = av.index("--collect")
        g = lambda k, d: av[av.index(k) + 1] if k in av else d  # noqa: E731
        collect(int(av[i + 1]), int(g("--seed", 101)), g("--out", "collect.npz"), int(g("--procs", 15)), g("--behave", None))
    elif "--fit" in av:
        i = av.index("--fit")
        fit(av[i + 2:], av[i + 1])
    else:
        if "--learn-model" in av:
            i = av.index("--learn-model")
            SageLearn.PKL = av[i + 1]
            del av[i:i + 2]
        S.main()
