"""Threat left by a save: probability that the ball, where the save leaves it, becomes a goal.
  threat = P(an opponent plays it first) * P(it scores from there)
P(first): race to the ball of every opponent against the nearest team-mate and the keeper (more opponents near the
ball = more chances that one wins it). P(scores): the opponent shoots at the part of the goal mouth that is not
covered by a team-mate standing in the lane, against the keeper where it is (measured save model).
Rebound spots come from the physics shots of each skill (ball at the end of the episode, relative to the keeper).
Usage: gk_threat.py --n 1000 --skill name=file1.jsonl,file2.jsonl [--skill name@cmd=...] ..."""
import argparse, copy, json, math
from multiprocessing import Pool
import numpy as np
import gk_situations
import gk_subbuteo as S
from gk_situations import BALL_R, BLOCK_R_DEF, FIELD_L, FIELD_W

NEAR = 2.5


def threat(sit, k, rp, model, p_fall, t_keeper=None):
    if rp[0] < 0.0 or rp[0] > FIELD_L or abs(rp[1]) > FIELD_W / 2:      # out of play
        return 0.0, dict(n_near=0, lane=0.0, first=0.0, shot=0.0)
    opp = [a for a in sit.agents if a.team == "opp"]
    mate = [a for a in sit.agents if a.team == "mate"]
    tt = lambda a: float(np.linalg.norm(a.p - rp)) / max(a.speed, 0.4) + 0.3  # noqa: E731
    t_k = float(np.linalg.norm(rp - k)) / S.V_FWD + S.T_KEEPER_READY if t_keeper is None else t_keeper   # t_keeper: time the keeper needs to clear it
    t_def = min([tt(a) for a in mate] + [t_k])
    p_not = 1.0
    for a in opp:
        p_not *= 1.0 - 1.0 / (1.0 + math.exp(-(t_def - tt(a)) / 0.25))
    p_first = 1.0 - p_not
    n_near = sum(float(np.linalg.norm(a.p - rp)) < NEAR for a in opp)
    # shooting lane: aim points across the mouth that no team-mate covers; the shooter takes the best one
    best, n_open, aims = 0.0, 0, np.linspace(-(sit.half_w - 0.15), sit.half_w - 0.15, 9)
    for ay in aims:
        g = np.array([0.0, ay]); seg = g - rp; L = float(np.linalg.norm(seg))
        blocked = False
        for m in mate:
            s = float((m.p - rp) @ seg) / (L * L)
            if 0.05 < s < 0.98 and float(np.linalg.norm(rp + s * seg - m.p)) < BLOCK_R_DEF:
                blocked = True; break
        if blocked:
            continue
        n_open += 1
        xk = k[0] + S.HAND_X
        if rp[0] <= xk:
            pg = 1.0
        else:
            s = (rp[0] - xk) / rp[0]
            yk = rp[1] + s * (ay - rp[1])
            pg = model.p_goal(abs(yk - k[1]), BALL_R, s * L / 4.0)
        best = max(best, pg)
    p_shot = p_fall + (1.0 - p_fall) * best if n_open else 0.0
    return p_first * p_shot, dict(n_near=n_near, lane=n_open / len(aims), first=p_first, shot=p_shot)


def load_bank(files):
    out = []
    for f in files:
        for line in open(f):
            r = json.loads(line)
            g = r.get("sig")
            if r["out"] != "SAVE" or g is None:
                continue
            side = 1.0 if g["p"][1] - g["ry"] >= 0 else -1.0       # the side the shot came from
            out.append(((r["ball"][0] - g["rx"]), side * (r["ball"][1] - g["ry"]), r.get("clear_cmd", 0.0) * side))
    return np.array(out)


_CAP = []


def _work(args):
    seed, e = args
    global _CAP
    _CAP = []
    orig = S._resolve_shot

    def hook(out, sit, model, k, down, p, v, u):
        r = orig(out, sit, model, k, down, p, v, u)
        if out.get("end") != "tiro_fuori" and down <= 0 and v[0] < -1e-3:
            _CAP.append((copy.deepcopy(sit), k.copy(), float(np.sign(p[1] - k[1]) or 1.0), 1.0 - min(1.0, out.get("p_goal", 0.0))))
        return r
    S._resolve_shot = hook
    sit = S.Situation(seed, 0, e, move_all=True)
    S.simulate(sit, S.Line(), MODEL, None, seed=e, t_max=S.T_MAX)
    S._resolve_shot = orig
    res = {}
    for sit_, k, side, w in _CAP[:1]:
        for name, groups in BANKS.items():     # groups: list of rebound banks, one per command; the keeper picks one
            vals = []
            for B in groups:
                th = [threat(sit_, k, np.array([k[0] + dx, k[1] + side * dy]), MODEL, MODEL.p_fall,
                             t_keeper=(None if T_CLEAR is None else S.T_KEEPER_READY + max(0.0, float(np.hypot(dx, dy)) - 0.4) / T_CLEAR[0] + T_CLEAR[1]))
                      for dx, dy, _ in B]
                vals.append((float(np.mean([t[0] for t in th])), {q: float(np.mean([t[1][q] for t in th])) for q in ("n_near", "lane", "first", "shot")}))
            res[name] = min(vals, key=lambda x: x[0]) + (w,)
    return e, res


MODEL, BANKS = None, {}
T_CLEAR = None     # (approach speed m/s, line-up and swing s): the keeper is safe only once it has kicked the ball away


def main():
    global MODEL, BANKS, T_CLEAR
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--skill", action="append", default=[], help="name=a.jsonl,b.jsonl ; name with ':dir' = split by clear_cmd, keeper picks")
    ap.add_argument("--out", default=None)
    ap.add_argument("--save-model", default="e3v7c", help="measured keeper card (save_s*_<tag>.jsonl)")
    ap.add_argument("--t-ready", type=float, default=None, help="time before the keeper can go for the ball (s)")
    ap.add_argument("--cap", default=None, help="generic keeper card (as gk_subbuteo --cap): the danger is computed for this keeper")
    ap.add_argument("--t-clear", type=float, nargs=2, default=None, help="keeper time = ready + distance / v + t_kick (measured: 0.30 1.76)")
    a = ap.parse_args()
    T_CLEAR = a.t_clear
    gk_situations.DEF_ACTIVE = True
    if a.t_ready is not None:
        S.T_KEEPER_READY = a.t_ready
    if a.cap:   # the danger depends on the keeper: how fast it gets to the ball, how well it saves the second shot
        S.CAP = json.loads(a.cap)
        sp = float(S.CAP.get("speed", 1.0))
        S.V_FWD, S.V_BACK, S.V_LAT = S.V_FWD * sp, S.V_BACK * sp, S.V_LAT * sp
        MODEL = S.ParamSave(R=S.CAP.get("reach", 0.9), q=S.CAP.get("q", 0.95), p_fall=S.CAP.get("p_fall", 0.0))
        print("card:", S.CAP)
    else:
        MODEL = S.SaveModel(a.save_model)
    for sp in a.skill:
        name, files = sp.split("=")
        B = load_bank(files.split(","))
        if name.endswith(":dir"):
            name = name[:-4]
            BANKS[name] = [B[B[:, 2] == c] for c in sorted(set(B[:, 2])) if (B[:, 2] == c).sum() >= 10]
        else:
            BANKS[name] = [B]
        print(f"{name}: {len(B)} saves, ball left at dx median {np.median(B[:, 0]):.2f} m, |dy| median {np.median(np.abs(B[:, 1])):.2f} m, groups {len(BANKS[name])}")
    with Pool(a.procs) as pool:
        R = dict(pool.imap_unordered(_work, [(a.seed, e) for e in range(a.n)], chunksize=8))
    es = [e for e in sorted(R) if R[e]]
    print(f"\n{len(es)} situations with a shot on target (of {a.n}); values weighted by the probability that the shot is saved")
    print("skill".ljust(18) + "threat x100   opp near   lane open   opp first   scores")
    rs = np.random.RandomState(0)
    W = np.array([R[e][next(iter(BANKS))][2] for e in es])
    T = {}
    for name in BANKS:
        t = np.array([R[e][name][0] for e in es]); T[name] = t
        c = {q: np.average([R[e][name][1][q] for e in es], weights=W) for q in ("n_near", "lane", "first", "shot")}
        print(f"{name:18s}{100 * np.average(t, weights=W):8.1f}{c['n_near']:11.2f}{100 * c['lane']:10.0f}%{100 * c['first']:11.0f}%{100 * c['shot']:8.0f}%")
    names = list(BANKS)
    for i, x in enumerate(names):
        for y in names[:i]:
            d = (T[x] - T[y]) * W
            bs = np.sort([d[rs.randint(0, len(d), len(d))].sum() / W.sum() for _ in range(2000)])
            print(f"  {x} - {y}: {100 * d.sum() / W.sum():+.1f} [{100 * bs[50]:+.1f}, {100 * bs[1949]:+.1f}]")
    if a.out:
        json.dump({str(e): {n_: [R[e][n_][0], R[e][n_][1], R[e][n_][2]] for n_ in R[e]} for e in es}, open(a.out, "w"))


if __name__ == "__main__":
    main()
