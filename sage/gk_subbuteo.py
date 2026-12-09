"""SAGE "subbuteo": abstract, headless game-situation simulator for the goalkeeper's BEHAVIOUR layer.

Everybody is a point. The other players follow the scripts of gk_situations.py (hidden styles). Our keeper moves
and saves according to SKILL MODELS measured once in MuJoCo (data/skill_models/):
  * walk-to-point: forward ~0.6 m/s, backward 0.5, lateral 0.9 (walk_goto.jsonl)
  * save: P(goal | lateral offset of the crossing, height, time to arrive) by kernel regression over the
    paired MuJoCo shots (save_s*_fsm.jsonl) - perception noise is already inside these outcomes
  * recover: 5.3 s on the ground after a fall
  * clear: measured (kick_static.jsonl): the kick sends the ball away at > 2 m/s in 75% of the trials when the
    ball is 5-15 cm off its nominal spot, 0 falls, contact 0.2-0.75 s after the request. ASSUMED: 1.0 s to line
    up on the ball before kicking. An opponent that gets there during those seconds contests the ball.
Policies see NOISY positions (ball: 0.3 x the Colosseum sensor sigma, slowly varying; players: 0.1 m + 3% d).

Keeper policies decide WHERE to stand and WHEN to leave the goal; the save itself is the same for all (v0).
Paired evaluation: same situations, same random numbers, only the policy changes.

  python gk_subbuteo.py --n 2000            # goals conceded per policy, paired differences with CIs
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import gk_situations
from gk_situations import BALL_R, FIELD_L, FIELD_W, G, GOAL_AREA_L, PEN_AREA_L, PEN_AREA_W, Situation

ROOT = Path(__file__).resolve().parents[1]
MODELS = Path(os.environ.get("SAGE_MODELS", ROOT / "data" / "skill_models"))  # measured MuJoCo skill models
V_FWD, V_BACK, V_LAT = 0.6, 0.5, 0.9     # measured (walk_goto.jsonl)
T_RECOVER = 5.3                           # measured (--recover)
P_KICK, T_KICK = 0.75, 1.5              # measured success; 1.0 s line-up (assumed) + 0.5 s to contact (measured)
HAND_X = 0.15                             # the keeper meets the ball this far in front of its body
BAR_Z = 1.9


class SaveModel:
    """P(goal | dy, z, T) for the keeper's save, kernel regression on the MuJoCo outcomes."""

    def __init__(self, behaviour="fsm", h=(0.25, 0.30, 0.25)):
        X, Y, F = [], [], []
        for f in sorted(MODELS.glob(f"save_s*_{behaviour}.jsonl")):
            for line in open(f):
                r = json.loads(line)
                if r["kind"] not in (0, 3) or r["sig"] is None:
                    continue
                g = r["sig"]
                T = g["T"] if g["T"] == g["T"] else 9.0
                X.append((abs(g["cross_y"] - g["ry"]), g["cross_z"], min(T, 3.0)))
                Y.append(1.0 if r["out"] == "GOAL" else 0.0)
                F.append(1.0 if r["fell"] else 0.0)
        assert X, f"no save data for {behaviour} in {MODELS}"
        self.X, self.Y, self.F, self.h = np.array(X), np.array(Y), np.array(F), np.array(h)
        self.n, self.p_fall = len(X), float(np.mean(F))

    def p_goal(self, dy, z, T):
        d = (self.X - np.array([dy, z, min(T, 3.0)])) / self.h
        w = np.exp(-0.5 * (d * d).sum(1))
        sw = float(w.sum())
        if sw < 1e-3:                       # far outside the data: nobody saves that
            return 1.0 if dy > 1.2 or T < 0.25 else float(self.Y.mean())
        return float((w * self.Y).sum() / sw)


class ParamSave:
    """Policy-free keeper: the save is a reach that grows with the time available, not a measured policy.
    reach(T) = 0.25 m standing, up to R with a full second of warning; P(save) = q inside the reach, falling off
    over ~0.12 m; balls above 1.3 m get harder, down to half at the bar."""

    def __init__(self, R=0.9, q=0.95, p_fall=0.0):
        self.R, self.q, self.p_fall, self.n = R, q, p_fall, 0
        self.Y = np.array([0.5])

    def p_goal(self, dy, z, T):
        reach = min(self.R, 0.25 + (self.R - 0.25) * max(T - 0.2, 0.0) / 0.8)
        ps = self.q / (1.0 + math.exp((dy - reach) / 0.12))
        if z > 1.3:
            ps *= 1.0 - 0.5 * min((z - 1.3) / 0.6, 1.0)
        return 1.0 - ps


SAVE_TAG = "fsm"    # which measured keeper: save_s*_<tag>.jsonl ("fsm" = walk-and-jump with perception; "e3v7c" = final)
CAP = None          # policy-free capabilities (--cap): dict(speed, reach, q, p_fall, kick)
KICK_MULT = 1.0


def make_model():
    if CAP is None:
        return SaveModel(SAVE_TAG)
    return ParamSave(R=CAP.get("reach", 0.9), q=CAP.get("q", 0.95), p_fall=CAP.get("p_fall", 0.0))


class ExitKickModel:
    """"Come out and kick", measured in MuJoCo (exit_kick.jsonl, 200 trials): P(ball cleared) and P(fall) given
    the speed of the ball carrier, how far to the side the ball was and how far out, when the keeper set off."""

    def __init__(self, h=(0.35, 0.7, 1.2)):
        R = [json.loads(line) for line in open(MODELS / "exit_kick.jsonl")]
        self.X = np.array([(r["vb"], abs(r["y0"]), r["x0"]) for r in R], float)
        self.C = np.array([float(r["cleared"]) for r in R])
        self.F = np.array([float(r["fell"]) for r in R])
        self.h = np.array(h)

    def __call__(self, vb, lat, dist):
        d = (self.X - np.array([min(vb, 1.5), min(abs(lat), 2.0), float(np.clip(dist, 2.0, 6.0))])) / self.h
        w = np.exp(-0.5 * (d * d).sum(1))
        sw = max(float(w.sum()), 1e-9)
        pc, pf = float((w * self.C).sum() / sw), float((w * self.F).sum() / sw)
        if vb > 1.5:                       # faster than anything measured: it only gets worse
            pc *= max(0.0, 1.0 - (vb - 1.5))
        return pc, pf


_EK = None


def bob_pose(ball, half_w, max_x, min_x=0.25, R=0.6):
    """B-Human's goalkeeper spot: on the bisector of the angle ball - posts, where a reach of R closes the angle,
    not further out than max_x and not closer to the goal line than min_x."""
    b = np.array([max(float(ball[0]), min_x + 0.05), float(np.clip(ball[1], -6.5, 6.5))])
    L, Rp = np.array([0.0, half_w]) - b, np.array([0.0, -half_w]) - b
    aL, aR = math.atan2(L[1], L[0]), math.atan2(Rp[1], Rp[0])
    op = abs((aL - aR + math.pi) % (2 * math.pi) - math.pi)
    mid = aR + ((aL - aR + math.pi) % (2 * math.pi) - math.pi) / 2
    u = np.array([math.cos(mid), math.sin(mid)])
    dist = R / max(math.sin(op / 2), 1e-3)
    p = b + min(dist, float(np.linalg.norm(b))) * u
    if p[0] > max_x and abs(u[0]) > 1e-6:
        p = p + (max_x - p[0]) / u[0] * u
    if p[0] < min_x:
        p = np.array([min_x, p[1] if abs(u[0]) < 1e-6 else p[1] + (min_x - p[0]) / u[0] * u[1]])
    p[1] = float(np.clip(p[1], -half_w, half_w))
    return p


def in_keeper_area(ball, wide):
    """B-Human's 'ballInGoalkeeperArea': about the penalty area, 30 cm smaller to enter than to stay."""
    off = 0.0 if wide else -0.3
    return ball[0] < PEN_AREA_L + off and abs(ball[1]) < (PEN_AREA_W / 2 + 2.5) / 2 + 0.15 + off


# ------------------------------------------------------------------ keeper policies: obs -> (target_xy, label)
class Line:
    """Never leaves: slides along the line under the ball's bisector."""
    name = "linea"

    def reset(self): pass

    def act(self, o, sim=None):
        return bob_pose(o["ball"], o["half_w"], max_x=0.45), "linea"


class Rush:
    """Goes for the ball whenever it is in the penalty area."""
    name = "esce_sempre"

    def reset(self): pass

    def act(self, o, sim=None):
        if o["ball"][0] < PEN_AREA_L + 1.0 and abs(o["ball"][1]) < PEN_AREA_W / 2 + 1.0:
            return np.array(o["ball"][:2]), "palla"
        return bob_pose(o["ball"], o["half_w"], max_x=GOAL_AREA_L), "area"


class BHuman:
    """B-Human-style (code release 2026): bob pose up to the goal area; plays the ball when its time to reach it
    (doubled outside the keeper area, minus a stability bonus once active) beats every teammate's. No opponents."""
    name = "bhuman"

    def reset(self):
        self.active = False

    def act(self, o, sim=None):
        t = o["t_gk"] * (1.0 if in_keeper_area(o["ball"], self.active) else 2.0) - (0.6 if self.active else 0.0)
        free = o["ball_speed"] < 1.0 or o["opp_has_ball"]
        self.active = bool(free and t < o["t_mate"] and in_keeper_area(o["ball"], self.active)) if not self.active \
            else bool(free and t < o["t_mate"])
        if self.active:
            return np.array(o["ball"][:2]), "palla"
        return bob_pose(o["ball"], o["half_w"], max_x=GOAL_AREA_L), "area"


def bh26_pose(ball, half_w, min_x=0.35, base=-0.15, pos_angle=math.radians(120.0)):
    """B-Human code release 2026, Goalkeeper::calcGlobalPoseOnBobLineAndCut (PositionRoles/Goalkeeper.cpp,
    roleGoalkeeper.cfg): the line from the ball along the bisector of the ball - posts angle, cut by the line from
    the near post at positionAngle (120 deg); not beyond goalieBaseLine (-0.15 m) from the goal-area line, not
    closer than distanceToGoalLineForMinimumXValue (0.35 m) to the goal line. Our frame: goal line x = 0, field +x."""
    b = np.array([max(float(ball[0]), min_x), float(np.clip(ball[1], -6.5, 6.5))])
    L, Rp = np.array([0.0, half_w]) - b, np.array([0.0, -half_w]) - b
    aL, aR = math.atan2(L[1], L[0]), math.atan2(Rp[1], Rp[0])
    mid = aR + ((aL - aR + math.pi) % (2 * math.pi) - math.pi) / 2      # bisector, from the ball towards the goal
    rot = math.atan2(-math.sin(mid), -math.cos(mid))                   # keeper -> ball
    d1 = np.array([math.cos(rot), math.sin(rot)])
    post = np.array([0.0, half_w if rot > 0 else -half_w])
    pa = rot + (pos_angle if rot > 0 else -pos_angle)
    d2 = np.array([math.cos(pa), math.sin(pa)])
    A = np.array([[d1[0], -d2[0]], [d1[1], -d2[1]]])
    if abs(np.linalg.det(A)) < 1e-9:
        p = b.copy()
    else:
        s, _ = np.linalg.solve(A, post - b)
        p = b + s * d1
    max_x = GOAL_AREA_L + base
    if p[0] > max_x and abs(d1[0]) > 1e-9:
        p = b + (max_x - b[0]) / d1[0] * d1
    if p[0] < min_x:
        p[0] = min_x
    return p


class BHuman26:
    """B-Human code release 2026, followed line by line (tag coderelease2026, commit 8ab2b6e):
    StrategyBehaviorControl/Behavior.cpp calcTTRB / canBeActive / ballInGoalkeeperArea, Behavior.h constants,
    PositionRoles/Goalkeeper.cpp. The keeper plays the ball when its time to reach the kick pose (0.17 m behind
    the ball, facing the opponent goal) beats every teammate's; the time is doubled outside the keeper area,
    0.5 s shorter once active, +5 s while down; a keeper on the ground cannot become active. No opponents.
    Otherwise it stands on bh26_pose. Teammates' times stay straight-line to the ball (declared simplification)."""
    name = "bhuman26"
    KICK_OFF, BONUS, GETUP = 0.17, 0.5, 5.0

    def reset(self):
        self.active = False

    def act(self, o, sim=None):
        b, k = np.array(o["ball"][:2], float), np.array(o["keeper"][:2], float)
        kp = b - np.array([self.KICK_OFF, 0.0])
        db = float(np.linalg.norm(b - k))
        t = o["t_gk"] * float(np.linalg.norm(kp - k)) / db if db > 1e-6 else 0.0
        down = o.get("down", 0) > 0
        if down:
            t += self.GETUP
        if self.active:
            t -= self.BONUS
        if not in_keeper_area(o["ball"], self.active):
            t *= 2.0
        can = self.active or not down
        self.active = bool(can and t < o["t_mate"])
        if self.active:
            return b, "palla"
        return bh26_pose(o["ball"], o["half_w"]), "area"


class Sage:
    """Ours (v0): imagines K futures (hidden opponent intentions redrawn), plays each candidate behaviour through
    them with the skill models, keeps the one with the fewest expected goals. Replans every `period` s."""
    name = "sage"
    CANDS = (("linea", 0.45), ("area", GOAL_AREA_L), ("esce", 3.0), ("palla", None))

    BIAS = None

    def __init__(self, K=10, period=0.4, margin=0.03):
        self.K, self.period, self.margin = K, period, margin

    def reset(self):
        self.cur, self.t_next = 0, 0.0
        self.n_plan = self.n_skip = 0

    def _target(self, o, c):
        return np.array(o["ball"][:2]) if c[1] is None else bob_pose(o["ball"], o["half_w"], max_x=c[1])

    def act(self, o, sim=None):
        if sim is not None and o["t"] >= self.t_next:
            self.t_next = o["t"] + self.period
            self.n_plan += 1
            rng = np.random.RandomState(int(o["t"] * 1000) + 17 * sim["seed"])
            hyps = [sim["sit"].hypothesis(rng, pos_sigma=0.10, bias=self.BIAS) for _ in range(self.K)]
            val = []
            for ci, c in enumerate(self.CANDS):
                fixed = _Fixed(c)
                # each rollout advances its situation: every candidate needs its own copy of the same futures
                val.append(np.mean([simulate(copy.deepcopy(h), fixed, sim["model"], None, keeper0=o["keeper"], down0=o["down"],
                                             bp0=sim["bp"], bv0=sim["bv"])["p_goal"] for h in hyps]))
            best = int(np.argmin(val))
            if val[best] < val[self.cur] - self.margin:
                self.cur = best
        c = self.CANDS[self.cur]
        return self._target(o, c), c[0]


class Alerted:
    """Sweeper-keeper driven by an alert: ADVANCED (bob pose up to x_adv) while there is no alert, HOME (bob pose
    near the line) from the moment the alert is on. In both modes it goes for the ball with B-Human's rule
    (its time to the ball, doubled outside the keeper area, beats every teammate's).
    alert_t: episode time at which the alert switches on (None = never, -1 = from the start)."""
    name = "allerta"

    def __init__(self, alert_t=None, x_adv=2.5, x_home=0.6):
        self.alert_t, self.x_adv, self.x_home = alert_t, x_adv, x_home

    def reset(self):
        self.active = False

    def act(self, o, sim=None):
        on = self.alert_t is not None and o["t"] >= self.alert_t
        t = o["t_gk"] * (1.0 if in_keeper_area(o["ball"], self.active) else 2.0) - (0.6 if self.active else 0.0)
        free = o["ball_speed"] < 1.0 or o["opp_has_ball"]
        self.active = bool(free and t < o["t_mate"] and (self.active or in_keeper_area(o["ball"], False)))
        if self.active:
            return np.array(o["ball"][:2]), "palla"
        return bob_pose(o["ball"], o["half_w"], max_x=self.x_home if on else self.x_adv), ("casa" if on else "avanzato")


class Threshold:
    """Come out on the ball carrier only if no team-mate is goal-side or closer, and the carrier is inside the
    penalty area band; otherwise wait on the bob pose. A hand-tuned rule."""
    name = "soglia"

    def reset(self): pass

    def act(self, o, sim=None):
        b = o["ball"]
        go = (b[0] < PEN_AREA_L + THR_MARGIN and abs(b[1]) < PEN_AREA_W / 2 + 0.5 and o["defenders_between"] == 0
              and not o["teammate_covers"] and (o["opp_has_ball"] or o["ball_speed"] < 1.0))
        if go:
            return np.array(b[:2]), "palla"
        return bob_pose(b, o["half_w"], max_x=GOAL_AREA_L), "area"


THREAT_PKL = ROOT / "data" / "threat_model.pkl"
_THREAT = None


def threat(o, sit, horizon=10, bv=None):
    """Risk of conceding within `horizon` s according to the predictor trained on real SPL games
    (HumanoidGoalkeeperLab/scripts/sage_threat). Same features, in field-relative units (own goal line x = -1)."""
    global _THREAT
    if _THREAT is None:
        import pickle
        m = pickle.load(open(THREAT_PKL, "rb"))
        _THREAT = (m["models"], [str(f) for f in m["feats"]])
    models, feats = _THREAT
    HL, R_ = FIELD_L / 2, (FIELD_W / 2) / (FIELD_L / 2)
    b = np.asarray(o["ball"], float)[:2]
    bx, by = float(np.clip(b[0] / HL - 1.0, -1.2, 1.2)), float(np.clip(b[1] / (FIELD_W / 2), -1.2, 1.2))
    k = np.asarray(o["keeper"], float)
    mine = [k] + [a.p for a in sit.agents if a.team == "mate"]
    theirs = [a.p for a in sit.agents if a.team == "opp"]
    dist = lambda p: math.hypot(p[0] - b[0], p[1] - b[1]) / HL  # noqa: E731
    f = dict(ball_known=1.0, ball_x=bx, ball_y=abs(by), ball_dist_own_goal=math.hypot(bx + 1.0, by * R_),
             own_active=len(mine), opp_active=len(theirs), numeric=len(mine) - len(theirs),
             own_fallen=float(o["down"] > 0), opp_fallen=0.0,
             opp_near_ball=sum(dist(p) < 0.33 for p in theirs), own_near_ball=sum(dist(p) < 0.33 for p in mine),
             d_opp_ball=min((dist(p) for p in theirs), default=2.0), d_own_ball=min((dist(p) for p in mine), default=2.0),
             keeper_active=1.0, t_since_playing=120.0, t_since_setplay=120.0, score_diff=0.0, secs_left=0.0)
    if "defenders_between" in feats:      # v2 model: where everybody is (same definitions as parse_gc3_logs.py)
        nx = lambda p: (p[0] / HL - 1.0, p[1] / HL)  # noqa: E731  (x: own goal line at -1; y already in half-lengths)
        bn = (b[0] / HL - 1.0, b[1] / HL)
        gx, gy = -1.0 - bn[0], -bn[1]
        L2 = gx * gx + gy * gy

        def between(p):
            q = nx(p)
            px, py = q[0] - bn[0], q[1] - bn[1]
            u_ = (px * gx + py * gy) / max(L2, 1e-6)
            return L2 > 1e-6 and 0.05 < u_ < 0.95 and math.hypot(px - u_ * gx, py - u_ * gy) < 0.15
        v = np.zeros(2) if bv is None else np.asarray(bv, float)[:2] / HL
        dg = lambda p: math.hypot(*nx(p))  # noqa: E731
        dg = lambda p: math.hypot(nx(p)[0] + 1.0, nx(p)[1])  # noqa: E731
        f.update(poses_own=1.0, poses_opp=1.0, ball_vx=float(np.clip(v[0], -0.5, 0.5)), ball_vy=float(np.clip(abs(v[1]), 0, 0.5)),
                 opp_in_own_half=sum(nx(p)[0] < 0 for p in theirs), opp_in_own_third=sum(nx(p)[0] < -0.33 for p in theirs),
                 own_in_own_third=sum(nx(p)[0] < -0.33 for p in mine),
                 defenders_between=sum(between(p) for p in mine[1:]),
                 d_opp_own_goal=min((dg(p) for p in theirs), default=2.0), keeper_known=1.0, keeper_d_goal=dg(k),
                 keeper_d_ball=dist(k), opp_closer_to_ball=float(bool(theirs) and min(map(dist, theirs)) < min(map(dist, mine))),
                 own_behind_ball=sum(nx(p)[0] < bn[0] for p in mine),
                 opp_mean_x=float(np.mean([nx(p)[0] for p in theirs])) if theirs else 0.0,
                 own_mean_x=float(np.mean([nx(p)[0] for p in mine])))
    x = np.array([[float(f.get(n, 0.0)) for n in feats]])
    return float(models[horizon].predict_proba(x)[0, 1])


class LineLog(Line):
    """The waiting keeper, logging what the real-game predictor says every 0.4 s (for the ranking / duty analysis)."""
    name = "linea_log"

    def reset(self):
        self.t_next, self.log = 0.0, []

    def act(self, o, sim=None):
        if sim is not None and o["t"] >= self.t_next:
            self.t_next = o["t"] + 0.4
            self.log.append((round(o["t"], 2), round(threat(o, sim["sit"], 10, sim["bv"]), 5), round(threat(o, sim["sit"], 30, sim["bv"]), 5),
                             round(float(np.hypot(o["ball"][0], o["ball"][1])), 3)))
        return super().act(o, sim)


class SageRisk(Sage):
    """Ours + the real-game predictor: imagines the futures only while the predicted risk is above RISK_THR;
    below it the keeper holds the default position in its area (no planning, no computation)."""
    name = "sage_rischio"
    RISK_THR = 0.05
    GATE = "risk"      # "risk": the predictor; "ball": minus the distance of the ball from our goal (m)

    def act(self, o, sim=None):
        if sim is not None and o["t"] >= self.t_next:
            self.risk = threat(o, sim["sit"], 10, sim["bv"]) if self.GATE == "risk" else -float(np.hypot(o["ball"][0], o["ball"][1]))
            if self.risk < self.RISK_THR and self.cur != 3:      # never drop a run at the ball half-way
                self.t_next = o["t"] + self.period
                self.n_skip += 1
                self.cur = 1
        return super().act(o, sim)


class SageGateRisk(SageRisk):
    name = "sage_gate_risk"


class SageGateBall(SageRisk):
    name = "sage_gate_ball"
    GATE = "ball"


def _sage_with(name_, bias_):
    return type(name_, (Sage,), {"name": name_, "BIAS": bias_})


SAGE_WRONG = {
    "sage_nessuno_reagisce": dict(press="never"),          # believes no attacker shoots early under pressure
    "sage_tutti_reagiscono": dict(press="always"),
    "sage_tirano_presto": dict(shoot="early"),             # believes everybody shoots from far
    "sage_tirano_tardi": dict(shoot="late"),
    "sage_non_passano": dict(no_pass=True),                # ignores the free second attacker
    "sage_avversari_lenti": dict(speed_mult=0.7),          # underestimates everybody's speed by 30%
    "sage_avversari_veloci": dict(speed_mult=1.3),
}


class _Fixed:
    def __init__(self, c): self.c = c
    def reset(self): pass
    def act(self, o, sim=None):
        return (np.array(o["ball"][:2]) if self.c[1] is None else bob_pose(o["ball"], o["half_w"], max_x=self.c[1])), self.c[0]


# ------------------------------------------------------------------ the simulator
def _clear(out, sit, model, k, bp, u, ctx):
    """The keeper has reached the ball. Outcome from the measured exit-and-kick model. If the kick fails the ball
    stays with the attacker, who shoots from there at a keeper standing next to it (or on the ground)."""
    global _EK
    if _EK is None:
        _EK = ExitKickModel()
    pc, pf = _EK(ctx["vb"], ctx["lat"], ctx["dist"])
    pc = min(1.0, pc * (PLAN_CAP.get("kick", 1.0) if (u is None and PLAN_CAP is not None) else KICK_MULT))
    opp = [a for a in sit.agents if a.team == "opp" and a.role != "static"] or [a for a in sit.agents if a.team == "opp"]
    t_o = min((float(np.linalg.norm(a.p - bp[:2])) / max(a.speed, 0.7) for a in opp), default=float("inf"))
    contested = ctx["vb"] > 0 or t_o < 3.0          # somebody is there to punish a miss
    p_point_blank = model.p_goal(0.3, BALL_R, 0.4)
    p_goal_if_fail = (pf * 1.0 + (1.0 - pf) * p_point_blank) if contested else 0.0
    out["p_goal"] = (1.0 - pc) * p_goal_if_fail
    out["end"] = "portiere_spazza"
    out["exit"] = True
    if u is not None:
        ok = u[2] < pc
        fell = (not ok) and u[3] < pf
        out["fell"] = bool(fell)
        out["end"] = "portiere_spazza" if ok else ("uscita_fallita" if contested else "palla_persa_senza_danno")
        out["goal"] = bool((not ok) and contested and (fell or u[0] < p_point_blank))
    return out


class Noise:
    """Slowly varying observation error (Ornstein-Uhlenbeck), the same for every policy on a given situation."""

    def __init__(self, seed, n_agents, tau=0.6):
        self.r = np.random.RandomState((seed * 31337 + 11) % (2 ** 32))
        self.e = self.r.normal(0.0, 1.0, (n_agents + 1, 2))
        self.tau = tau

    def step(self, dt):
        a = math.exp(-dt / self.tau)
        self.e = a * self.e + math.sqrt(1 - a * a) * self.r.normal(0.0, 1.0, self.e.shape)


PLAN_TAG = None     # save model the selector plans with, if different from the one the situations are played with
_PM = None


PLAN_CAP = None     # cross-card test: the selector imagines with this generic card, the keeper has another one

# ------------------------------------------------------------------ safety (SafetyCard, RSS-style stopping distance)
SAFE_STOP = False   # proper response on: the keeper never moves faster than it can stop before the robot ahead
T_REACT = 0.2       # ASSUMED reaction time (s), as in the SafetyCard paper
V_CONTACT = 0.2     # m/s: slower than this a contact for the ball is game contact (orange), not an unsafe approach
BODY_R = 0.25       # m, radius of a robot (point players)


def d_stop(v):
    """Distance to come to rest from speed v: v*T_r + D95(v), D95 from the stop test of the keeper walk
    (SafetyCard, Colosseum T2: 0.25 m at 0.4 m/s, 0.7 m at 1.0 m/s, linear; proportional below 0.4 m/s)."""
    D = 0.625 * v if v < 0.4 else 0.25 + 0.75 * (v - 0.4)
    return v * T_REACT + D


def v_safe(gap):
    """Largest speed with d_stop(v) <= gap (inverse of d_stop)."""
    if gap <= 0.0:
        return 0.0
    v = gap / (T_REACT + 0.625)
    return v if v < 0.4 else (gap + 0.05) / (T_REACT + 0.75)


def gap_ahead(k, ux, uy, agents):
    """Free distance to the nearest robot in the corridor swept by the keeper along (ux, uy)."""
    g = float("inf")
    for a in agents:
        d = a.p - k
        ahead = d[0] * ux + d[1] * uy
        if ahead <= 0.0 or abs(d[0] * uy - d[1] * ux) > 2 * BODY_R:
            continue
        g = min(g, float(np.linalg.norm(d)) - 2 * BODY_R)
    return g


def _plan_model(model):
    global _PM
    if PLAN_CAP is not None:
        if _PM is None:
            _PM = ParamSave(R=PLAN_CAP.get("reach", 0.9), q=PLAN_CAP.get("q", 0.95), p_fall=PLAN_CAP.get("p_fall", 0.0))
        return _PM
    if PLAN_TAG is None:
        return model
    if _PM is None:
        _PM = SaveModel(PLAN_TAG)
    return _PM


def simulate(sit: Situation, policy, model: SaveModel, u, dt=0.05, t_max=12.0, keeper0=None, down0=0.0,
             bp0=None, bv0=None, seed=0, noise=True, trace=None):
    """Play one situation. `u` = (u_goal, u_fall) uniform numbers shared by all policies (paired), or None to
    return the expected goal probability instead of a sampled outcome (used inside Sage's imagination)."""
    k = np.array([0.3, 0.0]) if keeper0 is None else np.array(keeper0, float)
    bp = sit.ball_p.copy() if bp0 is None else np.array(bp0, float)
    bv = np.zeros(3) if bv0 is None else np.array(bv0, float)
    down = float(down0)
    out = dict(goal=False, p_goal=0.0, fell=False, end="timeout", switches=0, t_out=0.0, shot=False, beh=[], t_end=0.0)
    last = None
    ctx = dict(vb=0.0, lat=0.0, dist=3.0)     # how the keeper's run at the ball started
    n_ev = len(sit.events)
    t0 = sit.t
    nz = Noise(seed, len(sit.agents)) if (noise and u is not None) else None
    while sit.t - t0 < t_max:
        if nz is not None:      # what the keeper perceives: positions with a slowly varying error
            nz.step(dt)
            true_p = [a.p for a in sit.agents]
            d_b = float(np.linalg.norm(bp[:2] - k))
            ob = bp.copy()
            ob[:2] += 0.3 * (0.149 + 0.124 * d_b) * nz.e[0]
            for j, a in enumerate(sit.agents):
                a.p = a.p + (0.10 + 0.03 * float(np.linalg.norm(a.p - k))) * nz.e[j + 1]
            st = sit.state(k, ob, bv)
            for a, tp in zip(sit.agents, true_p):
                a.p = tp
        else:
            ob = bp.copy()
            st = sit.state(k, bp, bv)
        o = dict(st, ball=ob, keeper=k.copy(), half_w=sit.half_w, down=down, t=sit.t)
        tgt, lab = policy.act(o, None if u is None else dict(sit=sit, model=_plan_model(model), bp=ob, bv=bv, seed=seed))
        if trace is not None:
            trace.append(dict(t=sit.t, k=k.copy(), b=bp.copy(), tgt=np.asarray(tgt, float).copy(), lab=lab, down=down > 0,
                              ag=[(a.team, a.role, a.p.copy()) for a in sit.agents]))
        if lab == "palla" and last != "palla":
            ctx = dict(vb=float(sit.owner.speed) if sit.owner is not None else 0.0, lat=float(bp[1] - k[1]),
                       dist=float(np.linalg.norm(bp[:2] - k)))
        if lab != last:
            out["switches"] += last is not None
            out["beh"].append((round(sit.t, 2), lab))
            last = lab
        if down > 0:
            down -= dt
        else:
            d = np.asarray(tgt, float) - k
            n = float(np.linalg.norm(d))
            if n > 1e-6:
                ux, uy = d[0] / n, d[1] / n
                vmax = 1.0 / math.sqrt((ux / (V_FWD if ux > 0 else V_BACK)) ** 2 + (uy / V_LAT) ** 2)
                if u is None and PLAN_CAP is not None:      # imagined keeper: the speed written on the card
                    vmax *= PLAN_CAP.get("speed", 1.0) / (CAP or {}).get("speed", 1.0)
                gap = gap_ahead(k, ux, uy, sit.agents)
                vs = max(v_safe(gap), V_CONTACT)
                if SAFE_STOP:                                # proper response: slow down to the stoppable speed
                    vmax = min(vmax, vs)
                v_now = min(vmax, n / dt)
                if v_now > vs + 1e-6:                        # could not come to rest before the robot ahead
                    out["t_unsafe"] = out.get("t_unsafe", 0.0) + dt
                    out["unsafe_lab"] = out.get("unsafe_lab") or lab
                k = k + d / n * min(vmax * dt, n)
        if k[0] > GOAL_AREA_L:
            out["t_out"] += dt
        cmd = sit.step(dt, k, bp, bv)
        out["t_end"] = sit.t
        ev = [e for _, e in sit.events[n_ev:]]
        n_ev = len(sit.events)
        if "gk_won" in ev:
            return _clear(out, sit, model, k, bp, u, ctx)
        if "mate_cleared" in ev:
            out["end"] = "compagno_spazza"
            return out
        if cmd[0] == "launch":
            bp, bv = cmd[1].copy(), cmd[2].copy()
            out["blocked"] = out.get("blocked", 0) + sum(e.startswith("shot_blocked") for e in ev)
            if "shot" in ev or "shot_rushed" in ev:
                out["shot"] = True
                return _resolve_shot(out, sit, model, k, down, bp, bv, u)
        elif cmd[0] == "carry":
            bp, bv = cmd[1].copy(), cmd[2].copy()
        else:                                           # free ball (a pass, a loose ball): rolls and slows down
            sp = float(np.linalg.norm(bv[:2]))
            if sp > 0:
                bv[:2] *= max(0.0, sp - 1.0 * dt) / sp
            bp = bp + bv * dt
            bp[2], bv[2] = BALL_R, 0.0
    return out


MOVE_ALL = True     # v2: every pawn moves (gk_situations)
REBOUND = True      # v2: play goes on after a save
P_REB = 0.6         # ASSUMED: share of saves that leave the ball in play in front of the keeper (no catching skill)
CLEAR_DIR = 0.0     # >0: the keeper chooses where the rebound goes, with this success probability
ORIENT_AWARE = False   # the keeper knows that an opponent must face our goal before shooting a loose ball (with --orient)
T_KEEPER_READY = 0.6   # s before the keeper can go for the ball after a save on its feet
REB_BANK = None        # measured rest points (dx, dy) of the ball after a save, relative to the keeper (--reb-bank)
KICK_AWAY = None       # (v_k, t_k): the keeper secures a rebound only once it has kicked it away (--kick-away)
THR_MARGIN = 1.5       # Threshold rule: how far beyond the penalty area it still comes out (m)


def _reb_point(k, a, b):
    """Where the ball lies after a save: drawn from the measured rest points of the skill, or 1-2.5 m ahead."""
    if REB_BANK is not None:
        dx, dy = REB_BANK[min(int(a * len(REB_BANK)), len(REB_BANK) - 1)]
        return np.array([k[0] + dx, k[1] + (1.0 if b >= 0.5 else -1.0) * dy])
    return np.array([k[0] + 1.0 + 1.5 * a, k[1] + (2.0 * b - 1.0) * 1.5])


def _times(sit, rp, orient):
    """Time each team needs to play a loose ball at rp. With orient an opponent must also face our goal before it
    can shoot: it arrives facing the way it walked (or its heading if it is already there) and turns at TURN_W."""
    t = {"opp": float("inf"), "mate": float("inf")}
    for ag in sit.agents:
        d = rp - ag.p
        n = float(np.linalg.norm(d))
        tt = n / max(ag.speed, 0.4) + 0.3
        if orient and ag.team == "opp":
            h = math.atan2(float(d[1]), float(d[0])) if n > 0.3 or ag.h != ag.h else ag.h
            want = math.atan2(-float(rp[1]), -float(rp[0]))
            tt += abs((want - h + math.pi) % (2 * math.pi) - math.pi) / gk_situations.TURN_W
        t[ag.team] = min(t[ag.team], tt)
    return t


def _rebound(sit, model, k, a, b, c, orient=False):
    """After a save the ball lies 1-2.5 m in front of the keeper. Whoever gets there first plays it: an opponent
    shoots again from there, a team-mate or the keeper clears. Returns (who, p_goal of the second shot if the
    keeper is on its feet)."""
    rp = _reb_point(k, a, b)
    if rp[0] < 0.0 or abs(rp[1]) > FIELD_W / 2:          # out of play
        return "out", 0.0
    t = _times(sit, rp, orient)
    d_ = float(np.linalg.norm(rp - k))
    t_gk = (T_KEEPER_READY + max(d_ - 0.4, 0.0) / KICK_AWAY[0] + KICK_AWAY[1]) if KICK_AWAY else d_ / V_FWD + T_KEEPER_READY
    who = min((("opp", t["opp"]), ("mate", t["mate"]), ("gk", t_gk)), key=lambda x: x[1])[0]
    T2 = float(np.linalg.norm(rp - k)) / 4.0
    return who, model.p_goal(c * sit.half_w, BALL_R, T2)


def _resolve_shot(out, sit, model, k, down, p, v, u):
    out["end"] = "tiro"
    if v[0] >= -1e-3:
        return out
    Tg = -p[0] / v[0]
    yg, zg = p[1] + v[1] * Tg, max(BALL_R, p[2] + v[2] * Tg - 0.5 * G * Tg * Tg)
    if abs(yg) > sit.half_w or zg > BAR_Z:
        out["end"] = "tiro_fuori"
        return out
    xk = k[0] + HAND_X
    if down > 0 or p[0] <= xk:              # on the ground, or the ball is already past the keeper
        pg = 1.0
    else:
        Tk = (xk - p[0]) / v[0]
        yk, zk = p[1] + v[1] * Tk, max(BALL_R, p[2] + v[2] * Tk - 0.5 * G * Tk * Tk)
        pg = model.p_goal(abs(yk - k[1]), zk, Tk)
    out["p_goal"] = pg
    if not REBOUND:
        if u is not None:
            out["goal"] = bool(u[0] < pg)
            out["fell"] = bool(u[1] < model.p_fall)
        return out
    ab = u[4:7] if u is not None else tuple(float(x) for x in sit.r.rand(3))
    if CLEAR_DIR > 0:      # the keeper aims the rebound (left / centre / right, short / long); it succeeds with prob. CLEAR_DIR
        ok = (u[5] if u is not None else float(sit.r.rand())) < CLEAR_DIR   # reuse of u[5] decorrelated below
        if ok:
            rank = {"mate": 0, "gk": 1, "opp": 2}
            best = min(((aa, bb) for aa in (0.0, 1.0) for bb in (0.0, 0.5, 1.0)),
                       key=lambda q: (rank[_rebound(sit, model, k, q[0], q[1], ab[2], ORIENT_AWARE)[0]],
                                      _rebound(sit, model, k, q[0], q[1], ab[2], ORIENT_AWARE)[1]))
            ab = (best[0], best[1], ab[2])
        else:
            ab = (ab[0], (ab[1] / max(CLEAR_DIR, 1e-6)) % 1.0 if False else ab[1], ab[2])
    o_ = ORIENT_AWARE if u is None else gk_situations.ORIENT    # imagined with what the keeper knows, played with the truth
    who, p2 = _rebound(sit, model, k, *ab, orient=o_)
    if u is None:      # expected value: saved, ball in play, an opponent first, keeper down or beaten again
        if who == "opp":
            out["p_goal"] = pg + (1.0 - pg) * P_REB * (model.p_fall + (1.0 - model.p_fall) * p2)
        elif who in ("mate", "out"):
            pass
        else:          # the keeper is first only if it stayed on its feet
            out["p_goal"] = pg + (1.0 - pg) * P_REB * model.p_fall * (1.0 if np.isfinite(_t_opp(sit, k, ab, o_)) else 0.0)
        return out
    out["goal"] = bool(u[0] < pg)
    out["fell"] = bool(u[1] < model.p_fall)
    if not out["goal"] and u[7] < P_REB:
        if who == "gk" and out["fell"]:      # the keeper is on the ground: the next one gets the ball
            who = "opp" if np.isfinite(_t_opp(sit, k, ab, o_)) else "nobody"
        out["rebound"] = who
        if who == "opp":
            out["goal"] = bool(out["fell"] or u[8] < p2)
            out["end"] = "ribattuta_gol" if out["goal"] else "ribattuta_parata"
    return out


def _t_opp(sit, k, ab, orient=False):
    """Does an opponent reach the rebound before a team-mate? (inf if not)"""
    rp = _reb_point(k, ab[0], ab[1])
    t = _times(sit, rp, orient)
    return t["opp"] if t["opp"] < t["mate"] else float("inf")


# ------------------------------------------------------------------ paired evaluation
_M = None


def _work(args):
    global _M
    seed, e, names, kind_p = args
    if _M is None:
        _M = make_model()
    res = {}
    rs = np.random.RandomState((seed * 7919 + e * 104729 + 3) % (2 ** 32))
    u = tuple(float(x) for x in rs.rand(9))
    for nm in names:
        pol = POLICIES[nm]()
        pol.reset()
        sit = Situation(seed, 0, e, kind_p=kind_p, move_all=MOVE_ALL)
        sit0 = copy.deepcopy(sit)
        r = simulate(sit, pol, _M, u, seed=e, t_max=T_MAX)
        res[nm] = dict(log=getattr(pol, "log", None), t_end=round(r["t_end"], 2), goal=r["goal"], end=r["end"], switches=r["switches"], t_out=round(r["t_out"], 2), fell=r["fell"],
                       kind=Situation(seed, 0, e, kind_p=kind_p).kind, style=sit.style, shot=r["shot"], exit=bool(r.get("exit")),
                       rebound=r.get("rebound"), blocked=int(r.get("blocked", 0)),
                       t_unsafe=round(r.get("t_unsafe", 0.0), 2), unsafe_lab=r.get("unsafe_lab"),
                       n_plan=int(getattr(pol, "n_plan", 0)), n_skip=int(getattr(pol, "n_skip", 0)),
                       risk0=(threat(dict(ball=sit0.ball_p, keeper=np.array([0.3, 0.0]), down=0.0), sit0) if RISK0 else None),
                       has_receiver=sit.receiver is not None, n_def=sum(a.role == "defender" for a in sit.agents),
                       sizes=(sit.n_mates - sit.penalised_mates + 1, sit.n_opps - sit.penalised_opps))
    return e, res


T_MAX = 12.0
POLICIES = {"linea_log": LineLog, "sage_gate_risk": SageGateRisk, "sage_gate_ball": SageGateBall, "linea": Line, "esce_sempre": Rush, "soglia": Threshold, "bhuman": BHuman, "bhuman26": BHuman26, "sage": Sage, "sage_rischio": SageRisk}
RISK0 = False
POLICIES.update({k: _sage_with(k, v) for k, v in SAGE_WRONG.items()})
KIND_P = None

# ------------------------------------------------------------------ alert experiment (risk from real match logs)
LEADS_JSON = ROOT / "data" / "alert_leads_spl.json"
PREROLL = 25.0     # seconds of quiet play before the action starts: room for a warning
_LEADS = None


def _alert_work(args):
    """One situation, every alert method. The alert time comes from REAL games: for a threat (the action ends in a
    shot) the alert switches on L seconds before the shot, L drawn from the lead times measured before real
    conceded goals (same quantile for all methods: paired). Without a threat the alert is on with probability =
    duty (false alarms cost the advanced position)."""
    global _M, _LEADS
    seed, e, duty, x_adv = args
    if _M is None:
        _M = make_model()
    if _LEADS is None:
        _LEADS = json.load(open(LEADS_JSON))
    rs = np.random.RandomState((seed * 7919 + e * 104729 + 3) % (2 ** 32))
    u = tuple(float(x) for x in rs.rand(9))
    uq, ufa = float(rs.rand()), float(rs.rand())

    def play(alert_t):
        sit = Situation(seed, 0, e)
        sit.wait += PREROLL
        pol = Alerted(alert_t, x_adv=x_adv)
        pol.reset()
        r = simulate(sit, pol, _M, u, seed=e, t_max=PREROLL + 14.0)
        return r, sit
    dry, sit0 = play(-1.0)                      # keeper at home all the time: when does the shot come?
    threat = dry["shot"] and dry["end"] == "tiro"
    res = {}
    methods = {"sempre_casa": -1.0, "sempre_avanzato": None}
    for name, per_duty in _LEADS.items():
        L = np.sort(np.array(per_duty[f"{duty:.2f}"]))
        lead = float(L[min(int(uq * len(L)), len(L) - 1)])
        if threat:
            methods[name] = (dry["t_end"] - lead) if lead > 0 else None
        else:
            methods[name] = -1.0 if ufa < duty else None
    methods["oracolo"] = -1.0 if threat else None
    for name, at in methods.items():
        r, sit = play(at)
        res[name] = dict(goal=r["goal"], end=r["end"], t_out=round(r["t_out"], 2), kind=sit0.kind, threat=bool(threat),
                         home_s=round(max(0.0, r["t_end"] - max(at, 0.0)), 2) if at is not None else 0.0, dur=round(r["t_end"], 2))
    return e, res


def alert_main(a):
    names = None
    for duty in a.duties:
        with Pool(a.procs) as pool:
            R = dict(pool.imap_unordered(_alert_work, [(a.seed, e, duty, a.x_adv) for e in range(a.n)], chunksize=8))
        es = sorted(R)
        names = list(R[es[0]])
        kinds = sorted({R[e][names[0]]["kind"] for e in es})
        thr = np.mean([R[e][names[0]]["threat"] for e in es])
        print(f"\n=== tempo in allerta {100 * duty:.0f}%  |  {a.n} situazioni (le stesse per tutti), {100 * thr:.0f}% finiscono con un tiro in porta;"
              f" portiere avanzato a {a.x_adv} m")
        print("metodo".ljust(31) + "gol/100".rjust(8) + "".join(k.rjust(11) for k in kinds) + "   % tempo a casa")
        for nm in names:
            g = lambda sel: 100 * np.mean([R[e][nm]["goal"] for e in sel]) if sel else float("nan")  # noqa: E731
            home = 100 * sum(R[e][nm]["home_s"] for e in es) / sum(R[e][nm]["dur"] for e in es)
            print(nm.ljust(31) + f"{g(es):8.1f}" + "".join(f"{g([e for e in es if R[e][nm]['kind'] == k]):11.1f}" for k in kinds) + f"{home:12.0f}")
        rs = np.random.RandomState(1)
        ref = "solo palla"
        print("differenza appaiata di gol ogni 100 situazioni rispetto all'allerta dalla sola palla (negativo = meno gol):")
        for nm in names:
            if nm == ref:
                continue
            d = np.array([float(R[e][nm]["goal"]) - float(R[e][ref]["goal"]) for e in es])
            bs = np.sort([d[rs.randint(0, len(d), len(d))].mean() for _ in range(2000)])
            print(f"  {nm:30s} {100 * d.mean():+.1f}  [{100 * bs[50]:+.1f}, {100 * bs[1949]:+.1f}]")
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            json.dump({str(e): R[e] for e in es}, open(str(a.out).replace(".json", f"_duty{int(100 * duty)}.json"), "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--policies", nargs="+", default=["linea", "esce_sempre", "soglia", "bhuman", "sage"])
    ap.add_argument("--v2", action="store_true", help="old generator: no blocked shots, pawns may start off the field")
    ap.add_argument("--risk0", action="store_true", help="also store the real-game predictor's risk at the start")
    ap.add_argument("--risk-thr", type=float, default=0.05, help="sage_rischio plans only above this predicted risk")
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--kinds", nargs="+", default=None, help="only these situation families (e.g. one_v_one covered)")
    ap.add_argument("--alert", action="store_true", help="experiment: alert from real-game risk -> advanced / home keeper")
    ap.add_argument("--static-others", action="store_true", help="v1: only carrier / defender / chasers move")
    ap.add_argument("--no-rebound", action="store_true", help="v1: the play ends at the first shot")
    ap.add_argument("--duties", type=float, nargs="+", default=[0.20, 0.30])
    ap.add_argument("--x-adv", type=float, default=2.5, help="how far out the keeper stands while there is no alert (m)")
    ap.add_argument("--threat-model", type=Path, default=None, help="predictor pickle (default: the 29-feature model)")
    ap.add_argument("--save-model", default="fsm", help="measured keeper: fsm (old, with perception) or e3v7c (final, true ball)")
    ap.add_argument("--plan-cap", type=str, default=None, help="cross-card test: generic card the selector plans with (JSON)")
    ap.add_argument("--plan-model", default=None, help="model mismatch test: the selector imagines with this save model")
    ap.add_argument("--cap", type=str, default=None,
                    help='policy-free keeper, JSON: {"speed": 1.0, "reach": 0.9, "q": 0.95, "p_fall": 0.0, "kick": 1.0}')
    ap.add_argument("--def-active", action="store_true", help="defenders take positions and intercept (no tackles)")
    ap.add_argument("--deep", action="store_true", help="actions start further up the field; episodes last up to 30 s")
    ap.add_argument("--gate-risk", type=float, default=None, help="threshold of sage_gate_risk (predicted risk at 10 s)")
    ap.add_argument("--gate-ball", type=float, default=None, help="threshold of sage_gate_ball (ball distance from our goal, m)")
    ap.add_argument("--clear-dir", type=float, default=0.0, help="the keeper aims its rebounds; success probability")
    ap.add_argument("--orient", action="store_true", help="players have headings; an opponent turns to face our goal before shooting a loose ball")
    ap.add_argument("--orient-aware", action="store_true", help="the keeper uses the opponents' headings when it imagines and when it aims the rebound")
    ap.add_argument("--turn-w", type=float, default=None, help="turning speed of the players with --orient (rad/s)")
    ap.add_argument("--reb-bank", default=None, help="comma-separated save evaluations: the ball after a save lies at their measured rest points")
    ap.add_argument("--kick-away", type=float, nargs=2, default=None, help="v_k t_k: the keeper secures a rebound only after kicking it away")
    ap.add_argument("--thr-margin", type=float, default=None, help="Threshold rule: margin beyond the penalty area (m)")
    ap.add_argument("--p-reb", type=float, default=None,
                    help="share of saves that leave the ball in play within 2.5 m of the keeper (default: assumed 0.6)")
    ap.add_argument("--safe-stop", action="store_true", help="SafetyCard proper response: the keeper never moves faster than it can stop before the robot ahead")
    ap.add_argument("--t-react", type=float, default=None, help="reaction time in the stopping distance (s, default 0.2)")
    a = ap.parse_args()
    global SAFE_STOP, T_REACT
    SAFE_STOP = a.safe_stop
    if a.t_react is not None:
        T_REACT = a.t_react
    global P_REB
    global CLEAR_DIR
    CLEAR_DIR = a.clear_dir
    global ORIENT_AWARE
    gk_situations.ORIENT, ORIENT_AWARE = a.orient, a.orient and a.orient_aware
    if a.turn_w is not None:
        gk_situations.TURN_W = a.turn_w
    if a.p_reb is not None:
        P_REB = a.p_reb
    global REB_BANK, KICK_AWAY, THR_MARGIN
    if a.reb_bank:
        from gk_threat import load_bank
        REB_BANK = [(float(x), abs(float(y))) for x, y, _ in load_bank(a.reb_bank.split(","))]
        P_REB = 1.0 if a.p_reb is None else P_REB
        print(f"rest points: {len(REB_BANK)} measured saves, median distance {np.median([np.hypot(x, y) for x, y in REB_BANK]):.2f} m")
    if a.kick_away:
        KICK_AWAY = tuple(a.kick_away)
    if a.thr_margin is not None:
        THR_MARGIN = a.thr_margin
    global MOVE_ALL, REBOUND
    MOVE_ALL, REBOUND = not a.static_others, not a.no_rebound
    global RISK0
    RISK0 = a.risk0
    gk_situations.V2_COMPAT = a.v2
    SageRisk.RISK_THR = a.risk_thr
    global CAP, KICK_MULT, V_FWD, V_BACK, V_LAT, SAVE_TAG
    SAVE_TAG = a.save_model
    global PLAN_TAG, PLAN_CAP
    PLAN_TAG = a.plan_model
    PLAN_CAP = json.loads(a.plan_cap) if a.plan_cap else None
    if a.cap:
        CAP = json.loads(a.cap)
        sp = float(CAP.get("speed", 1.0))
        V_FWD, V_BACK, V_LAT, KICK_MULT = V_FWD * sp, V_BACK * sp, V_LAT * sp, float(CAP.get("kick", 1.0))
    global T_MAX, THREAT_PKL
    if a.threat_model is not None:
        THREAT_PKL = a.threat_model
    gk_situations.DEF_ACTIVE = a.def_active
    if a.deep:
        gk_situations.DEEP, T_MAX = True, 30.0
    if a.gate_risk is not None:
        SageGateRisk.RISK_THR = a.gate_risk
    if a.gate_ball is not None:
        SageGateBall.RISK_THR = -a.gate_ball
    if a.alert:
        return alert_main(a)
    m = make_model()
    print(f"modello parata: {m.n} tiri MuJoCo, gol medio {100 * m.Y.mean():.0f}%, cadute {100 * m.p_fall:.1f}%" if CAP is None
          else f"portiere senza policy: {CAP}")
    with Pool(a.procs) as pool:
        kp = {k: 1.0 for k in a.kinds} if a.kinds else None
        R = dict(pool.imap_unordered(_work, [(a.seed, e, a.policies, kp) for e in range(a.n)], chunksize=8))
    es = sorted(R)
    kinds = sorted({R[e][a.policies[0]]["kind"] for e in es})
    print(f"\n{a.n} situazioni, stesse per tutti. Gol subiti ogni 100 situazioni:")
    print("strategia".ljust(13) + "tutte".rjust(7) + "".join(k.rjust(11) for k in kinds) + "   fuori porta s  cambi  cadute")
    for nm in a.policies:
        g = lambda sel: 100 * np.mean([R[e][nm]["goal"] for e in sel]) if sel else float("nan")  # noqa: E731
        row = nm.ljust(13) + f"{g(es):7.1f}" + "".join(f"{g([e for e in es if R[e][nm]['kind'] == k]):11.1f}" for k in kinds)
        row += f"{np.mean([R[e][nm]['t_out'] for e in es]):13.2f}{np.mean([R[e][nm]['switches'] for e in es]):7.2f}"
        row += f"{100 * np.mean([R[e][nm]['fell'] for e in es]):8.1f}"
        print(row)
    print("\nuscite sulla palla, per strategia:  % situazioni in cui esce | di cui riuscite | gol con secondo attaccante libero | gol con difensore in campo | gol portiere solo")
    for nm in a.policies:
        ex = [e for e in es if R[e][nm]["exit"]]
        okx = [e for e in ex if R[e][nm]["end"] == "portiere_spazza"]
        g = lambda sel: 100 * np.mean([R[e][nm]["goal"] for e in sel]) if sel else float("nan")  # noqa: E731
        print(f"  {nm:12s} {100 * len(ex) / len(es):5.0f}% | {100 * len(okx) / max(len(ex), 1):5.0f}% | "
              f"{g([e for e in es if R[e][nm]['has_receiver']]):6.1f} | {g([e for e in es if R[e][nm]['n_def'] > 0]):6.1f} | "
              f"{g([e for e in es if R[e][nm]['n_def'] == 0 and not R[e][nm]['has_receiver']]):6.1f}")
    print(f"\nsicurezza (d_stop dalla Safety Card, T_r={T_REACT}s, risposta {'ATTIVA' if SAFE_STOP else 'spenta'}): "
          "% situazioni con avvicinamento non sicuro | s medi non sicuri | di cui nel comportamento 'palla'")
    for nm in a.policies:
        us = [e for e in es if R[e][nm]["t_unsafe"] > 0]
        print(f"  {nm:12s} {100 * len(us) / len(es):5.1f}% | {np.mean([R[e][nm]['t_unsafe'] for e in es]):5.2f} | "
              f"{100 * np.mean([R[e][nm]['unsafe_lab'] == 'palla' for e in us]) if us else float('nan'):5.0f}%")
    print("\nribattute, per strategia: % situazioni con palla rimasta in gioco dopo una parata | prima un avversario | di cui gol")
    for nm in a.policies:
        rb = [e for e in es if R[e][nm].get("rebound")]
        ro = [e for e in rb if R[e][nm]["rebound"] == "opp"]
        print(f"  {nm:12s} {100 * len(rb) / len(es):5.1f}% | {100 * len(ro) / max(len(rb), 1):5.0f}% | "
              f"{100 * np.mean([R[e][nm]['goal'] for e in ro]) if ro else float('nan'):5.0f}%")
    nm0 = a.policies[0]
    sh = [e for e in es if R[e][nm0]["shot"] or R[e][nm0]["blocked"]]
    print(f"\ntiri deviati da un robot sulla traiettoria ({nm0}): {100 * np.mean([R[e][nm0]['blocked'] > 0 for e in sh]) if sh else 0:.1f}% "
          f"delle {len(sh)} situazioni con almeno un tiro")
    for nm in a.policies:
        tot = sum(R[e][nm]["n_plan"] + R[e][nm]["n_skip"] for e in es)
        if tot and any(R[e][nm]["n_skip"] for e in es):
            print(f"  {nm}: immagina i futuri in {100 * sum(R[e][nm]['n_plan'] for e in es) / tot:.0f}% delle decisioni "
                  f"(le altre saltate perche' il rischio previsto e' basso)")
    if a.risk0:
        r0 = np.array([R[e][nm0]["risk0"] for e in es]); g0 = np.array([float(R[e][nm0]["goal"]) for e in es])
        order = np.argsort(r0); rk = np.empty(len(r0)); rk[order] = np.arange(len(r0))
        auc = (rk[g0 > 0].mean() - (g0.sum() - 1) / 2) / max((g0 == 0).sum(), 1)
        q = np.quantile(r0, [0.1, 0.25, 0.5, 0.75, 0.9])
        print(f"\npredittore dai log veri, rischio a inizio situazione: quantili 10/25/50/75/90% = {np.round(q, 3).tolist()}; "
              f"AUC sul gol subito da {nm0}: {auc:.2f}")
        for lo, hi in ((0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1.0001)):
            sel = (rk >= lo * len(r0)) & (rk < hi * len(r0))
            print(f"  terzo di rischio {lo:.2f}-{min(hi, 1):.2f}: gol {100 * g0[sel].mean():.1f} ogni 100 ({int(sel.sum())} situazioni)")
    rs = np.random.RandomState(1)
    print("\ndifferenza appaiata di gol ogni 100 situazioni (negativo = la prima subisce meno), IC 95% bootstrap:")
    for i, x in enumerate(a.policies):
        for y in a.policies[:i]:
            d = np.array([float(R[e][x]["goal"]) - float(R[e][y]["goal"]) for e in es])
            bs = np.sort([d[rs.randint(0, len(d), len(d))].mean() for _ in range(2000)])
            print(f"  {x} - {y}: {100 * d.mean():+.1f}  [{100 * bs[50]:+.1f}, {100 * bs[1949]:+.1f}]")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        json.dump({str(e): R[e] for e in es}, open(a.out, "w"))
        print(f"scritto {a.out}")


if __name__ == "__main__":
    main()
