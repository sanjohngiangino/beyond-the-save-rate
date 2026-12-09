"""SAGE game situations for the goalkeeper: ball + dummy opponents / teammates, any team size.

Frame (the keeper's, as in colosseum_gk.py): origin at the centre of OUR goal line, x into the field, y to the
keeper's left. L-Field (RoboCup HSL 2026): 22 x 14 m, goal area 1.0 x 5.0, penalty area 3.5 x 7.0, mark at 2.5 m.

Dummies are points with a script (no physics): the simulator only needs, every control step,
    cmd = sit.step(dt, keeper_xy, ball_p, ball_v)
which says what to do with the ball:
    ("free",)                      leave it to the physics
    ("carry", p3, v3)              write this state (a dummy is dribbling it)
    ("launch", p3, v3)             write this state once (shot / clearance), then it is free again
Team sizes are NOT fixed: 0-4 teammates and 0-5 opponents can be active (5v5, 3v3, penalised robots, ...).

Self-test (no simulator):  python gk_situations.py --n 2000
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field

import numpy as np

FIELD_L, FIELD_W = 22.0, 14.0
GOAL_AREA_L, GOAL_AREA_W = 1.0, 5.0
PEN_AREA_L, PEN_AREA_W = 3.5, 7.0
PEN_MARK = 2.5
BALL_R, G = 0.11, 9.81

KINDS = ("shot", "one_v_one", "covered", "loose", "far", "wide", "cross")
STYLES = ("normal", "early", "late", "feint", "pass")
# how often each family is drawn (overridable)
KIND_P = dict(shot=0.25, one_v_one=0.25, covered=0.15, loose=0.20, far=0.05, wide=0.10, cross=0.10)
# v3: a shot that passes this close to another robot on its way to the goal hits it (ASSUMED: robot half-width
# 0.20 m + ball radius) with this probability; balls higher than the robot fly over it.
BLOCK_R, P_BLOCK, BLOCK_Z = 0.30, 0.8, 1.2
BLOCK_R_DEF = 0.50   # ASSUMED: a defender facing the ball shuffles into the shot (wider than a bystander)
DEF_ACTIVE = False  # True: defenders take positions (shooting lane, passing lanes) and only intercept; no tackles
DEEP = False        # True: the actions start further up the field (up to the other half) and the carrier dribbles in
BALL_ONLY = False  # True: our field players only go for the ball (no lanes, no marking): role 'defender' for all of them
FAIR = False       # True: equal teams (as many defenders as attackers, nobody penalised) and no field player faster than FAIR_VMAX
FAIR_VMAX = 1.0
FAIR_EQUAL = True  # False: team sizes stay as drawn (the keeper's team can be outnumbered)
MARK = False       # True: every defender starts next to an attacker (the first one next to the ball carrier), not near our goal
V2_COMPAT = False   # True: no blocked shots, no pass interception, pawns may spawn off the field (old results)
ORIENT = False      # True: every player has a heading that turns at TURN_W (rad/s) towards where it walks; an opponent
TURN_W = 1.5        # ASSUMED: needs time to face our goal before it can shoot a loose ball (used by gk_subbuteo.py)
ORIENT_SIGMA = 0.35 # the keeper's error on the others' heading when it imagines (rad)


def in_field(p, margin=0.3):
    """Clip a point to the playing field (x from our goal line to the other one)."""
    return np.array([float(np.clip(p[0], margin, FIELD_L - margin)),
                     float(np.clip(p[1], -FIELD_W / 2 + margin, FIELD_W / 2 - margin))])


def ball_zone(p) -> str:
    x, y = float(p[0]), abs(float(p[1]))
    if x <= GOAL_AREA_L and y <= GOAL_AREA_W / 2:
        return "goal_area"
    if x <= PEN_AREA_L and y <= PEN_AREA_W / 2:
        return "penalty_area"
    if x <= FIELD_L / 2 - 2.0:
        return "own_half"
    if x <= FIELD_L / 2 + 2.0:
        return "midfield"
    return "opp_half"


def keeper_zone(p) -> str:
    x, y = float(p[0]), abs(float(p[1]))
    if x <= 0.45:
        return "line"
    if x <= GOAL_AREA_L and y <= GOAL_AREA_W / 2:
        return "goal_area"
    if x <= PEN_AREA_L and y <= PEN_AREA_W / 2:
        return "penalty_area"
    return "outside"


@dataclass
class Agent:
    team: str            # "mate" | "opp"
    p: np.ndarray        # xy
    role: str            # "carrier" | "chaser" | "defender" | "static"
    speed: float = 1.0   # m/s when it moves
    v: np.ndarray = field(default_factory=lambda: np.zeros(2))
    h: float = float("nan")   # heading (rad), only with ORIENT

    def go(self, target, dt, speed=None):
        d = np.asarray(target, float) - self.p
        n = float(np.linalg.norm(d))
        sp = self.speed if speed is None else speed
        self.v = d / n * sp if n > 1e-6 else np.zeros(2)
        if ORIENT and n > 1e-6:
            want = math.atan2(float(d[1]), float(d[0]))
            if self.h != self.h:
                self.h = want
            else:
                e = (want - self.h + math.pi) % (2 * math.pi) - math.pi
                self.h += float(np.clip(e, -TURN_W * dt, TURN_W * dt))
        self.p = self.p + self.v * min(dt, n / max(sp, 1e-6))
        if not V2_COMPAT:   # nobody leaves the field
            self.p = np.array([float(np.clip(self.p[0], 0.0, FIELD_L)), float(np.clip(self.p[1], -FIELD_W / 2, FIELD_W / 2))])


class Situation:
    """One scripted episode. Deterministic given (seed, env, episode)."""

    def __init__(self, seed: int, env: int = 0, episode: int = 0, half_w: float = 1.4, kind: str | None = None,
                 kind_p: dict | None = None, p_air: float = 0.3, max_mates: int = 4, max_opps: int = 5,
                 gk_speed: float = 0.6, styles: tuple | None = None, move_all: bool = True):
        r = self.r = np.random.RandomState((seed * 1000003 + env * 9176 + episode * 131 + 7) % (2 ** 32))
        kp = kind_p or KIND_P
        self.kind = kind or str(r.choice(list(kp), p=np.array(list(kp.values())) / sum(kp.values())))
        self.half_w, self.gk_speed = half_w, gk_speed
        self.t = 0.0
        self.events: list[tuple[float, str]] = []
        self.owner: Agent | None = None     # dummy carrying the ball
        self.passed, self.t_pass = False, 0.0
        self.shot_done = False
        self.ball0_v = np.zeros(3)

        # --- team sizes: anything from a lone keeper to 5v5, with penalised robots
        self.n_opps = int(r.randint(1, max_opps + 1))
        self.n_mates = int(r.randint(0, max_mates + 1))
        self.penalised_mates = int(r.randint(0, 2)) if self.n_mates else 0
        self.penalised_opps = int(r.randint(0, 2)) if self.n_opps > 1 else 0
        if FAIR and FAIR_EQUAL:
            self.n_mates, self.penalised_mates, self.penalised_opps = self.n_opps, 0, 0
        elif FAIR:
            self.n_mates, self.penalised_mates, self.penalised_opps = min(self.n_mates, max_opps), 0, 0
        self.blocks = 0
        self.cross_pt = None

        k = self.kind
        if k == "far":
            ball = np.array([r.uniform(12.0, 20.0), r.uniform(-5.0, 5.0)])
        elif k in ("shot", "wide"):
            ball = np.array([r.uniform(3.0, 8.0), r.uniform(-3.0, 3.0)])
        elif k == "loose":
            ball = np.array([r.uniform(1.2, 5.0), r.uniform(-3.0, 3.0)])
        elif k == "cross":   # v3: an attacker on the wing that will cut the ball back to a free team-mate in the box
            ball = np.array([r.uniform(4.0, 9.0), float(np.sign(r.uniform(-1, 1))) * r.uniform(4.0, 6.0)])
        else:  # one_v_one / covered: a dribble from further out
            ball = np.array([r.uniform(6.0, 10.0), r.uniform(-4.0, 4.0)])
        self.ball_p = np.array([ball[0], ball[1], BALL_R])

        # --- scripted agents
        self.agents: list[Agent] = []
        self.wait = float(r.uniform(0.6, 2.5))            # s before the action starts
        self.shoot_x = float(r.uniform(2.5, 5.5))         # carrier shoots when this close to the goal line
        # ... or when the keeper is this close (rushed shot). Half of the attackers do not react to the keeper
        # at all (head down on the ball: press_d = 0), the others shoot early when pressed from 1.0-2.5 m.
        self.press_d = float(r.uniform(1.0, 2.5)) if r.rand() < 0.5 else 0.0
        self.shot_speed = float(r.uniform(3.0, 5.5))
        # hidden style of the ball carrier: when it shoots, whether it feints or passes
        self.style = str(r.choice(STYLES)) if styles is None else str(r.choice(styles))
        if self.style == "early":
            self.shoot_x = float(r.uniform(5.0, 8.0))
        elif self.style == "late":
            self.shoot_x = float(r.uniform(1.5, 3.0))
        self.weave = float(r.uniform(0.8, 1.6)) if self.style == "feint" else 0.0   # lateral weave amplitude (m)
        self.pass_x = float(r.uniform(4.0, 7.0))
        self.receiver = None
        self.aerial = bool(r.rand() < p_air)
        self.shot_z = float(r.uniform(0.5, 1.7))
        mouth = half_w - BALL_R - 0.05
        self.aim_y = float(r.uniform(-mouth, mouth))
        if k == "wide":
            self.aim_y = float(np.sign(r.uniform(-1, 1)) * (half_w + 0.10 + BALL_R + r.uniform(0.3, 1.2)))

        if k == "cross":
            if self.n_opps - self.penalised_opps < 2:
                self.n_opps, self.penalised_opps = max(self.n_opps, 2), 0
            sg = float(np.sign(ball[1]))
            self.cross_pt = np.array([r.uniform(1.0, 3.0), sg * r.uniform(3.0, 5.0)])
            self.pass_x = float(self.cross_pt[0] + r.uniform(0.2, 1.5))
            self.shoot_x = -1.0                      # the crosser does not shoot (unless the keeper presses it)
        if k in ("shot", "wide", "one_v_one", "covered", "far", "cross"):
            away = ball + np.array([0.35, 0.0])
            self.agents.append(Agent("opp", away, "carrier", speed=float(r.uniform(0.7, 1.4))))
            self.owner = self.agents[0]
        if k == "loose":
            for team, lo, hi in (("opp", 2.0, 9.0), ("mate", 1.0, 9.0)):
                if team == "mate" and self.n_mates - self.penalised_mates <= 0:
                    continue
                ang = r.uniform(-math.pi / 2, math.pi / 2) if team == "opp" else r.uniform(math.pi / 2, 3 * math.pi / 2)
                d = r.uniform(lo, hi)
                if not V2_COMPAT:   # v3: the chaser starts on the field (it used to appear behind the goal line)
                    for _ in range(30):
                        q = ball + d * np.array([math.cos(ang), math.sin(ang)])
                        if 0.5 <= q[0] <= FIELD_L - 0.5 and abs(q[1]) <= FIELD_W / 2 - 0.3:
                            break
                        ang = r.uniform(-math.pi / 2, math.pi / 2) if team == "opp" else r.uniform(math.pi / 2, 3 * math.pi / 2)
                        d = r.uniform(lo, hi)
                self.agents.append(Agent(team, ball + d * np.array([math.cos(ang), math.sin(ang)]), "chaser",
                                         speed=float(r.uniform(0.7, 1.4))))
        if k == "covered" and self.n_mates - self.penalised_mates <= 0:
            self.n_mates, self.penalised_mates = max(self.n_mates, 1), 0
        if k == "covered":   # a defender between ball and goal that goes for the carrier
            s = r.uniform(0.2, 0.8)   # sometimes too far or too slow to get there: covered only on paper
            self.agents.append(Agent("mate", ball * s + np.array([0.0, r.uniform(-2.5, 2.5)]), "defender",
                                     speed=float(r.uniform(0.4, 1.1))))
        if self.style == "pass" and k in ("one_v_one", "covered") and self.n_opps - self.penalised_opps >= 2:
            side = float(np.sign(r.uniform(-1, 1)))
            self.receiver = Agent("opp", np.array([r.uniform(2.5, 4.5), np.clip(ball[1] + side * r.uniform(2.5, 4.0), -6, 6)]),
                                  "receiver", speed=0.0)
            self.agents.append(self.receiver)
        if k == "cross":     # the free attacker in front of goal, on the far side of the crosser
            self.receiver = Agent("opp", np.array([r.uniform(1.5, 3.5), -float(np.sign(ball[1])) * r.uniform(0.0, 1.5)]),
                                  "receiver", speed=0.0)
            self.agents.append(self.receiver)

        # --- everybody else: static, only counted (formation-like spots, jittered)
        def fill(team, n_active, xs, sign):
            have = sum(a.team == team for a in self.agents)
            for j in range(max(0, n_active - have)):
                x = r.uniform(*xs)
                if team == "mate" and k == "one_v_one":
                    x = max(x, float(ball[0]) + 1.0)  # behind the play: nobody covers
                self.agents.append(Agent(team, np.array([x, r.uniform(-5.5, 5.5)]), "static"))
        fill("opp", self.n_opps - self.penalised_opps, (5.0, 16.0), 1)
        fill("mate", self.n_mates - self.penalised_mates, (2.5, 14.0), -1)
        # --- v2: nobody stands still. The other attackers run into the box (free for a rebound), the other
        # team-mates track back goal-side of the ball and tackle the carrier if they get there. Drawn last, so the
        # rest of the situation is the same as with static pawns (move_all=False).
        if move_all:
            for a in self.agents:
                if a.role == "static":
                    a.role, a.speed = ("support" if a.team == "opp" else "back"), float(r.uniform(0.4, 1.0))
        if not V2_COMPAT:
            for a in self.agents:
                a.p = in_field(a.p)
        # --- active defenders (drawn after everything else): as fast as the attackers
        self.def_active = bool(DEF_ACTIVE)
        if self.def_active:
            for a in self.agents:
                if a.team == "mate" and a.role in ("back", "defender"):
                    a.speed = float(r.uniform(0.7, 1.4))
        # --- deep start (drawn last: the rest of the situation is the same as without it). The carrier starts
        # 4-10 m further from our goal and dribbles in; "shot" / "wide" carriers shoot from their original spot.
        self.deep = bool(DEEP)
        if self.deep and self.owner is not None and k != "far":
            if k in ("shot", "wide"):
                self.shoot_x = float(self.owner.p[0])
            back = float(r.uniform(4.0, 10.0))
            self.owner.p = in_field(self.owner.p + np.array([back, 0.0]), margin=1.5)
            b = self.ball_xy_of(self.owner)
            self.ball_p = np.array([b[0], b[1], BALL_R])
        elif self.deep and k == "loose":
            sh = float(r.uniform(0.0, 6.0))
            self.ball_p[0] += sh
            for a in self.agents:
                if a.role == "chaser":
                    a.p = in_field(a.p + np.array([sh, 0.0]))

        if BALL_ONLY:
            self.def_active = False
            for a in self.agents:
                if a.team == "mate" and a.role != "chaser":
                    a.role = "defender"
        if FAIR:
            for a in self.agents:
                a.speed = float(min(a.speed, FAIR_VMAX))
        # --- marking start (drawn last: the rest of the situation is the same as without it)
        if MARK:
            opps = [a for a in self.agents if a.team == "opp"]
            opps.sort(key=lambda a: (a is not self.owner, a.role != "chaser", float(np.linalg.norm(a.p - self.ball_p[:2]))))
            mates = [a for a in self.agents if a.team == "mate"]
            for j, m in enumerate(mates):
                if not opps:
                    break
                o = opps[j % len(opps)]
                m.p = in_field(o.p + np.array([-float(r.uniform(0.3, 1.0)), float(r.uniform(-1.0, 1.0))]))

        # --- headings (own random stream: the rest of the situation is the same as without them). The carrier
        # faces our goal, everybody else looks anywhere; then each one turns towards where it walks.
        if ORIENT:
            rh = np.random.RandomState((seed * 7919 + env * 104729 + episode * 15485863 + 3) % (2 ** 32))
            for a in self.agents:
                a.h = float(rh.uniform(-math.pi, math.pi))
            if self.owner is not None:
                self.owner.h = math.atan2(-float(self.owner.p[1]), -float(self.owner.p[0]))

    # ------------------------------------------------------------------ script
    def _launch(self, p, target_xy, speed, z_at_goal=None):
        d = np.asarray(target_xy, float) - np.asarray(p[:2], float)
        D = float(np.linalg.norm(d))
        v = np.zeros(3)
        v[:2] = d / max(D, 1e-6) * speed
        if z_at_goal is not None:
            T = D / speed
            v[2] = (z_at_goal - p[2] + 0.5 * G * T * T) / T
        return v

    def step(self, dt, keeper_xy, ball_p, ball_v):
        """Advance the script one control step. Returns the ball command (see module doc)."""
        self.t += dt
        keeper_xy = np.asarray(keeper_xy, float)
        ball_p = np.asarray(ball_p, float)
        out = ("free",)
        if self.owner is None and not self.shot_done:
            self.ball_p = ball_p.copy()
        k = self.kind
        if self.t >= self.wait and k != "far":
            bxy = ball_p[:2]
            if self.def_active:
                self._defend(dt, bxy)
            for a in self.agents:
                if a.role == "support":      # into the box, on its own side, never past the ball line by much
                    a.go(np.array([max(1.5, min(a.p[0], 0.5 * bxy[0] + 1.0)), float(np.clip(a.p[1], -2.5, 2.5))]), dt)
                elif a.role == "back" and not self.def_active:       # goal-side of the ball first, then on the ball
                    near = float(np.linalg.norm(a.p - bxy)) < 1.5 or a.p[0] < bxy[0]
                    a.go(bxy if (near and self.owner is not None) else 0.5 * bxy, dt)

        if self.owner is not None:
            o = self.owner
            if self.t < self.wait:
                pass
            elif k in ("shot", "wide") and not (self.deep and o.p[0] > self.shoot_x):
                return self._shoot(o)
            elif k == "far":
                o.go(o.p + np.array([-0.2, 0.0]), dt, speed=0.3)   # harmless play in the other half
            else:
                goal_pt = np.array([0.0, np.clip(o.p[1], -self.half_w, self.half_w) * 0.3])
                if k == "cross" and self.cross_pt is not None:
                    goal_pt = self.cross_pt.copy()
                if self.weave:  # feint: runs to one side ...
                    goal_pt[1] += self.weave * math.sin(1.6 * (self.t - self.wait))
                o.go(goal_pt, dt)
                if self.receiver is not None and not self.passed and \
                        (o.p[0] <= self.pass_x or float(np.linalg.norm(keeper_xy - self.ball_xy_of(o))) < 2.5):
                    return self._pass(o)
                d_gk = float(np.linalg.norm(keeper_xy - self.ball_xy_of(o)))
                if d_gk < 0.75:              # kick range of the keeper (measured trigger distance)
                    return self._gk_wins(o)
                if o.p[0] <= self.shoot_x or d_gk < self.press_d:
                    return self._shoot(o, rushed=d_gk < self.press_d)
                for m in self.agents:           # a defender that reaches the carrier wins the ball
                    if self.def_active:         # active defenders only take positions and intercept
                        break
                    if m.team == "mate" and m.role in ("defender", "back"):
                        if m.role == "defender":
                            m.go(self.ball_xy_of(o), dt)
                        if float(np.linalg.norm(m.p - self.ball_xy_of(o))) < 0.4:
                            return self._mate_clears(m, o)
            b = self.ball_xy_of(o)
            self.ball_p = np.array([b[0], b[1], BALL_R])
            return ("carry", self.ball_p.copy(), np.array([o.v[0], o.v[1], 0.0]))

        if self.passed and not self.shot_done and self.receiver is not None:   # the pass is rolling to the receiver
            if float(np.linalg.norm(keeper_xy - ball_p[:2])) < 0.35:
                self._event("gk_won")
                self.shot_done = True
                return out
            if not V2_COMPAT:   # v3: a team-mate standing on the passing line takes the ball
                for m in self.agents:
                    if m.team == "mate" and float(np.linalg.norm(m.p - ball_p[:2])) < 0.4:
                        return self._mate_clears(m, None, ball_p)
            if float(np.linalg.norm(self.receiver.p - ball_p[:2])) < 0.45 or self.t > self.t_pass + 3.0:
                self.owner, self.kind, self.wait = self.receiver, "shot", self.t + (0.2 if self.kind == "cross" else 0.4)
                self._event("received")
                return ("carry", np.array([ball_p[0], ball_p[1], BALL_R]), np.zeros(3))
        if k == "loose" and not self.shot_done and self.t >= self.wait:
            if float(np.linalg.norm(keeper_xy - ball_p[:2])) < 0.35:
                self._event("gk_won")
                self.shot_done = True
                return out
            for a in self.agents:
                if a.role != "chaser":
                    continue
                a.go(ball_p[:2], dt)
                if float(np.linalg.norm(a.p - ball_p[:2])) < 0.35:
                    if a.team == "mate":
                        return self._mate_clears(a, None, ball_p)
                    self.owner = a           # the opponent got there first: one touch, then the shot
                    self.wait = self.t + 0.5
                    self.kind = "shot"
                    self._event("opp_won")
                    return ("carry", np.array([ball_p[0], ball_p[1], BALL_R]), np.zeros(3))
        return out

    def _defend(self, dt, bxy):
        """Active defenders: one stands in the shooting lane 1.5 m from the ball, the others stand in the passing
        lanes to the free attackers (the receiver first, then those nearest to our goal); whoever is left tracks
        back goal-side of the ball. They never tackle: a shot or a pass that passes close to them is intercepted
        (see _shoot and the pass in step)."""
        free = [a for a in self.agents if a.team == "mate" and a.role in ("back", "defender")]
        if not free:
            return
        asg = getattr(self, "def_assign", None)
        if asg is not None:                 # the keeper's call: one task per defender
            tk = self.def_tasks(bxy)
            for m, key in zip(free, asg):
                m.go(tk.get(key, 0.5 * bxy), dt)
            return
        tasks = []
        d_goal = float(np.linalg.norm(bxy))
        if d_goal > 2.0:
            tasks.append(bxy - 1.5 * bxy / d_goal)
        thr = [a for a in self.agents if a.team == "opp" and a is not self.owner]
        thr.sort(key=lambda a: (a is not self.receiver, float(np.linalg.norm(a.p))))
        for a in thr:
            d = bxy - a.p
            n = float(np.linalg.norm(d))
            tasks.append(a.p + 0.6 * d / n if n > 1.0 else a.p.copy())
        if getattr(self, "def_mode", "lane") == "mark" and len(tasks) > 1 and d_goal > 2.0:
            tasks = tasks[1:] + tasks[:1]      # keeper's call: mark the free attackers first, the shooting lane last
        for tgt in tasks:
            if not free:
                break
            m = min(free, key=lambda a: float(np.linalg.norm(a.p - tgt)))
            free = [x for x in free if x is not m]
            m.go(tgt, dt)
        for m in free:
            m.go(0.5 * bxy, dt)

    def def_tasks(self, bxy):
        """Tasks a defender can be given: shooting lane, mark one free attacker (by index), track back."""
        tk = {"back": 0.5 * bxy}
        d_goal = float(np.linalg.norm(bxy))
        if d_goal > 2.0:
            tk["lane"] = bxy - 1.5 * bxy / d_goal
            tk["close"] = bxy - 0.8 * bxy / d_goal
        thr = [(i, a) for i, a in enumerate(self.agents) if a.team == "opp" and a is not self.owner]
        thr.sort(key=lambda ia: (ia[1] is not self.receiver, float(np.linalg.norm(ia[1].p))))
        for i, a in thr[:3]:
            d = bxy - a.p
            n = float(np.linalg.norm(d))
            tk[f"m{i}"] = a.p + 0.6 * d / n if n > 1.0 else a.p.copy()
        return tk

    def ball_xy_of(self, o: Agent):
        h = -o.p / max(float(np.linalg.norm(o.p)), 1e-6)   # facing our goal
        return o.p + 0.35 * h

    def _event(self, name):
        self.events.append((round(self.t, 2), name))

    def _shoot(self, o, rushed=False):
        b = self.ball_xy_of(o)
        p = np.array([b[0], b[1], BALL_R])
        aim = self.aim_y + (self.r.normal(0.0, 0.5) if rushed else 0.0)
        if self.weave and abs(self.aim_y) <= self.half_w:
            aim = -abs(aim) * float(np.sign(o.v[1]) or 1.0)   # ... and shoots to the other
        v = self._launch(p, (0.0, aim), self.shot_speed, self.shot_z if self.aerial else None)
        hit = None if V2_COMPAT else self._blocker(o, p, v)
        if hit is not None and self.blocks < 2 and self.r.rand() < P_BLOCK:
            # v3: the shot hits a robot standing in its way. The ball drops 0.5-1.5 m from that robot and is loose:
            # the nearest player of each team (and the keeper) go for it.
            self.blocks += 1
            ang, d = self.r.uniform(-math.pi, math.pi), self.r.uniform(0.5, 1.5)
            q = in_field(hit.p + d * np.array([math.cos(ang), math.sin(ang)]))
            self.owner, self.kind, self.wait = None, "loose", self.t
            for team in ("opp", "mate"):
                grp = [a for a in self.agents if a.team == team]
                for a in grp:
                    if a.role == "chaser":
                        a.role = "support" if team == "opp" else "back"
                if grp:
                    c = min(grp, key=lambda a: float(np.linalg.norm(a.p - q)))
                    c.role, c.speed = "chaser", max(c.speed, 0.5)
            mouth = self.half_w - BALL_R - 0.05
            self.aim_y = float(self.r.uniform(-mouth, mouth))
            self._event("shot_blocked_by_" + hit.team)
            return ("launch", np.array([q[0], q[1], BALL_R]), np.zeros(3))
        self.owner, self.shot_done, self.ball0_v = None, True, v
        self._event("shot_rushed" if rushed else "shot")
        return ("launch", p, v)

    def make_loose(self, q):
        """The keeper saved and left the ball at q: it is loose, the nearest player of each team goes for it (same
        rule as after a blocked shot). Used by gk_aftersave.py; nothing else calls it."""
        q = np.asarray(q, float)
        self.owner, self.kind, self.wait, self.shot_done = None, "loose", self.t, False
        for team in ("opp", "mate"):
            grp = [a for a in self.agents if a.team == team]
            for a in grp:
                if a.role == "chaser":
                    a.role = "support" if team == "opp" else "back"
            if grp:
                c = min(grp, key=lambda a: float(np.linalg.norm(a.p - q)))
                c.role, c.speed = "chaser", max(c.speed, 0.5)
        mouth = self.half_w - BALL_R - 0.05
        self.aim_y = float(self.r.uniform(-mouth, mouth))
        self.ball_p = np.array([q[0], q[1], BALL_R])

    def _blocker(self, shooter, p, v):
        """First robot (either team, not the shooter) on the way of the shot, or None."""
        if v[0] >= -1e-3:
            return None
        sp = float(np.linalg.norm(v[:2]))
        u2 = v[:2] / sp
        best, best_s = None, 1e9
        for a in self.agents:
            if a is shooter:
                continue
            rel = a.p - p[:2]
            s_ = float(rel @ u2)                         # distance along the shot
            if s_ < 0.3 or a.p[0] < 0.2:
                continue
            if abs(float(rel[0] * u2[1] - rel[1] * u2[0])) > (BLOCK_R_DEF if a.team == "mate" else BLOCK_R):
                continue
            T = s_ / sp
            if p[2] + v[2] * T - 0.5 * G * T * T > BLOCK_Z:   # the ball flies over the robot
                continue
            if s_ < best_s:
                best, best_s = a, s_
        return best

    def _pass(self, o):
        b = self.ball_xy_of(o)
        p = np.array([b[0], b[1], BALL_R])
        v = self._launch(p, self.receiver.p, 3.5)
        self.owner, self.passed, self.t_pass = None, True, self.t
        self._event("pass")
        return ("launch", p, v)

    def hypothesis(self, rng, pos_sigma=0.0, bias=None):
        """What the keeper can imagine: same visible state, hidden intentions redrawn from the prior."""
        import copy
        h = copy.deepcopy(self)
        h.r = np.random.RandomState(int(rng.randint(2 ** 31)))
        r = h.r
        if h.owner is not None and not h.shot_done:
            if h.kind == "cross":
                h.cross_pt = None if r.rand() < 0.3 else h.cross_pt   # it may also cut inside and shoot itself
                if h.cross_pt is None:
                    h.kind = "one_v_one"
            if h.kind in ("shot", "wide", "one_v_one") and h.t < h.wait + 1e-6:
                h.kind = "shot" if r.rand() < 0.4 else "one_v_one"   # will it shoot from here or carry on?
                h.wait = h.t + float(r.uniform(0.0, 2.0))
            # it has not shot yet: its shooting line must still be ahead of where it is now
            h.shoot_x = float(r.uniform(1.5, max(1.6, min(8.0, float(h.owner.p[0]) - 0.05)))) if h.t >= h.wait \
                else float(r.uniform(1.5, 8.0))
            h.press_d = float(r.uniform(1.0, 2.5)) if r.rand() < 0.5 else 0.0
            h.weave = float(r.uniform(0.8, 1.6)) if r.rand() < 0.2 else 0.0
            h.pass_x = float(r.uniform(4.0, 7.0)) if h.kind != "cross" else float(r.uniform(1.2, max(1.3, float(h.owner.p[0]))))
            if h.kind == "cross":
                h.shoot_x = -1.0
        if pos_sigma > 0:   # the keeper only knows the others roughly
            for a in h.agents:
                a.p = a.p + r.normal(0.0, pos_sigma * (1.0 + 0.1 * float(np.linalg.norm(a.p))), 2)
            if ORIENT:      # and their heading too (own stream: the other draws do not change)
                ro = np.random.RandomState(int(rng.randint(2 ** 31)))
                for a in h.agents:
                    if a.h == a.h:
                        a.h = float(a.h + ro.normal(0.0, ORIENT_SIGMA))
        b = bias or {}       # a deliberately wrong belief about the opponents, to test robustness
        if h.owner is not None and not h.shot_done:
            if b.get("press") == "never":
                h.press_d = 0.0
            elif b.get("press") == "always":
                h.press_d = float(r.uniform(1.0, 2.5))
            if b.get("shoot") == "early":
                h.shoot_x = float(r.uniform(5.0, 8.0))
            elif b.get("shoot") == "late":
                h.shoot_x = float(r.uniform(1.5, 2.5))
            if b.get("no_pass"):
                h.receiver = None
        if b.get("speed_mult"):
            for a in h.agents:
                a.speed *= float(b["speed_mult"])
        h.shot_speed = float(r.uniform(3.0, 5.5))
        h.aerial, h.shot_z = bool(r.rand() < 0.3), float(r.uniform(0.5, 1.7))
        mouth = h.half_w - BALL_R - 0.05
        h.aim_y = float(r.uniform(-mouth, mouth)) if r.rand() < 0.85 else float(np.sign(r.uniform(-1, 1)) * (h.half_w + 0.6))
        for a in h.agents:
            if a.role in ("carrier", "chaser", "defender", "support", "back"):
                a.speed = float(a.speed * r.uniform(0.8, 1.25))   # speeds are only roughly known
        h.events = list(h.events)
        return h

    def _mate_clears(self, m, o, ball_p=None):
        b = self.ball_xy_of(o) if o is not None else np.asarray(ball_p[:2], float)
        p = np.array([b[0], b[1], BALL_R])
        v = self._launch(p, (FIELD_L / 2, float(np.sign(b[1]) or 1.0) * 5.0), 4.0)
        self.owner, self.shot_done = None, True
        self._event("mate_cleared")
        return ("launch", p, v)

    def _gk_wins(self, o):
        b = self.ball_xy_of(o)
        self.owner, self.shot_done = None, True
        self._event("gk_won")
        return ("launch", np.array([b[0], b[1], BALL_R]), np.zeros(3))

    # ------------------------------------------------------------------ what the selector sees
    def state(self, keeper_xy, ball_p, ball_v) -> dict:
        """Game state + predicates (ground truth; the runner adds its own perception on top)."""
        keeper_xy = np.asarray(keeper_xy, float)
        b = np.asarray(ball_p, float)[:2]
        act = [a for a in self.agents]
        mates = [a for a in act if a.team == "mate"]
        opps = [a for a in act if a.team == "opp"]

        def tmin(group):
            return min((float(np.linalg.norm(a.p - b)) / max(a.speed, 0.3) for a in group), default=float("inf"))
        t_gk = float(np.linalg.norm(keeper_xy - b)) / self.gk_speed
        t_mate, t_opp = tmin(mates), (0.0 if self.owner is not None and self.owner.team == "opp" else tmin(opps))
        goal = np.zeros(2)
        seg = goal - b
        L = max(float(np.linalg.norm(seg)), 1e-6)

        def between(a):   # goal-side of the ball and within 1 m of the ball-goal line
            s = float((a.p - b) @ seg) / (L * L)
            return 0.05 < s < 0.95 and float(np.linalg.norm(b + s * seg - a.p)) < 1.0
        n_def = sum(between(a) for a in mates)
        near = lambda g: sum(float(np.linalg.norm(a.p)) < 6.0 for a in g)  # noqa: E731
        return dict(
            kind=self.kind, t=round(self.t, 2),
            ball_zone=ball_zone(b), keeper_zone=keeper_zone(keeper_xy),
            corridor="central" if abs(float(b[1])) < PEN_AREA_W / 2 else "lateral",
            n_mates=len(mates), n_opps=len(opps), penalised_mates=self.penalised_mates, penalised_opps=self.penalised_opps,
            mates_near=near(mates), opps_near=near(opps), numeric=near(mates) + 1 - near(opps),
            defenders_between=n_def, opp_has_ball=self.owner is not None and self.owner.team == "opp",
            t_gk=round(t_gk, 2), t_mate=round(t_mate, 2), t_opp=round(t_opp, 2),
            is_1v1=bool(n_def == 0 and ball_zone(b) in ("own_half", "penalty_area", "goal_area")
                        and (self.owner is not None or t_opp < t_mate)),
            teammate_covers=bool(n_def >= 1 or t_mate < min(t_gk, t_opp) - 0.3),
            gk_arrives_first=bool(t_gk < min(t_mate, t_opp) - 0.3),
            ball_speed=round(float(np.linalg.norm(np.asarray(ball_v, float)[:2])), 2),
        )


# ---------------------------------------------------------------------- self-test without a simulator
def _selftest(n, seed):
    from collections import Counter
    kinds, sizes, ends, preds = Counter(), Counter(), Counter(), Counter()
    for e in range(n):
        s = Situation(seed, 0, e)
        kinds[s.kind] += 1
        sizes[(s.n_mates - s.penalised_mates + 1, s.n_opps - s.penalised_opps)] += 1
        off = sum(a.p[0] < 0 or a.p[0] > FIELD_L or abs(a.p[1]) > FIELD_W / 2 for a in s.agents)
        preds["pedine_fuori_campo"] += off
        keeper = np.array([0.3, 0.0])
        bp, bv = s.ball_p.copy(), np.zeros(3)
        st0 = s.state(keeper, bp, bv)
        for key in ("is_1v1", "teammate_covers", "gk_arrives_first"):
            preds[key] += st0[key]
        end = "nothing"
        for _ in range(int(12.0 / 0.02)):
            cmd = s.step(0.02, keeper, bp, bv)
            if cmd[0] in ("carry", "launch"):
                bp, bv = cmd[1].copy(), cmd[2].copy()
            else:                       # crude free flight / roll, only for this test
                sp = float(np.linalg.norm(bv[:2]))
                if bp[2] > BALL_R + 1e-3 or bv[2] > 0:
                    bv[2] -= G * 0.02
                elif sp > 0:
                    bv[:2] *= max(0.0, sp - 1.0 * 0.02) / sp
                bp = bp + bv * 0.02
                if bp[2] < BALL_R:
                    bp[2], bv[2] = BALL_R, 0.0
            preds["passi_con_pedina_fuori"] += any(a.p[0] < -1e-6 or abs(a.p[1]) > FIELD_W / 2 + 1e-6 for a in s.agents)
            if bp[0] < 0 and end == "nothing":
                end = "in_goal" if abs(bp[1]) < s.half_w and bp[2] < 1.9 else "out"
        ev = [n_ for _, n_ in s.events]
        ends[(s.kind if s.kind != "shot" or "opp_won" not in ev else "loose>opp", ",".join(ev) or "-", end)] += 1
    print("famiglie:", dict(kinds))
    print("squadre attive (noi incluso il portiere, loro):", sorted(sizes.items()))
    print("predicati all'inizio:", {k: f"{100 * v / n:.0f}%" for k, v in preds.items()})
    print("esiti con portiere fermo sulla linea (famiglia, eventi, fine): ")
    for key, c in sorted(ends.items(), key=lambda kv: -kv[1])[:24]:
        print(f"  {c:5d}  {key}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    _selftest(a.n, a.seed)
