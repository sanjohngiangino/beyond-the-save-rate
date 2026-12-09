"""Opponents the keeper has never planned or trained against (reviewer request: evaluation outside the planning
models). Three carrier behaviours that are NOT in the selector's prior (Situation.hypothesis) and were never in
the training situations of the learned policies:
  lob      shoots a high ball as soon as the keeper is more than 1.5 m off its line and within 4 m
  dribble  never shoots early under pressure; side-steps away from the keeper when it comes within 2.5 m
  patient  stops 6-8 m from the goal and waits up to 4-7 s; shoots if the keeper comes more than 2 m off its line
install() patches gk_situations.Situation: every situation draws one of the three (it only matters when a carrier
dribbles: one_v_one, covered, cross). The hypotheses the selector imagines keep the ORIGINAL behaviours."""
import numpy as np
import gk_situations
from gk_situations import Situation

NOVEL = ("lob", "dribble", "patient")
# a second, different set, used to test a selector whose prior was widened with the first one:
#   closein  never shoots before 0.9-1.4 m from the goal line (closer than any shot in the prior), ignores pressure
#   cutback  passes to the opponent nearest to our goal as soon as the keeper comes within 3 m (no receiver was announced)
#   stopgo   runs for 1.2 s and stands for 1.2 s, in turns
NOVEL_B = ("closein", "cutback", "stopgo")
# third set: no hand-written behaviour, the carrier's parameters are drawn from ranges wider than the prior
# (shooting line 0.9-11 m instead of 1.5-8, reaction to pressure up to 4.5 m, shots up to 7.5 m/s, weave up to
# 3 m, and with probability 0.3 each a lob, a side-step and a wait with random thresholds)
SETS = {"none": (), "A": NOVEL, "B": NOVEL_B, "R": ("rand",)}
KINDS = ("one_v_one", "covered", "cross")


def install(styles=NOVEL):
    init0, step0, hyp0 = Situation.__init__, Situation.step, Situation.hypothesis

    def init(self, seed, env=0, episode=0, *a, **k):
        init0(self, seed, env, episode, *a, **k)
        r = np.random.RandomState((seed * 15485863 + episode * 32452843 + 5) % (2 ** 32))   # own stream: the situation is unchanged
        self.novel = str(r.choice(styles)) if len(styles) else None
        self.close_x = float(r.uniform(0.9, 1.4))
        self.rp = dict(shoot_x=float(r.uniform(0.9, 11.0)), press_d=float(r.uniform(0.5, 4.5)) if r.rand() < 0.5 else 0.0,
                       weave=float(r.uniform(0.0, 3.0)) if r.rand() < 0.4 else 0.0, shot_speed=float(r.uniform(3.0, 7.5)),
                       lob=(float(r.uniform(1.0, 3.0)), float(r.uniform(3.0, 6.0))) if r.rand() < 0.3 else None,
                       side=float(r.uniform(1.5, 3.5)) if r.rand() < 0.3 else None,
                       hold=(float(r.uniform(5.0, 9.0)), float(r.uniform(1.0, 7.0)), float(r.uniform(1.5, 3.0))) if r.rand() < 0.3 else None)
        self.rp_set = False
        self.hold_x, self.hold_t, self.nv_done = float(r.uniform(6.0, 8.0)), float(r.uniform(4.0, 7.0)), False

    def step(self, dt, keeper_xy, ball_p, ball_v):
        nv, o = getattr(self, "novel", None), self.owner
        if nv and o is not None and o.role == "carrier" and self.kind in KINDS and not self.shot_done and self.t >= self.wait:
            kx = np.asarray(keeper_xy, float)
            d = float(np.linalg.norm(kx - self.ball_xy_of(o)))
            if nv == "lob" and kx[0] > 1.5 and 0.75 < d < 4.0:
                self.t += dt
                self.aerial, self.shot_z = True, 1.75
                self._event("novel_lob")
                return self._shoot(o)
            if nv == "dribble":
                self.press_d = 0.0
                if 0.75 < d < 2.5:
                    away = float(np.sign(o.p[1] - kx[1]) or 1.0)
                    o.p = o.p + np.array([0.0, away * o.speed * dt])
                    o.p[1] = float(np.clip(o.p[1], -6.5, 6.5))
            if nv == "rand":
                q = self.rp
                if not self.rp_set:
                    self.rp_set = True
                    if self.kind != "cross":
                        self.shoot_x = q["shoot_x"]
                    self.press_d, self.weave, self.shot_speed = q["press_d"], q["weave"], q["shot_speed"]
                if q["lob"] and kx[0] > q["lob"][0] and 0.75 < d < q["lob"][1]:
                    self.t += dt
                    self.aerial, self.shot_z = True, 1.75
                    self._event("novel_lob")
                    return self._shoot(o)
                if q["side"] and 0.75 < d < q["side"]:
                    away = float(np.sign(o.p[1] - kx[1]) or 1.0)
                    o.p = o.p + np.array([0.0, away * o.speed * dt])
                    o.p[1] = float(np.clip(o.p[1], -6.5, 6.5))
                if q["hold"] and not self.nv_done and o.p[0] <= q["hold"][0]:
                    if kx[0] > q["hold"][2] and d > 0.75:
                        self.t += dt
                        self.nv_done = True
                        self._event("novel_hold_shot")
                        return self._shoot(o)
                    if self.t < self.wait + q["hold"][1]:
                        sp, o.speed = o.speed, 1e-6
                        out = step0(self, dt, keeper_xy, ball_p, ball_v)
                        o.speed = sp
                        return out
                    self.nv_done = True
            if nv == "closein":
                self.press_d, self.shoot_x = 0.0, min(self.shoot_x, self.close_x)
            if nv == "cutback" and self.receiver is None and not self.passed and 0.75 < d < 3.0:
                others = [a for a in self.agents if a.team == "opp" and a is not o and a.p[0] < 8.0]
                if others:
                    self.receiver = min(others, key=lambda a: float(np.linalg.norm(a.p)))
                    self.receiver.role = "receiver"
                    self.t += dt
                    self._event("novel_cutback")
                    return self._pass(o)
            if nv == "stopgo" and ((self.t - self.wait) % 2.4) >= 1.2:
                sp, o.speed = o.speed, 1e-6
                out = step0(self, dt, keeper_xy, ball_p, ball_v)
                o.speed = sp
                return out
            if nv == "patient" and not self.nv_done and o.p[0] <= self.hold_x:
                if kx[0] > 2.0 and d > 0.75:
                    self.t += dt
                    self.nv_done = True
                    self._event("novel_patient_shot")
                    return self._shoot(o)
                if self.t < self.wait + self.hold_t:
                    sp, o.speed = o.speed, 1e-6
                    out = step0(self, dt, keeper_xy, ball_p, ball_v)
                    if self.owner is o:
                        o.speed = sp
                    else:
                        o.speed = sp
                    return out
                self.nv_done = True
        return step0(self, dt, keeper_xy, ball_p, ball_v)

    def hypothesis(self, rng, pos_sigma=0.0, bias=None):
        h = hyp0(self, rng, pos_sigma=pos_sigma, bias=bias)
        h.novel = None                      # the keeper imagines the opponents it knows ...
        wp = (bias or {}).get("novel_prior")
        if wp:                              # ... unless its prior was widened with some of the new behaviours
            if h.r.rand() < (bias or {}).get("novel_p", 0.6):
                h.novel = str(h.r.choice(wp))
            h.hold_x, h.hold_t, h.nv_done = float(h.r.uniform(6.0, 8.0)), float(h.r.uniform(4.0, 7.0)), False
        return h

    Situation.__init__, Situation.step, Situation.hypothesis = init, step, hypothesis
