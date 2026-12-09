"""render_sl.py plus a danger gauge.

Danger at time t (illustrative, Eq. (1) of the paper evaluated on the positions of the physics run):
    D = P_first * P_goal * w
  P_first : chance that an opponent plays the ball before the keeper has kicked it away, from the walking times
            (speed V of these runs, T_KICK for the keeper to kick), logistic with scale TAU
  P_goal  : mean over 7 aim points of the save model of the capability card (e3v7c) for a 6 m/s shot at 0.85 m, keeper where it stands
            (gk_aftersave.shot_vs_keeper)
  w       : 1 with the ball within D0 of the goal line, falling to 0 at D1 (a shot from far is not taken)
While the ball flies fast the last value is held; after a goal D = 1.

  MUJOCO_GL=egl python render_sl_danger.py <dir> --keeper 0 --opps 1 --t0 .. --t1 .. --out x.mp4 [--dmax-t T]
"""
import argparse, math, os, sys
from pathlib import Path
import numpy as np, mujoco
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sage"))
import gk_subbuteo as S  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("--t0", type=float, default=0.0)
ap.add_argument("--t1", type=float, default=1e9)
ap.add_argument("--fps", type=int, default=30)
ap.add_argument("--slow", type=float, default=1.0)
ap.add_argument("--w", type=int, default=1920)
ap.add_argument("--h", type=int, default=1080)
ap.add_argument("--cam", default="-4.6,0.2,0.55,7.5,150,-16")
ap.add_argument("--out", default=None)
ap.add_argument("--title", default="")
ap.add_argument("--captions", default="")
ap.add_argument("--keeper", type=int, default=0, help="index of the keeper among the robots of the scene")
ap.add_argument("--opps", type=int, nargs="+", default=[1])
ap.add_argument("--mates", type=int, nargs="*", default=[])
ap.add_argument("--g0", type=float, default=None, help="graph starts at this time (default t0)")
ap.add_argument("--g1", type=float, default=None, help="graph ends at this time (default t1)")
ap.add_argument("--agg", default="max", help="max = best aim point as in Eq.(1) of the paper, mean = average")
ap.add_argument("--shotz", type=float, default=None)
ap.add_argument("--now", action="store_true", help="no distance weight")
ap.add_argument("--dump", default=None, help="write the danger series here (json)")
ap.add_argument("--nograph", action="store_true")
a = ap.parse_args()
AGG = a.agg

GOAL_X, HALF_W, BAR = -7.0, 1.2, 1.8
V, T_KICK, TAU, D0, D1, NQ_R = 1.5, 1.0, 0.4, 4.0, 8.0, 38
SHOT_Z, SHOT_V = (a.shotz if a.shotz is not None else 0.85), 6.0          # the shots of these runs: mid height, 6 m/s
S.SAVE_TAG = "e3v7c"
MODEL = S.make_model()
BALL_R = S.BALL_R

d0 = Path(a.dir)
m = mujoco.MjModel.from_binary_path(str(d0 / "sl.mjb"))
m.vis.global_.offwidth, m.vis.global_.offheight = a.w, a.h
m.vis.quality.shadowsize = 8192
m.vis.global_.fovy = 40
raw = (d0 / "sl.bin").read_bytes()
nq = int(np.frombuffer(raw[:4], np.int32)[0]); assert nq == m.nq
n = (len(raw) - 4) // (8 * (1 + nq))
rec = np.frombuffer(raw[4:4 + n * 8 * (1 + nq)], np.float64).reshape(n, 1 + nq)
T = rec[:, 0]


def sim_xy(p):                       # circus world -> simulator frame (x = distance from our goal line)
    return np.array([p[0] - GOAL_X, p[1]])


def robot(q, i):
    return sim_xy(q[7 + NQ_R * i: 9 + NQ_R * i])


def shot_vs_keeper(k, bp):
    mouth = HALF_W - BALL_R - 0.05
    vals = []
    for ay in np.linspace(-mouth, mouth, 9):
        d = np.array([0.0, ay]) - bp
        L = float(np.linalg.norm(d)); u = d / max(L, 1e-6)
        along = float((k - bp) @ u)
        if along <= 0.0 or along >= L:
            vals.append(1.0)
            continue
        lat = float(abs((k - bp)[0] * u[1] - (k - bp)[1] * u[0]))
        if along < 1.3:
            vals.append(0.95 / (1.0 + math.exp(-(lat - 0.33) / 0.035)))
            continue
        vals.append(MODEL.p_fall + (1.0 - MODEL.p_fall) * MODEL.p_goal(lat, SHOT_Z, max(along / SHOT_V, 0.05)))
    return max(vals) if AGG == "max" else sum(vals) / len(vals)


def danger_series(t_a, t_b, dt=0.05):
    ts, ds, parts = [], [], []
    last, scored = 0.0, False
    k_prev = None
    for t in np.arange(t_a, t_b + 1e-9, dt):
        k = min(max(int(np.searchsorted(T, t)), 1), n - 1)
        q = rec[k, 1:]
        b = sim_xy(q[0:2]); bz = q[2]
        kk = max(k - 3, 0)
        vb = (rec[k, 1:4] - rec[kk, 1:4]) / max(T[k] - T[kk], 1e-6)
        sp = float(np.hypot(vb[0], vb[1]))
        if (not scored) and b[0] < -0.02 and abs(b[1]) < HALF_W and bz < BAR:
            scored = True
        if scored:
            d = 1.0
        elif b[0] < -0.05:
            d = 0.0                            # ball over the end line outside the goal: out of play
        elif sp > 2.5:
            d = last if vb[0] < 0 else 0.0     # flying at the goal: hold; flying away: cleared
        else:
            kp = robot(q, a.keeper)
            t_k = float(np.linalg.norm(kp - b)) / V + T_KICK
            t_o = min(float(np.linalg.norm(robot(q, i) - b)) / V for i in a.opps)
            p_first = 1.0 / (1.0 + math.exp(-(t_k - t_o) / TAU))
            p_goal = shot_vs_keeper(kp, b)
            w = 1.0 if a.now else float(np.clip((D1 - b[0]) / (D1 - D0), 0.0, 1.0))
            d = p_first * p_goal * w
            parts.append((round(float(t), 2), round(p_first, 2), round(p_goal, 2), round(w, 2)))
        last = d
        ts.append(float(t)); ds.append(float(d))
    return np.array(ts), np.array(ds), parts


g0 = a.t0 if a.g0 is None else a.g0
g1 = min(a.t1 if a.g1 is None else a.g1, T[-1])
GT, GD, PARTS = danger_series(g0, g1)
# light smoothing (0.25 s) so the gauge does not flicker
ker = np.ones(5) / 5
GDs = np.convolve(np.pad(GD, 2, mode="edge"), ker, mode="valid")
GDs[GD >= 0.999] = 1.0
if a.dump:
    import json
    Path(a.dump).write_text(json.dumps(dict(t=GT.tolist(), d=GDs.tolist(), parts=PARTS)))
print("danger: start %.2f max %.2f end %.2f" % (GDs[0], GDs.max(), GDs[-1]))

d = mujoco.MjData(m)
r = mujoco.Renderer(m, a.h, a.w)
cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
lx, ly, lz, dist, az, el = map(float, a.cam.split(","))
opt = mujoco.MjvOption()
for i in range(len(opt.geomgroup)):
    opt.geomgroup[i] = 0 if i in (3, 4) else 1
caps = []
for c in filter(None, a.captions.split(";")):
    t, txt = c.split(":", 1); caps.append((float(t), txt))
B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
R_ = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
font, font2 = ImageFont.truetype(B, 40), ImageFont.truetype(R_, 30)
fg1, fg2, fg3 = ImageFont.truetype(B, 30), ImageFont.truetype(R_, 19), ImageFont.truetype(B, 54)


def qpos_at(t):
    k = min(max(int(np.searchsorted(T, t)), 1), n - 1)
    ta, tb = T[k - 1], T[k]
    w = 0.0 if tb <= ta else min(max((t - ta) / (tb - ta), 0), 1)
    q = (1 - w) * rec[k - 1, 1:] + w * rec[k, 1:]
    for j in range(m.njnt):
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            a0 = m.jnt_qposadr[j] + 3
            q[a0:a0 + 4] /= np.linalg.norm(q[a0:a0 + 4])
    return q


def colour(v):
    lo, mid, hi = np.array([52, 168, 83]), np.array([232, 163, 61]), np.array([200, 45, 40])
    c = lo + (mid - lo) * (v / 0.3) if v < 0.3 else mid + (hi - mid) * min((v - 0.3) / 0.4, 1.0)
    return tuple(int(x) for x in c)


def gauge(dr, t):
    x0, y0, gw, gh = a.w - 560, 100, 520, 250
    dr.rounded_rectangle([x0, y0, x0 + gw, y0 + gh], radius=14, fill=(10, 20, 16, 205))
    v = float(np.interp(t, GT, GDs))
    dr.text((x0 + 22, y0 + 14), "Danger", font=fg1, fill=(246, 245, 239))
    txt = "%d%%" % round(100 * v)
    dr.text((x0 + gw - 22 - dr.textlength(txt, font=fg3), y0 + 6), txt, font=fg3, fill=colour(v))
    px0, py0, pw, ph = x0 + 22, y0 + 82, gw - 44, gh - 122
    for f_ in (0.0, 0.5, 1.0):
        y = py0 + ph * (1 - f_)
        dr.line([px0, y, px0 + pw, y], fill=(255, 255, 255, 60), width=1)
    pts = [(px0 + pw * (tt - GT[0]) / max(GT[-1] - GT[0], 1e-6), py0 + ph * (1 - dd)) for tt, dd in zip(GT, GDs) if tt <= t]
    for i in range(1, len(pts)):
        vv = float(GDs[i])
        dr.line([pts[i - 1], pts[i]], fill=colour(vv), width=5)
    if pts:
        x, y = pts[-1]
        dr.ellipse([x - 7, y - 7, x + 7, y + 7], fill=colour(v))
    dr.text((px0, y0 + gh - 34), "P(opponent first on the ball) x P(its shot scores)", font=fg2, fill=(200, 205, 200))


def frame(t):
    d.qpos[:] = qpos_at(t)
    mujoco.mj_forward(m, d)
    cam.lookat[:] = [lx, ly, lz]; cam.distance = dist; cam.azimuth = az; cam.elevation = el
    r.update_scene(d, cam, opt)
    im = Image.fromarray(r.render())
    dr = ImageDraw.Draw(im, "RGBA")
    txt = [c for tc, c in caps if t >= tc]
    if a.title:
        dr.rectangle([0, 0, a.w, 70], fill=(10, 20, 16, 215))
        dr.text((32, 14), a.title, font=font, fill=(246, 245, 239))
    if txt:
        dr.rectangle([0, a.h - 64, a.w, a.h], fill=(10, 20, 16, 215))
        dr.text((32, a.h - 50), txt[-1], font=font2, fill=(232, 163, 61))
    if not a.nograph:
        gauge(dr, t)
    return im


if a.out:
    import imageio.v2 as iio
    t1 = min(a.t1, T[-1])
    wr = iio.get_writer(a.out, fps=a.fps, codec="libx264", quality=8, macro_block_size=8)
    t = a.t0; dt = a.slow / a.fps; k = 0
    while t <= t1:
        wr.append_data(np.asarray(frame(t)))
        t += dt; k += 1
    wr.close()
    print("video", a.out, k, "frames")
