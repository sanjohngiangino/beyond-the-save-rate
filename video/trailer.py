"""Cinematic trailer for the paper, cut from the physics state logs (sl.bin + sl.mjb) of the talk videos.

  MUJOCO_GL=egl ./venv/bin/python trailer.py --out trailer/trailer.mp4            full render (+ trailer.wav)
  MUJOCO_GL=egl ./venv/bin/python trailer.py --sheet trailer/sheet.png           three stills per shot, for checking

Night look (dark sky and surround), 2.39:1 bars, vignette, moving camera, slow motion, title cards.
The danger number comes from the json dumps written by render_sl_danger.py --dump (same formula as the talk videos).
"""
import argparse, json, math, os
from pathlib import Path
import numpy as np, mujoco
from PIL import Image, ImageDraw, ImageFont, ImageFilter

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=None)
ap.add_argument("--sheet", default=None)
ap.add_argument("--only", type=int, nargs="*", default=None, help="indices of the sequence items to render")
a = ap.parse_args()

W, H, FPS = 1920, 1080, 30
BAR = int(round((H - W / 2.39) / 2))
FB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FR = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
RED = (200, 45, 40)


def font(size, bold=True):
    return ImageFont.truetype(FB if bold else FR, size)


def spaced(dr, xy, text, f, fill, spacing=0, anchor="m"):
    """Text with letter spacing; xy is the centre (anchor m) or the left end (anchor l) of the baseline box."""
    ws = [dr.textlength(c, font=f) for c in text]
    total = sum(ws) + spacing * (len(text) - 1)
    x = xy[0] - total / 2 if anchor == "m" else (xy[0] - total if anchor == "r" else xy[0])
    for c, w in zip(text, ws):
        dr.text((x, xy[1]), c, font=f, fill=fill)
        x += w + spacing
    return total


# vignette mask (computed once)
yy, xx = np.mgrid[0:H, 0:W]
rr = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
VIG = np.clip(1.0 - 0.55 * np.clip(rr - 0.45, 0, None) ** 1.6, 0.25, 1.0)[..., None].astype(np.float32)


def grade(arr, fade=1.0):
    x = arr.astype(np.float32) / 255.0
    x = (x - 0.5) * 1.12 + 0.5                       # contrast
    lum = x.mean(axis=2, keepdims=True)
    x = lum + (x - lum) * 0.92                       # a little less saturation
    x[..., 0] *= 1.03; x[..., 2] *= 0.97             # warm
    x = np.clip(x, 0, 1) * VIG * fade
    out = (x * 255).astype(np.uint8)
    out[:BAR] = 0; out[H - BAR:] = 0
    return out


def smooth(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


class Take:
    """One state log with its model, restyled for the night look."""
    cache = {}

    def __init__(self, d):
        d = Path(d)
        m = mujoco.MjModel.from_binary_path(str(d / "sl.mjb"))
        m.vis.global_.offwidth, m.vis.global_.offheight = W, H
        m.vis.quality.shadowsize = 8192
        m.vis.global_.fovy = 38
        # night look: dark sky, dark surround outside the pitch
        for i in range(m.ntex):
            if m.tex_type[i] == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
                n = m.tex_width[i] * m.tex_height[i] * m.tex_nchannel[i] if hasattr(m, "tex_nchannel") else m.tex_width[i] * m.tex_height[i] * 3
                adr = m.tex_adr[i]
                buf = np.frombuffer(m.tex_data, dtype=np.uint8) if not isinstance(m.tex_data, np.ndarray) else m.tex_data
                buf[adr:adr + n] = 9
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, "grid_mat")
        if gid >= 0:
            m.mat_rgba[gid] = [0.035, 0.04, 0.045, 1.0]
        m.vis.headlight.ambient[:] = [0.22, 0.22, 0.24]
        m.vis.headlight.diffuse[:] = [0.42, 0.42, 0.44]
        self.m, self.d = m, mujoco.MjData(m)
        raw = (d / "sl.bin").read_bytes()
        nq = int(np.frombuffer(raw[:4], np.int32)[0]); assert nq == m.nq
        body = raw[4:]
        for dt in (np.float64, np.float32):
            arr = np.frombuffer(body, dtype=dt)
            if arr.size % (nq + 1) == 0:
                rec = arr.reshape(-1, nq + 1).astype(np.float64)
                if np.all(np.diff(rec[:50, 0]) > 0) and rec[1, 0] - rec[0, 0] < 0.1:
                    break
        self.rec, self.T, self.n = rec, rec[:, 0], len(rec)
        self.r = mujoco.Renderer(m, H, W)
        self.opt = mujoco.MjvOption()
        for i in range(len(self.opt.geomgroup)):
            self.opt.geomgroup[i] = 0 if i in (3, 4) else 1
        self.cam = mujoco.MjvCamera()

    @classmethod
    def get(cls, d):
        if d not in cls.cache:
            cls.cache.clear()                       # one 313 MB model at a time
            cls.cache[d] = cls(d)
        return cls.cache[d]

    def qpos(self, t):
        T, rec, m = self.T, self.rec, self.m
        k = min(max(int(np.searchsorted(T, t)), 1), self.n - 1)
        ta, tb = T[k - 1], T[k]
        w = 0.0 if tb <= ta else min(max((t - ta) / (tb - ta), 0), 1)
        q = (1 - w) * rec[k - 1, 1:] + w * rec[k, 1:]
        for j in range(m.njnt):
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                a0 = m.jnt_qposadr[j] + 3
                q[a0:a0 + 4] /= np.linalg.norm(q[a0:a0 + 4])
        return q

    def render(self, t, look, dist, az, el, fixed=None):
        self.d.qpos[:] = self.qpos(t)
        mujoco.mj_forward(self.m, self.d)
        c = self.cam
        if fixed is not None:
            c.type = mujoco.mjtCamera.mjCAMERA_FIXED
            c.fixedcamid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, fixed)
        else:
            c.type = mujoco.mjtCamera.mjCAMERA_FREE
            c.lookat[:] = look; c.distance = dist; c.azimuth = az; c.elevation = el
        self.r.update_scene(self.d, c, self.opt)
        return self.r.render()

    def ball(self, t):
        return self.qpos(t)[0:3]


def danger_at(dump, t):
    if dump is None:
        return None
    return float(np.interp(t, dump["t"], dump["d"]))


def colour(v):
    lo, mid, hi = np.array([70, 190, 100]), np.array([240, 170, 60]), np.array([225, 55, 45])
    c = lo + (mid - lo) * (v / 0.3) if v < 0.3 else mid + (hi - mid) * min((v - 0.3) / 0.4, 1.0)
    return tuple(int(x) for x in c)


def overlay(arr, caption=None, danger=None, alpha=1.0):
    im = Image.fromarray(arr)
    dr = ImageDraw.Draw(im, "RGBA")
    al = int(255 * alpha)
    if caption:
        f = font(34)
        spaced(dr, (W / 2 + 2, H - BAR - 84 + 2), caption, f, (0, 0, 0, int(al * 0.7)), spacing=6)
        spaced(dr, (W / 2, H - BAR - 84), caption, f, (245, 244, 238, al), spacing=6)
    if danger is not None:
        x1, y0 = W - 90, BAR + 44
        spaced(dr, (x1, y0), "DANGER", font(22), (230, 230, 225, int(al * 0.85)), spacing=7, anchor="r")
        txt = "%d%%" % round(100 * danger)
        f = font(92)
        w = dr.textlength(txt, font=f)
        dr.text((x1 - w + 3, y0 + 30 + 3), txt, font=f, fill=(0, 0, 0, int(al * 0.6)))
        dr.text((x1 - w, y0 + 30), txt, font=f, fill=colour(danger) + (al,))
    return np.asarray(im)


def card(lines, u, dur, logos=None):
    """Black card. lines: list of (text, size, colour, spacing, dy). u in [0,1] over the card."""
    im = Image.new("RGB", (W, H), (0, 0, 0))
    dr = ImageDraw.Draw(im, "RGBA")
    t = u * dur
    al = smooth(t / 0.5) * smooth((dur - t) / 0.45)
    zoom = 1.0 + 0.03 * u                                  # slow push-in on the text
    for text, size, col, sp, dy in lines:
        f = font(int(size * zoom))
        spaced(dr, (W / 2, H / 2 + dy * zoom - size * zoom / 2), text, f, tuple(col) + (int(255 * al),), spacing=sp * zoom)
    if logos:
        # logos drawn in white from their alpha channel, in one row, same height
        hh = 118
        ims = []
        for lp_ in logos:
            lg = Image.open(lp_).convert("RGBA"); lg = lg.crop(lg.split()[3].point(lambda v: 255 if v > 24 else 0).getbbox())
            lg = lg.resize((int(lg.width * hh / lg.height), hh), Image.LANCZOS)
            ims.append(lg)
        gap = 90
        total = sum(i.width for i in ims) + gap * (len(ims) - 1)
        x = int(W / 2 - total / 2); y = H - BAR - hh - 30
        for lg in ims:
            mask = lg.split()[3].point(lambda v: int(v * al))
            im.paste(Image.new("RGB", lg.size, (245, 244, 238)), (x, y), mask)
            x += lg.width + gap
    arr = np.asarray(im).copy()
    arr[:BAR] = 0; arr[H - BAR:] = 0
    return arr


R = os.environ.get("TRAILER_ROOT", "./")  # folder with the state logs (sl.bin + sl.mjb) and danger dumps
WHITE, GREY, AMBER = (245, 244, 238), (165, 168, 165), (240, 170, 60)

# Sequence. shot: dir, t0, t1, slow, cam start, cam end, each cam = (look xyz | None, ball weight, dist, az, el)
SEQ = [
    dict(kind="card", dur=2.6, lines=[("EVERY SAVE COUNTS AS A SUCCESS", 58, WHITE, 10, 0)]),
    dict(kind="shot", dir="reb3_bh", dump="out10/reb3.json", t0=2.50, t1=3.30, slow=0.22,
         c0=((-6.5, 0.0, 0.95), 0.0, 3.6, 150, -4), c1=((-6.5, 0.0, 0.95), 0.0, 2.9, 176, -6)),
    dict(kind="card", dur=2.2, lines=[("BUT THE BALL IS STILL THERE", 58, WHITE, 10, 0)]),
    dict(kind="shot", dir="reb3_bh", dump="out10/reb3.json", t0=3.5, t1=5.25, slow=0.55,
         c0=((-5.6, -0.2, 0.45), 0.6, 4.6, 118, -7), c1=((-5.6, -0.2, 0.45), 0.6, 3.4, 150, -9)),
    dict(kind="shot", dir="reb3_bh", dump="out10/reb3.json", t0=5.25, t1=5.95, slow=0.16,
         c0=((-6.2, -0.5, 0.7), 0.0, 4.6, 200, -16), c1=((-6.4, -0.6, 0.7), 0.0, 3.6, 188, -12)),
    dict(kind="card", dur=3.6, lines=[("BEYOND THE SAVE RATE", 104, WHITE, 14, -20),
                                      ("DANGER AFTER THE SAVE  ·  CAPABILITY-CONDITIONED DECISIONS", 28, AMBER, 6, 70)]),
    dict(kind="shot", dir="reb3_sel", dump="out13/b.json", t0=3.25, t1=3.85, slow=0.2, caption="MEASURE WHAT A SAVE LEAVES BEHIND",
         c0=((-6.4, 0.0, 1.0), 0.0, 3.4, 20, -8), c1=((-6.4, 0.0, 1.0), 0.0, 2.8, -6, -5)),
    dict(kind="shot", dir="reb3_sel", dump="out13/b.json", t0=4.3, t1=5.4, slow=0.5, caption="A CARD OF WHAT THE ROBOT CAN DO",
         c0=((-5.4, 0.2, 0.5), 0.5, 5.2, 150, -8), c1=((-5.4, 0.2, 0.5), 0.5, 3.8, 172, -8)),
    dict(kind="shot", dir="reb3_sel", dump="out13/b.json", t0=5.4, t1=6.25, slow=0.2, caption="A SELECTOR THAT DECIDES WHEN TO MOVE",
         c0=((-5.3, 0.1, 0.55), 0.25, 4.2, 208, -9), c1=((-5.0, -0.2, 0.6), 0.25, 5.2, 196, -11)),
    dict(kind="shot", dir="v_case_sel_ok", dump="trailer/case_sel.json", t0=3.35, t1=4.1, slow=0.4,
         c0=((-2.6, -0.7, 0.6), 0.3, 4.6, 92, -8), c1=((-2.6, -0.7, 0.6), 0.3, 3.8, 116, -8)),
    dict(kind="shot", dir="pass3c_sel", dump="out14/b.json", t0=6.45, t1=6.95, slow=0.3,
         c0=((-6.6, 0.4, 0.95), 0.0, 3.2, 204, -5), c1=((-6.6, 0.4, 0.95), 0.0, 2.8, 190, -5)),
    dict(kind="shot", dir="pass3c_sel", dump="out14/b.json", t0=9.55, t1=10.2, slow=0.3,
         c0=((-5.0, 1.6, 0.6), 0.2, 5.0, 150, -14), c1=((-4.8, 1.9, 0.6), 0.2, 5.8, 140, -16)),
    dict(kind="card", dur=4.6, logos=[R + "trailer/logos/diag.png", R + "trailer/logos/hsr.png"],
         lines=[("BEYOND THE SAVE RATE", 84, WHITE, 12, -190),
                ("Danger After the Save and Capability-Conditioned Decisions", 34, GREY, 1, -105),
                ("for a Humanoid Goalkeeper", 34, GREY, 1, -57),
                ("J. M. A. MARCELO   ·   E. MUSUMECI   ·   V. SURIANI", 26, WHITE, 5, 20),
                ("WORKSHOP ON HUMANOID SOCCER ROBOTS  ·  IEEE-RAS HUMANOIDS 2026", 22, AMBER, 5, 72),
                ("All results in physics simulation (MuJoCo)", 20, GREY, 1, 120)]),
]


def shot_frames(s):
    tk = Take.get(R + s["dir"])
    dump = json.loads(Path(R + s["dump"]).read_text()) if s.get("dump") and Path(R + s["dump"]).exists() else None
    n = max(int(round((s["t1"] - s["t0"]) / s["slow"] * FPS)), 2)
    # ball track smoothed over 0.3 s of simulated time so the follow camera does not jitter
    for k in range(n):
        u = k / (n - 1)
        t = s["t0"] + u * (s["t1"] - s["t0"])
        e = smooth(u)
        (l0, bw0, d0, az0, el0), (l1, bw1, d1, az1, el1) = s["c0"], s["c1"]
        look = (1 - e) * np.array(l0) + e * np.array(l1)
        bw = (1 - e) * bw0 + e * bw1
        if bw > 0:
            b = np.mean([tk.ball(t + dt) for dt in (-0.15, -0.075, 0.0, 0.075, 0.15)], axis=0)
            b[2] = min(b[2], 1.0)
            look = (1 - bw) * look + bw * b
        arr = tk.render(t, look, (1 - e) * d0 + e * d1, (1 - e) * az0 + e * az1, (1 - e) * el0 + e * el1)
        fade = smooth(k / 7.0) * smooth((n - 1 - k) / 7.0)
        arr = grade(arr, fade)
        arr = overlay(arr, s.get("caption"), danger_at(dump, t), alpha=fade)
        yield arr


def frames_of(s):
    if s["kind"] == "card":
        n = int(round(s["dur"] * FPS))
        for k in range(n):
            yield card(s["lines"], k / (n - 1), s["dur"], s.get("logos"))
    else:
        yield from shot_frames(s)


if a.sheet:
    tiles = []
    for i, s in enumerate(SEQ):
        if a.only and i not in a.only:
            continue
        fr = list(frames_of(s))
        for j in (len(fr) // 6, len(fr) // 2, len(fr) * 5 // 6):
            tiles.append(Image.fromarray(fr[j]).resize((640, 360)))
    cols = 3
    rows = math.ceil(len(tiles) / cols)
    sh = Image.new("RGB", (cols * 640, rows * 360))
    for i, tl in enumerate(tiles):
        sh.paste(tl, ((i % cols) * 640, (i // cols) * 360))
    Path(a.sheet).parent.mkdir(parents=True, exist_ok=True)
    sh.save(a.sheet)
    print("sheet", a.sheet, len(tiles))

if a.out:
    import imageio.v2 as iio
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    wr = iio.get_writer(a.out, fps=FPS, codec="libx264", quality=9, macro_block_size=8)
    marks, k = [], 0
    for i, s in enumerate(SEQ):
        marks.append(dict(i=i, kind=s["kind"], start=k / FPS))
        for fr in frames_of(s):
            wr.append_data(fr); k += 1
        marks[-1]["end"] = k / FPS
        print("item", i, s["kind"], "%.2f-%.2f s" % (marks[-1]["start"], marks[-1]["end"]), flush=True)
    wr.close()
    Path(a.out).with_suffix(".json").write_text(json.dumps(marks))
    print("video", a.out, k, "frames", "%.1f s" % (k / FPS))
