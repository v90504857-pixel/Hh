#!/usr/bin/env python3
"""
Karl Bushby map-short renderer  (720x1280, 30 fps)

  python prep_texture.py            # once: builds the terrain texture
  python render.py                  # renders output/karl_bushby_full.mp4 (uses all CPU cores)
  python render.py --workers 4
  python render.py --test 5 30 60   # writes output/test.png with frames at those seconds
  python render.py --range 0 300    # only frames 0..299 -> output/part.mp4 (no audio)
"""
import json, math, os, subprocess, sys, argparse
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from timeline import PHRASES, CAMERA, ROUTE_SCHEDULE, VIDEO_END

W, H, FPS = 720, 1280, 30
F = 1400.0
D = 1400.0
KD = math.pi / 180
AUDIO = os.path.join(HERE, "assets", "voiceover.mp3")
FONT = os.path.join(HERE, "assets", "Montserrat.ttf")
YEARS_TXT = "27"        # intro counter text (the voiceover says 27)


def C(r, g, b):
    return (b, g, r)


# =============================================================== textures
TEX = [cv2.cvtColor(np.load(os.path.join(HERE, "tex", f"L{k}.npy")), cv2.COLOR_RGB2BGR) for k in range(6)]


def ym(lat):
    lat = np.clip(lat, -85, 85)
    return np.degrees(np.log(np.tan(np.pi / 4 + np.radians(lat) / 2)))


def yinv(y):
    return np.degrees(2 * np.arctan(np.exp(np.radians(y))) - np.pi / 2)


def sh(lon):
    """Unroll: Americas are put to the east of Asia so the walk is one continuous strip."""
    return lon + 360 if lon < -30 else lon


def G(lon, lat):
    return np.array([sh(lon), float(ym(lat))])


def smooth(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


# =============================================================== route
#            name, lon, lat, mode of the leg that ARRIVES here ('w' walk / 's' swim)
WPS = [
    ("Punta Arenas", -70.91, -53.16, "w"), ("Santiago", -70.65, -33.45, "w"), ("Arica", -70.30, -18.5, "w"),
    ("Lima", -77.04, -12.05, "w"), ("Quito", -78.5, -0.2, "w"), ("Medellin", -75.6, 6.25, "w"),
    ("Turbo", -76.7, 8.1, "w"),
    ("Darien1", -77.3, 7.95, "w"), ("Darien2", -77.65, 8.45, "w"), ("Darien3", -77.95, 8.15, "w"),
    ("Darien4", -78.35, 8.7, "w"), ("Darien5", -78.85, 9.05, "w"),
    ("Panama City", -79.5, 9.0, "w"),                                              # 12
    ("Guatemala", -90.5, 14.6, "w"), ("Mexico City", -99.1, 19.4, "w"), ("Los Angeles", -118.2, 34.0, "w"),
    ("Vancouver", -123.1, 49.3, "w"), ("Anchorage", -149.9, 61.2, "w"),
    ("Wales AK", -168.0, 65.6, "w"), ("Chukotka", -169.7, 66.0, "w"),             # 18, 19
    ("Anadyr", 177.5, 64.7, "w"), ("Yakutsk", 129.7, 62.0, "w"), ("Irkutsk", 104.3, 52.3, "w"),
    ("Ulaanbaatar", 106.9, 47.9, "w"), ("Urumqi", 87.6, 43.8, "w"), ("Almaty", 76.9, 43.2, "w"),
    ("Tashkent", 69.2, 41.3, "w"), ("Bukhara", 64.4, 39.8, "w"), ("Nukus", 59.6, 42.5, "w"),
    ("Aktau", 51.2, 43.65, "w"),                                                   # 29
    ("Baku", 49.85, 40.4, "s"),                                                    # 30 (swim)
    ("Tbilisi", 44.8, 41.7, "w"), ("Ankara", 32.9, 39.9, "w"), ("Istanbul", 29.0, 41.0, "w"),
    ("Sofia", 23.3, 42.7, "w"), ("Budapest", 19.0, 47.5, "w"), ("Munich", 11.6, 48.1, "w"),  # 36
    ("Paris", 2.35, 48.85, "w"), ("Calais", 1.85, 50.95, "w"),                     # 38
    ("Dover", 1.32, 51.13, "s"),                                                   # 39 (swim)
    ("London", -0.1, 51.5, "w"), ("Hull", -0.33, 53.74, "w"),                      # 40, 41
]


def build_route():
    P = np.array([G(lon, lat) for _, lon, lat, _ in WPS])
    mode = [m for *_, m in WPS]
    n = len(P)
    pts, idx = [], []
    for i in range(n - 1):
        idx.append(len(pts))
        a, b = P[i], P[i + 1]
        L = float(np.hypot(*(b - a)))
        if mode[i + 1] == "s":
            for t in np.linspace(0, 1, 30, endpoint=False):
                pts.append(a + (b - a) * t)
            continue
        d0 = (P[i + 1] - P[i - 1]) if (i > 0 and mode[i] != "s") else (b - a)
        d1 = (P[i + 2] - P[i]) if (i + 2 < n and mode[i + 2] != "s") else (b - a)
        d0 = d0 / (np.hypot(*d0) + 1e-9) * L
        d1 = d1 / (np.hypot(*d1) + 1e-9) * L
        steps = int(np.clip(L * 2, 6, 40))
        for t in np.linspace(0, 1, steps, endpoint=False):
            h00 = 2 * t**3 - 3 * t**2 + 1; h10 = t**3 - 2 * t**2 + t
            h01 = -2 * t**3 + 3 * t**2; h11 = t**3 - t**2
            pts.append(h00 * a + h10 * d0 + h01 * b + h11 * d1)
    idx.append(len(pts))
    pts.append(P[-1])
    R = np.array(pts)
    seg = np.hypot(np.diff(R[:, 0]), np.diff(R[:, 1]))
    cum = np.concatenate([[0], np.cumsum(seg)])
    cum = cum / cum[-1]
    return R, cum, np.array(idx), P


ROUTE, ROUTE_CUM, WP_IDX, WP_G = build_route()
WP_F = ROUTE_CUM[WP_IDX]
SWIMS = [(WP_F[29], WP_F[30]), (WP_F[38], WP_F[39])]
F_BERING = float(WP_F[19])
PUNTA = WP_G[0]
HULL_G = WP_G[-1]
HULL_ARROW = np.array([359.67, float(ym(53.74))])   # same side as Chile for the intro arrow


def wp_frac(x):
    x = min(max(x, 0.0), len(WPS) - 1.0001)
    i = int(x)
    return float(WP_F[i] + (WP_F[i + 1] - WP_F[i]) * (x - i))


def route_upto(f):
    f = min(max(f, 0.0), 1.0)
    i = int(np.searchsorted(ROUTE_CUM, f))
    if i <= 0:
        return ROUTE[:1]
    a, b = ROUTE_CUM[i - 1], ROUTE_CUM[i]
    u = 0 if b == a else (f - a) / (b - a)
    tip = ROUTE[i - 1] + (ROUTE[i] - ROUTE[i - 1]) * u
    return np.vstack([ROUTE[:i], tip])


def route_slice(f0, f1):
    pa, pb = route_upto(f0), route_upto(f1)
    i0 = len(pa) - 1
    return np.vstack([pa[-1:], ROUTE[i0 + 1:len(pb) - 1] if len(pb) - 1 > i0 + 1 else np.zeros((0, 2)), pb[-1:]])


def sched(t):
    S = ROUTE_SCHEDULE
    if t <= S[0][0]:
        return S[0][1]
    for (t0, w0), (t1, w1) in zip(S[:-1], S[1:]):
        if t0 <= t < t1:
            if t1 == t0:
                return w1
            return w0 + (w1 - w0) * smooth((t - t0) / (t1 - t0)) if w0 != w1 else w0
    return S[-1][1]


# =============================================================== phrases / captions
def build_words():
    words = []
    for pi, (text, t0, t1, hl) in enumerate(PHRASES):
        ws = text.split()
        wts = [len(w) + 1 + (3 if w[-1] in ",." else 0) for w in ws]
        tot = float(sum(wts)); acc = 0.0; out = []
        for w, x in zip(ws, wts):
            out.append((w, t0 + (t1 - t0) * acc / tot, t0 + (t1 - t0) * (acc + x) / tot)); acc += x
        words.append(out)
    return words


WORDS = build_words()


def key(w):
    return w.strip(",.").lower()


def WT(pi, word, default=None):
    for w, a, b in WORDS[pi]:
        if key(w) == word:
            return a
    return default if default is not None else PHRASES[pi][1]


def build_chunks():
    chunks = []
    for pi, (text, t0, t1, hl) in enumerate(PHRASES):
        ws = WORDS[pi]
        groups, cur = [], []
        for item in ws:
            if cur and (len(" ".join([c[0] for c in cur] + [item[0]])) > 22 or len(cur) >= 4):
                groups.append(cur); cur = []
            cur.append(item)
        if cur:
            groups.append(cur)
        for gi, g in enumerate(groups):
            a = g[0][1]
            b = groups[gi + 1][0][1] if gi + 1 < len(groups) else t1 + 0.12
            chunks.append((a, b, [x[0] for x in g], hl))
    return chunks


CHUNKS = build_chunks()
T27 = WT(0, "27")
T1998 = WT(2, "1998")
A = T27

# =============================================================== camera
KD_ = KD


def K(t, lon, lat, s, th, ph):
    return (t, sh(lon), float(ym(lat)), s, th * KD, ph * KD)


def kraw(t, cx, lat, s, th, ph, raw_y=None):
    return (t, cx, (raw_y if raw_y is not None else float(ym(lat))), s, th * KD, ph * KD)


KEYS = [
    kraw(0.0, 23.2, 41.8, 72.0, -38, 58),
    kraw(1.9, 26, 42, 14.0, 0, 36),
    kraw(A + 1.2, 25, 43, 14.6, 8, 40),
    kraw(A + 3.0, 289, -30, 8.6, 18, 40),
    kraw(6.6, 279, -6, 8.0, -4, 37),
    kraw(7.5, 268, 0, 6.0, -8, 46, raw_y=-8),
    kraw(8.3, 230, 0, 4.8, -5, 44, raw_y=-8),
    kraw(9.2, 200, 0, 4.3, 0, 42, raw_y=-6),
    kraw(10.7, 192, 0, 4.2, 4, 42, raw_y=-6),
    kraw(12.9, 289.4, 0, 22.0, 24, 52, raw_y=-52),
    kraw(15.8, 290.2, 0, 14.0, -14, 54, raw_y=-44),
    kraw(18.45, 323, 0, 5.6, 0, 34, raw_y=-25),
] + [K(*c) for c in CAMERA]
KEYS.sort(key=lambda k: k[0])


def camera(t):
    for i in range(len(KEYS) - 1):
        a, b = KEYS[i], KEYS[i + 1]
        if a[0] <= t <= b[0]:
            u0 = (t - a[0]) / (b[0] - a[0])
            u = 1 - (1 - min(max(u0, 0), 1)) ** 3 if i == 0 else smooth(u0)
            lerp = lambda p, q: p + (q - p) * u
            return (lerp(a[1], b[1]), lerp(a[2], b[2]),
                    math.exp(math.log(a[3]) + (math.log(b[3]) - math.log(a[3])) * u),
                    lerp(a[4], b[4]), lerp(a[5], b[5]))
    k = KEYS[-1] if t > KEYS[-1][0] else KEYS[0]
    return (k[1], k[2], k[3], k[4], k[5])


XS = np.tile(np.arange(W, dtype=np.float32) - W / 2, (H, 1))
YS = np.tile((H / 2 - np.arange(H, dtype=np.float32))[:, None], (1, W))


def forward(g, cam):
    cx, cy, s, th, ph = cam
    g = np.asarray(g, dtype=np.float64)
    u0 = (g[..., 0] - cx) * s
    v0 = (g[..., 1] - cy) * s
    u = u0 * math.cos(th) + v0 * math.sin(th)
    v = -u0 * math.sin(th) + v0 * math.cos(th)
    Z = D + v * math.sin(ph)
    X = W / 2 + F * u / Z
    Y = H / 2 - F * v * math.cos(ph) / Z
    return np.stack([X, Y], -1), Z


def inverse_maps(cam):
    cx, cy, s, th, ph = cam
    sp, cp = math.sin(ph), math.cos(ph)
    den = F * cp - YS * sp
    valid = den > 1e-3
    den = np.where(valid, den, 1e-3)
    v = YS * D / den
    Z = D + v * sp
    u = XS * Z / F
    u0 = u * math.cos(th) - v * math.sin(th)
    v0 = u * math.sin(th) + v * math.cos(th)
    return (cx + u0 / s).astype(np.float32), (cy + v0 / s).astype(np.float32), Z.astype(np.float32), valid


def sample_tex(gx, gy, s):
    lat = np.clip(yinv(gy.astype(np.float64)), -89.9, 89.9).astype(np.float32)
    col0 = ((gx + 180.0) / 360.0 * 10800.0) % 10800.0
    row0 = (90.0 - lat) / 180.0 * 5400.0
    kf = float(np.clip(math.log2(30.0 / (s * 0.8)), 0, 5))
    k0 = int(math.floor(kf)); w = kf - k0

    def level(k):
        sc = 1.0 / (2 ** k)
        return cv2.remap(TEX[k], (col0 * sc).astype(np.float32), (row0 * sc).astype(np.float32),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    a = level(k0)
    if w > 0.02 and k0 < 5:
        a = cv2.addWeighted(a, 1 - w, level(k0 + 1), w, 0)
    return a


DARK = np.array(C(7, 20, 38), np.float32)


def base_image(cam):
    gx, gy, Z, valid = inverse_maps(cam)
    img = sample_tex(gx, gy, cam[2])
    haze = np.clip((Z - D) / (D * 1.6), 0, 0.30)[..., None]
    img = (img.astype(np.float32) * (1 - haze) + np.array(C(70, 110, 140), np.float32) * haze).astype(np.uint8)
    pn = np.clip((gy - float(ym(82.0))) / (float(ym(88.0)) - float(ym(82.0))), 0, 1)
    ps = np.clip((float(ym(-82.0)) - gy) / (float(ym(88.0)) - float(ym(82.0))), 0, 1)
    pf = np.maximum(pn, ps)
    pf = (pf * pf * (3 - 2 * pf))[..., None]
    img = (img.astype(np.float32) * (1 - pf) + DARK * pf).astype(np.uint8)
    return np.where(valid[..., None], img, DARK.astype(np.uint8))


# =============================================================== fonts / text
_fc = {}


def font(size, weight="Bold"):
    k = (int(max(size, 6)), weight)
    if k not in _fc:
        f = ImageFont.truetype(FONT, k[0])
        f.set_variation_by_name(weight)
        _fc[k] = f
    return _fc[k]


def tw(draw, s, f):
    return draw.textlength(s, font=f)


def tag(pil, text, cx, cy, size=64, rot=0.0, mode="white", alpha=1.0, pop=1.0, weight="Black"):
    """Pop-in text label (white / red box / yellow / blue pill), rotated, centred on (cx, cy)."""
    if alpha <= 0.01 or pop <= 0.02:
        return
    f = font(size * pop, weight)
    tmp = ImageDraw.Draw(pil)
    w = tw(tmp, text, f)
    hh = size * pop * 1.3
    pad = 26
    layer = Image.new("RGBA", (int(w + 2 * pad + 24), int(hh + 2 * pad)), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    ox, oy = pad + 12, pad + hh * 0.08
    if mode == "red":
        d.rectangle((pad, pad, pad + w + 24, pad + hh), fill=(214, 36, 46, 255))
        d.text((ox, oy), text, font=f, fill=(255, 255, 255, 255))
    elif mode == "blue":
        d.rounded_rectangle((pad, pad, pad + w + 24, pad + hh), int(hh * 0.28), fill=(24, 62, 170, 255), outline=(255, 255, 255, 255), width=3)
        d.text((ox, oy), text, font=f, fill=(255, 255, 255, 255))
    elif mode == "yellow":
        d.text((ox, oy), text, font=f, fill=(255, 214, 64, 255), stroke_width=max(4, int(size * 0.09)), stroke_fill=(6, 12, 24, 255))
    else:
        d.text((ox, oy), text, font=f, fill=(255, 255, 255, 255), stroke_width=max(4, int(size * 0.09)), stroke_fill=(6, 12, 24, 255))
    if rot:
        layer = layer.rotate(rot, expand=True, resample=Image.BICUBIC)
    if alpha < 1:
        layer.putalpha(layer.split()[3].point(lambda v: int(v * alpha)))
    pil.alpha_composite(layer, (int(cx - layer.width / 2), int(cy - layer.height / 2)))


def popf(t, t0, dur=0.28):
    """0..1 with a little overshoot."""
    k = min(max((t - t0) / dur, 0), 1)
    return smooth(k) * (1 + 0.16 * math.sin(math.pi * k)) if t >= t0 else 0.0


def vis(t, t0, t1, fade=0.35):
    """1 inside [t0,t1] with soft fade at the end."""
    if t < t0 or t > t1 + fade:
        return 0.0
    return 1.0 if t <= t1 else 1 - (t - t1) / fade


# =============================================================== icons
def _S(pts, k, cx, cy):
    return (np.array(pts, dtype=np.float64) * k + [cx, cy]).astype(np.int32)


def _rot(pts, deg):
    a = math.radians(deg)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return np.array(pts, dtype=np.float64) @ R.T


def draw_icon(img, kind, cx, cy, k, col, bg):
    AA = cv2.LINE_AA
    if kind == "car":
        cv2.fillPoly(img, [_S([[-52, 12], [-52, -6], [-34, -10], [-20, -34], [22, -34], [38, -10], [54, -4], [54, 12]], k, cx, cy)], col, AA)
        for dx in (-30, 30):
            cv2.circle(img, (int(cx + dx * k), int(cy + 14 * k)), max(3, int(11 * k)), bg, -1, AA)
            cv2.circle(img, (int(cx + dx * k), int(cy + 14 * k)), max(3, int(11 * k)), col, max(1, int(3 * k)), AA)
    elif kind == "plane":
        body = [[-60, 0], [-40, -8], [40, -8], [62, 0], [40, 8], [-40, 8]]
        wing = np.array([[-6, -6], [-26, -54], [-10, -54], [22, -6]])
        tail = np.array([[-46, -6], [-62, -28], [-50, -28], [-30, -6]])
        for q in (body, wing, wing * [1, -1], tail, tail * [1, -1]):
            cv2.fillPoly(img, [_S(q, k, cx, cy)], col, AA)
    elif kind in ("ship", "boat"):
        for q in ([[-58, 4], [58, 4], [40, 30], [-40, 30]], [[-30, 4], [-30, -16], [26, -16], [26, 4]], [[-8, -16], [-8, -34], [14, -34], [14, -16]]):
            cv2.fillPoly(img, [_S(q, k, cx, cy)], col, AA)
        cv2.rectangle(img, (int(cx - 3 * k), int(cy - 52 * k)), (int(cx + 3 * k), int(cy - 34 * k)), col, -1, AA)
    elif kind == "skull":
        cv2.circle(img, (int(cx), int(cy - 8 * k)), int(30 * k), col, -1, AA)
        cv2.rectangle(img, (int(cx - 17 * k), int(cy + 14 * k)), (int(cx + 17 * k), int(cy + 36 * k)), col, -1, AA)
        for dx in (-12, 12):
            cv2.circle(img, (int(cx + dx * k), int(cy - 8 * k)), int(8.5 * k), bg, -1, AA)
        cv2.fillPoly(img, [_S([[0, 2], [-5, 12], [5, 12]], k, cx, cy)], bg, AA)
        for dx in (-8, 0, 8):
            cv2.line(img, (int(cx + dx * k), int(cy + 20 * k)), (int(cx + dx * k), int(cy + 34 * k)), bg, max(1, int(2.5 * k)), AA)
    elif kind == "rifle":
        pieces = [[[-58, -5], [20, -5], [20, 3], [-58, 3]], [[18, -9], [58, -2], [58, 16], [42, 16], [30, 6], [18, 6]],
                  [[-12, 3], [0, 3], [-5, 26], [-17, 26]], [[-50, -11], [-43, -11], [-43, -5], [-50, -5]]]
        for q in pieces:
            cv2.fillPoly(img, [_S(_rot(q, -22), k, cx, cy)], col, AA)
    elif kind == "hat":
        cv2.ellipse(img, (int(cx), int(cy - 20 * k)), (int(38 * k), int(8 * k)), 0, 0, 360, col, -1, AA)
        cv2.fillPoly(img, [_S([[-18, -22], [-14, -46], [14, -46], [18, -22]], k, cx, cy)], col, AA)
        cv2.circle(img, (int(cx), int(cy - 4 * k)), int(17 * k), col, -1, AA)
        cv2.rectangle(img, (int(cx - 17 * k), int(cy - 10 * k)), (int(cx + 17 * k), int(cy - 3 * k)), bg, -1, AA)
        cv2.fillPoly(img, [_S([[-36, 44], [-28, 16], [28, 16], [36, 44]], k, cx, cy)], col, AA)
    elif kind == "fist":
        cv2.rectangle(img, (int(cx - 26 * k), int(cy - 8 * k)), (int(cx + 26 * k), int(cy + 36 * k)), col, -1, AA)
        for i in range(4):
            x0 = cx - 26 * k + i * 13.2 * k
            cv2.rectangle(img, (int(x0), int(cy - 36 * k)), (int(x0 + 11.5 * k), int(cy - 6 * k)), col, -1, AA)
        cv2.fillPoly(img, [_S([[-26, 2], [-42, -6], [-46, 12], [-26, 24]], k, cx, cy)], col, AA)
        for i in range(1, 4):
            x0 = cx - 26 * k + i * 13.2 * k - 0.8 * k
            cv2.line(img, (int(x0), int(cy - 30 * k)), (int(x0), int(cy - 6 * k)), bg, max(1, int(2 * k)), AA)
    elif kind == "jail":
        cv2.rectangle(img, (int(cx - 32 * k), int(cy - 40 * k)), (int(cx + 32 * k), int(cy + 40 * k)), col, max(2, int(6 * k)), AA)
        for dx in (-19, -6.5, 6.5, 19):
            cv2.line(img, (int(cx + dx * k), int(cy - 40 * k)), (int(cx + dx * k), int(cy + 40 * k)), col, max(2, int(5 * k)), AA)
    elif kind == "passport":
        cv2.rectangle(img, (int(cx - 28 * k), int(cy - 40 * k)), (int(cx + 28 * k), int(cy + 40 * k)), col, -1, AA)
        cv2.circle(img, (int(cx), int(cy - 8 * k)), int(14 * k), bg, max(1, int(3 * k)), AA)
        cv2.line(img, (int(cx - 14 * k), int(cy - 8 * k)), (int(cx + 14 * k), int(cy - 8 * k)), bg, max(1, int(2.5 * k)), AA)
        cv2.line(img, (int(cx - 16 * k), int(cy + 20 * k)), (int(cx + 16 * k), int(cy + 20 * k)), bg, max(1, int(3 * k)), AA)
        cv2.line(img, (int(cx - 16 * k), int(cy + 28 * k)), (int(cx + 10 * k), int(cy + 28 * k)), bg, max(1, int(3 * k)), AA)
    elif kind == "virus":
        cv2.circle(img, (int(cx), int(cy)), int(20 * k), col, -1, AA)
        for a in range(0, 360, 36):
            x1, y1 = cx + 20 * k * math.cos(math.radians(a)), cy + 20 * k * math.sin(math.radians(a))
            x2, y2 = cx + 34 * k * math.cos(math.radians(a)), cy + 34 * k * math.sin(math.radians(a))
            cv2.line(img, (int(x1), int(y1)), (int(x2), int(y2)), col, max(2, int(5 * k)), AA)
            cv2.circle(img, (int(x2), int(y2)), max(2, int(5 * k)), col, -1, AA)
        for dx, dy in ((-7, -6), (6, -2), (-2, 8)):
            cv2.circle(img, (int(cx + dx * k), int(cy + dy * k)), int(4 * k), bg, -1, AA)
    elif kind == "check":
        cv2.polylines(img, [_S([[-26, 2], [-8, 22], [28, -20]], k, cx, cy)], False, col, max(3, int(12 * k)), AA)
    elif kind == "house":
        cv2.rectangle(img, (int(cx - 28 * k), int(cy - 4 * k)), (int(cx + 28 * k), int(cy + 36 * k)), col, -1, AA)
        cv2.fillPoly(img, [_S([[-38, -2], [0, -40], [38, -2]], k, cx, cy)], col, AA)
        cv2.rectangle(img, (int(cx - 7 * k), int(cy + 12 * k)), (int(cx + 7 * k), int(cy + 36 * k)), bg, -1, AA)
    elif kind == "loop":
        for a0 in (200, 20):
            cv2.ellipse(img, (int(cx), int(cy)), (int(30 * k), int(30 * k)), 0, a0, a0 + 125, col, max(3, int(8 * k)), AA)
            a = math.radians(a0 + 125)
            px, py = cx + 30 * k * math.cos(a), cy + 30 * k * math.sin(a)
            tx, ty = -math.sin(a), math.cos(a)
            nx, ny = math.cos(a), math.sin(a)
            tri = np.array([[px + tx * 14 * k, py + ty * 14 * k], [px + nx * 11 * k, py + ny * 11 * k], [px - nx * 11 * k, py - ny * 11 * k]], np.int32)
            cv2.fillPoly(img, [tri], col, AA)
    elif kind == "swimmer":
        cv2.circle(img, (int(cx + 14 * k), int(cy - 14 * k)), int(11 * k), col, -1, AA)
        cv2.line(img, (int(cx + 8 * k), int(cy - 4 * k)), (int(cx - 22 * k), int(cy - 20 * k)), col, max(2, int(7 * k)), AA)
        cv2.line(img, (int(cx + 8 * k), int(cy - 4 * k)), (int(cx + 30 * k), int(cy + 4 * k)), col, max(2, int(7 * k)), AA)
        for oy in (14, 28):
            xs = np.linspace(-40, 40, 20)
            pts = np.stack([cx + xs * k, cy + (oy + 4 * np.sin(xs / 8)) * k], 1).astype(np.int32)
            cv2.polylines(img, [pts], False, col, max(2, int(4 * k)), AA)


def hexi(img, kind, x, y, r, fill=(210, 36, 46), slash=0.0, glow=True, alpha=1.0):
    """Hexagon badge with a white icon (world-anchored size is chosen by the caller)."""
    if r < 4 or alpha <= 0.01:
        return
    ov = img.copy()
    fcol = C(*fill)
    ang = np.radians(np.arange(6) * 60 + 30)
    pts = np.stack([x + r * np.cos(ang), y + r * np.sin(ang)], 1).astype(np.int32)
    if glow:
        g = np.zeros_like(img)
        cv2.fillPoly(g, [pts], fcol, cv2.LINE_AA)
        g = cv2.GaussianBlur(g, (0, 0), max(6, r * 0.22))
        ov = np.clip(ov.astype(np.int16) + g.astype(np.int16) * 0.8, 0, 255).astype(np.uint8)
    cv2.fillPoly(ov, [pts], fcol, cv2.LINE_AA)
    cv2.polylines(ov, [pts], True, C(255, 245, 245), max(3, int(r * 0.06)), cv2.LINE_AA)
    draw_icon(ov, kind, x, y, r / 100.0, C(255, 255, 255), fcol)
    if slash > 0:
        d = r * 0.78 * slash
        cv2.line(ov, (int(x - d), int(y + d)), (int(x + d), int(y - d)), C(255, 255, 255), max(5, int(r * 0.12)), cv2.LINE_AA)
        cv2.line(ov, (int(x - d), int(y + d)), (int(x + d), int(y - d)), C(30, 30, 40), max(2, int(r * 0.04)), cv2.LINE_AA)
    cv2.addWeighted(ov, alpha, img, 1 - alpha, 0, img)


def head(img, x, y, r, cap=(170, 40, 40)):
    cv2.circle(img, (int(x), int(y + 0.05 * r)), int(0.58 * r), C(238, 196, 156), -1, cv2.LINE_AA)
    cv2.ellipse(img, (int(x), int(y - 0.02 * r)), (int(0.6 * r), int(0.55 * r)), 0, 180, 360, C(*cap), -1, cv2.LINE_AA)
    cv2.rectangle(img, (int(x + 0.1 * r), int(y - 0.12 * r)), (int(x + 0.78 * r), int(y - 0.02 * r)), C(*cap), -1, cv2.LINE_AA)
    cv2.circle(img, (int(x + 0.25 * r), int(y + 0.1 * r)), max(2, int(0.07 * r)), C(20, 20, 24), -1, cv2.LINE_AA)
    cv2.ellipse(img, (int(x + 0.2 * r), int(y + 0.3 * r)), (int(0.16 * r), int(0.1 * r)), 0, 10, 170, C(120, 50, 40), max(1, int(0.04 * r)), cv2.LINE_AA)


def badge(img, x, y, r, shape="circle", alpha=1.0, rot=0.0, cap=(170, 40, 40)):
    if r < 3:
        return
    ov = img.copy()
    cv2.ellipse(ov, (int(x), int(y + r + 4)), (int(r * 0.8), int(r * 0.22)), 0, 0, 360, C(8, 14, 20), -1, cv2.LINE_AA)
    if shape == "hex":
        ang = np.radians(np.arange(6) * 60 + 30 + rot)
        pts = np.stack([x + r * np.cos(ang), y + r * np.sin(ang)], 1).astype(np.int32)
        cv2.fillPoly(ov, [pts], C(26, 38, 70), cv2.LINE_AA)
        cv2.polylines(ov, [pts], True, C(255, 255, 255), max(5, int(r * 0.05)), cv2.LINE_AA)
        mr = r * 0.8
    else:
        cv2.circle(ov, (int(x), int(y)), int(r), C(26, 38, 70), -1, cv2.LINE_AA)
        cv2.circle(ov, (int(x), int(y)), int(r), C(255, 255, 255), max(4, int(r * 0.07)), cv2.LINE_AA)
        mr = r * 0.9
    head(ov, x, y + 0.08 * r, mr, cap)
    cv2.addWeighted(ov, alpha, img, 1 - alpha, 0, img)


def pulse(img, x, y, t, col=(230, 50, 60), r0=14, r1=44, w=3):
    k = (t * 1.3) % 1
    ov = img.copy()
    cv2.circle(ov, (int(x), int(y)), int(r0 + (r1 - r0) * k), C(*col), w, cv2.LINE_AA)
    a = (1 - k) * 0.9
    cv2.addWeighted(ov, a, img, 1 - a, 0, img)


def pin(img, x, y, t):
    pulse(img, x, y, t)
    cv2.circle(img, (int(x), int(y)), 11, C(230, 50, 60), -1, cv2.LINE_AA)
    cv2.circle(img, (int(x), int(y)), 11, C(255, 255, 255), 3, cv2.LINE_AA)


# =============================================================== world features
def load_country_rings(names):
    d = json.load(open(os.path.join(HERE, "assets", "countries.geo.json")))
    out = {}
    for f in d["features"]:
        n = f["properties"]["name"]
        if n not in names:
            continue
        g = f["geometry"]
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        rings = []
        for poly in polys:
            r = np.array(poly[0], dtype=np.float64)
            mean = r[:, 0].mean()
            lon = r[:, 0] + (360.0 if mean < -30 else 0.0)
            m2 = lon.mean()
            lon = np.where(lon - m2 > 180, lon - 360, lon)
            lon = np.where(lon - m2 < -180, lon + 360, lon)
            rings.append(np.stack([lon, ym(r[:, 1])], 1))
        out[n] = rings
    return out


COUNTRIES = load_country_rings({"Russia", "Iran"})


def caspian_poly():
    """Finds the Caspian Sea outline from the terrain texture (dark-blue water in the box)."""
    try:
        lon0, lon1, lat0, lat1 = 46.0, 55.8, 36.3, 47.5
        c0, c1 = int((lon0 + 180) / 360 * 10800), int((lon1 + 180) / 360 * 10800)
        r0, r1 = int((90 - lat1) / 180 * 5400), int((90 - lat0) / 180 * 5400)
        crop = TEX[0][r0:r1, c0:c1].astype(np.int16)
        mask = ((crop[..., 0] > crop[..., 2] + 8) & (crop[..., 2] < 110)).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cs = [c for c in cs if cv2.contourArea(c) > 3000]
        if not cs:
            raise RuntimeError
        # the contour that contains Aktau/Baku neighbourhood = biggest
        c = max(cs, key=cv2.contourArea)
        c = cv2.approxPolyDP(c, 1.5, True)[:, 0, :].astype(np.float64)
        lon = lon0 + c[:, 0] / (c1 - c0) * (lon1 - lon0)
        lat = lat1 - c[:, 1] / (r1 - r0) * (lat1 - lat0)
        return np.stack([lon, ym(lat)], 1)
    except Exception:
        pts = [(47.0, 45.0), (50.0, 46.5), (53.0, 45.5), (54.0, 42.0), (53.8, 39.5), (53.8, 37.0), (50.5, 36.8), (49.0, 38.2), (49.6, 40.3), (50.3, 40.5), (50.6, 42.0), (50.2, 44.0), (48.0, 43.8)]
        return np.array([(a, float(ym(b))) for a, b in pts])


CASPIAN = caspian_poly()
_DC = (-77.85, 8.35)
_DP = [(-78.5, 9.0), (-77.9, 9.25), (-77.3, 8.95), (-77.15, 8.3), (-77.35, 7.6), (-77.95, 7.2), (-78.45, 7.7), (-78.7, 8.35)]
DARIEN = np.array([(sh(_DC[0] + (a - _DC[0]) * 1.5), float(ym(_DC[1] + (b - _DC[1]) * 1.5))) for a, b in _DP])
_HZ = [("hat", -78.2, 8.75), ("fist", -77.6, 8.95), ("rifle", -77.3, 8.4), ("hat", -77.95, 8.2),
       ("fist", -78.45, 8.45), ("rifle", -77.7, 7.7), ("hat", -77.35, 7.85), ("fist", -78.15, 7.6)]
HAZARDS = [(k_, _DC[0] + (a - _DC[0]) * 1.5, _DC[1] + (b - _DC[1]) * 1.5) for k_, a, b in _HZ]
RNG = np.random.RandomState(7)
SNOW = RNG.rand(160, 3)
CRACKS = RNG.rand(70, 4)
STARS = RNG.rand(160, 3)
_n = cv2.GaussianBlur(RNG.rand(256, 256).astype(np.float32), (0, 0), 3)
NOISE = ((_n - _n.min()) / (_n.max() - _n.min())).astype(np.float32)


# =============================================================== globe finale
def render_globe(t, t0):
    k = t - t0
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = np.array(C(3, 8, 20), np.uint8)
    for sx, sy, sr in STARS:
        a = 0.35 + 0.65 * abs(math.sin(t * 1.5 + sx * 20))
        cv2.circle(img, (int(sx * W), int(sy * H)), 1 + int(sr * 1.4), (int(210 * a),) * 3, -1, cv2.LINE_AA)
    cx, cy = W / 2, 700
    R = 335 * (0.85 + 0.15 * smooth(k / 0.7))
    lon0 = -78 + 92 * smooth(k / 3.4)
    lat0 = (-8 + 46 * smooth(k / 3.4)) * KD
    x0, x1, y0, y1 = max(0, int(cx - R - 40)), min(W, int(cx + R + 40)), max(0, int(cy - R - 40)), min(H, int(cy + R + 40))
    # glow
    glow = np.zeros_like(img)
    cv2.circle(glow, (int(cx), int(cy)), int(R * 1.03), C(70, 150, 255), -1, cv2.LINE_AA)
    glow = cv2.GaussianBlur(glow, (0, 0), 26)
    img = np.clip(img.astype(np.int16) + glow.astype(np.int16) * 0.65, 0, 255).astype(np.uint8)
    X = (np.arange(x0, x1, dtype=np.float32)[None, :] - cx) / R
    Y = (cy - np.arange(y0, y1, dtype=np.float32)[:, None]) / R
    X, Y = np.broadcast_arrays(X, Y)
    r2 = X ** 2 + Y ** 2
    inside = r2 <= 1.0
    Zs = np.sqrt(np.clip(1 - r2, 0, 1))
    lat = np.arcsin(np.clip(Zs * math.sin(lat0) + Y * math.cos(lat0), -1, 1))
    lon = np.radians(lon0) + np.arctan2(X, Zs * math.cos(lat0) - Y * math.sin(lat0))
    col = ((np.degrees(lon) + 180) / 360 * TEX[2].shape[1]) % TEX[2].shape[1]
    row = (90 - np.degrees(lat)) / 180 * TEX[2].shape[0]
    samp = cv2.remap(TEX[2], col.astype(np.float32), row.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    shade = (0.45 + 0.65 * Zs ** 0.55)[..., None]
    lit = np.clip(samp.astype(np.float32) * shade, 0, 255)
    rim = np.clip((Zs < 0.25) * (0.25 - Zs) * 4, 0, 1)[..., None]
    lit = lit * (1 - rim * 0.5) + np.array(C(90, 170, 255), np.float32) * rim * 0.5
    patch = img[y0:y1, x0:x1].astype(np.float32)
    m = inside[..., None].astype(np.float32)
    # soft edge
    edge = np.clip((1 - np.sqrt(r2)) * R * 0.5, 0, 1)[..., None]
    patch = patch * (1 - edge) + lit * edge
    img[y0:y1, x0:x1] = np.clip(patch, 0, 255).astype(np.uint8)

    def proj(lo, la):
        lo = np.radians(lo - lon0); la = np.radians(la)
        cosc = math.sin(lat0) * np.sin(la) + math.cos(lat0) * np.cos(la) * np.cos(lo)
        px = cx + R * np.cos(la) * np.sin(lo)
        py = cy - R * (math.cos(lat0) * np.sin(la) - math.sin(lat0) * np.cos(la) * np.cos(lo))
        return px, py, cosc

    # route (true lon/lat)
    lons = ROUTE[:, 0].copy(); lons = np.where(lons > 180, lons - 360, lons)
    lats = yinv(ROUTE[:, 1])
    f = smooth((k - 0.2) / 2.9)
    n = max(2, int(len(ROUTE) * f))
    px, py, cc = proj(lons[:n], lats[:n])
    run = []
    for x, y, c_ in zip(px, py, cc):
        if c_ > 0.03:
            run.append((x, y))
        else:
            if len(run) > 1:
                cv2.polylines(img, [np.round(np.array(run) * 16).astype(np.int32)], False, C(255, 232, 20), 5, cv2.LINE_AA, 4)
            run = []
    if len(run) > 1:
        cv2.polylines(img, [np.round(np.array(run) * 16).astype(np.int32)], False, C(255, 232, 20), 5, cv2.LINE_AA, 4)
    # home pin at the end
    hx, hy, hc = proj(-0.33, 53.74)
    if f > 0.97 and hc > 0.05:
        pin(img, hx, hy, t)
    return img


# =============================================================== frame
def draw_world(img, cam, t, tip):
    """cv2-level overlays that live on the map (polygons, ice, icons)."""
    scr = lambda g: forward(np.array(g, dtype=np.float64), cam)[0]
    s = cam[2]
    rs = lambda base, ref, lo=24, hi=150: float(np.clip(base * (s / ref) ** 0.8, lo, hi))

    # ---- Darien polygon (green glow)
    if 23.43 <= t < 33.7:
        a = smooth((t - 23.43) / 0.5) * (1 - smooth((t - 32.4) / 1.2))
        if a > 0.01:
            p = np.round(scr(DARIEN) * 16).astype(np.int32)
            ov = img.copy()
            cv2.fillPoly(ov, [p], C(40, 190, 80), cv2.LINE_AA, 4)
            cv2.addWeighted(ov, 0.30 * a, img, 1 - 0.30 * a, 0, img)
            gl = np.zeros_like(img)
            cv2.polylines(gl, [p], True, C(120, 255, 130), 12, cv2.LINE_AA, 4)
            gl = cv2.GaussianBlur(gl, (0, 0), 9)
            img[:] = np.clip(img.astype(np.int16) + gl.astype(np.int16) * 1.2 * a, 0, 255).astype(np.uint8)
            cv2.polylines(img, [p], True, C(150, 255, 150), 4, cv2.LINE_AA, 4)
    # ---- skull on the polygon
    if 24.55 <= t < 27.2:
        c = scr(G(-77.7, 8.35))
        hexi(img, "skull", c[0], c[1], rs(78, 80, 50, 120) * popf(t, 24.55), (214, 36, 46), alpha=vis(t, 24.55, 26.7, 0.5))
    # ---- hazard icons
    if 26.95 <= t < 32.8:
        fade = 1 - smooth((t - 31.9) / 0.9)
        for i, (kind, lo, la) in enumerate(HAZARDS):
            ta = 27.0 + i * 0.52
            if t < ta:
                continue
            c = scr(G(lo, la))
            r = rs(30, 90, 18, 38) * popf(t, ta, 0.3)
            if r < 3:
                continue
            pulse(img, c[0], c[1], t + i * 0.4, (255, 70, 70), r * 0.9, r * 2.2, 3)
            cv2.circle(img, (int(c[0]), int(c[1])), int(r), C(200, 30, 40), -1, cv2.LINE_AA)
            cv2.circle(img, (int(c[0]), int(c[1])), int(r), C(255, 235, 235), max(2, int(r * 0.08)), cv2.LINE_AA)
            draw_icon(img, kind, c[0], c[1], r / 62.0, C(255, 255, 255), C(200, 30, 40))
    # ---- alive check
    if 32.1 <= t < 34.4 and tip is not None:
        hexi(img, "check", tip[0] + 70, tip[1] - 70, rs(48, 100, 36, 80) * popf(t, 32.1), (30, 170, 80), alpha=vis(t, 32.1, 33.9, 0.5))
    # ---- Panama jail
    if 33.95 <= t < 38.1 and tip is not None:
        hexi(img, "jail", tip[0] - 150, tip[1] + 120, 66 * popf(t, 33.95), (214, 36, 46), alpha=vis(t, 33.95, 37.6, 0.5))
    if 36.2 <= t < 38.1 and tip is not None:
        hexi(img, "passport", tip[0] + 150, tip[1] + 120, 54 * popf(t, 36.2), (50, 90, 190), alpha=vis(t, 36.2, 37.6, 0.5))
    # ---- ice over the Bering Strait
    if 42.6 <= t < 52.8:
        a = smooth((t - 42.6) / 1.0) * (1 - smooth((t - 51.5) / 1.3))
        if a > 0.01:
            th = np.linspace(0, 2 * math.pi, 60)
            ring = np.stack([sh(-168.9) + 4.6 * np.cos(th), float(ym(66.0)) + 2.3 * 1.9 * np.sin(th)], 1)
            m = np.zeros((H, W), np.uint8)
            cv2.fillPoly(m, [np.round(scr(ring) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
            m = cv2.GaussianBlur(m, (0, 0), 16).astype(np.float32) / 255.0
            water = ((img[..., 0].astype(np.int16) - img[..., 2].astype(np.int16)) > 6).astype(np.float32)
            water = cv2.GaussianBlur(water, (0, 0), 6)
            gx_, gy_, _, _ = inverse_maps(cam)
            nz = cv2.remap(NOISE, ((gx_ * 7) % 256).astype(np.float32), ((gy_ * 7) % 256).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            al = (m * np.maximum(water, 0.25) * (0.50 + 0.42 * nz) * a)[..., None]
            ice = np.array(C(226, 240, 250), np.float32) * (0.86 + 0.14 * nz[..., None])
            img[:] = (img.astype(np.float32) * (1 - al) + ice * al).astype(np.uint8)
            for x_, y_, x2, y2 in CRACKS:
                p0 = scr(G(-168.6 - 6 + x_ * 12, 66.0 - 3 + y_ * 6))
                p1 = p0 + np.array([(x2 - 0.5) * 70, (y2 - 0.5) * 36])
                cv2.line(img, tuple(np.round(p0).astype(int)), tuple(np.round(p1).astype(int)), C(170, 205, 230), 2, cv2.LINE_AA)
    # ---- snow particles
    if 43.0 <= t < 51.5:
        a = smooth((t - 43.0) / 0.6) * (1 - smooth((t - 50.2) / 1.2))
        ov = img.copy()
        for x_, y_, r_ in SNOW:
            px = (x_ * W + t * (40 + 60 * r_)) % W
            py = (y_ * H + t * (110 + 120 * r_)) % H
            cv2.circle(ov, (int(px), int(py)), 1 + int(r_ * 3), (255, 255, 255), -1, cv2.LINE_AA)
        cv2.addWeighted(ov, 0.8 * a, img, 1 - 0.8 * a, 0, img)
    # ---- Russia detained: jail icon at Chukotka
    if 49.0 <= t < 53.0:
        c = scr(G(-170.4, 66.45))
        hexi(img, "jail", c[0] + 10, c[1] - 30, rs(60, 32, 36, 100) * popf(t, 49.0), (190, 30, 44), alpha=vis(t, 49.0, 52.3, 0.5))
    # ---- visa stamps / 90 day loop
    if 50.8 <= t < 56.9:
        base = scr(G(-170.0, 66.1))
        for i, (kind, ox, oy, ta, col) in enumerate((("passport", -130, -90, 50.9, (50, 90, 190)), ("passport", 120, -120, 51.7, (190, 30, 44)), ("passport", -20, -170, 52.5, (60, 120, 80)))):
            hexi(img, kind, base[0] + ox, base[1] + oy, rs(46, 14, 34, 70) * popf(t, ta), col, alpha=vis(t, ta, 55.5, 0.6))
        if t >= 54.8:
            hexi(img, "loop", base[0] + 10, base[1] - 120, rs(62, 14, 40, 90) * popf(t, 54.8), (30, 130, 200), alpha=vis(t, 54.8, 56.3, 0.6))
            pin(img, base[0], base[1], t)
    # ---- wrong way to Washington: red dashed line + walker
    if 57.9 <= t < 63.4:
        a_ = scr(G(-168.0, 65.6)); b_ = scr(G(-77.04, 38.9))
        prog = smooth((t - 58.0) / 2.6)
        d = b_ - a_; L = float(np.hypot(*d))
        if L > 5 and prog > 0:
            n = d / L
            end = a_ + d * prog
            pos = 0.0
            while pos < L * prog:
                q0 = a_ + n * pos; q1 = a_ + n * min(pos + 22, L * prog)
                cv2.line(img, tuple(np.round(q0).astype(int)), tuple(np.round(q1).astype(int)), C(255, 80, 80), 7, cv2.LINE_AA)
                pos += 38
            badge(img, end[0], end[1] - 44, rs(34, 6, 28, 52), "circle", 1.0)
        c = scr(G(-77.04, 38.9))
        if t >= 60.7:
            pin(img, c[0], c[1], t)
    # ---- virus icons across Asia
    if 66.8 <= t < 70.0:
        for i, (lo, la) in enumerate(((100, 50), (75, 38), (115, 34), (60, 52), (90, 24), (128, 46), (85, 56))):
            ta = 66.9 + i * 0.22
            if t < ta:
                continue
            c = scr(G(lo, la))
            r = rs(26, 3.8, 20, 52) * popf(t, ta)
            if r > 3:
                pulse(img, c[0], c[1], t + i * 0.3, (60, 220, 90), r * 1.2, r * 2.6, 3)
                cv2.circle(img, (int(c[0]), int(c[1])), int(r * 1.15), C(18, 40, 30), -1, cv2.LINE_AA)
                draw_icon(img, "virus", c[0], c[1], r / 34.0, C(80, 230, 100), C(18, 40, 30))
        fade = 1 - smooth((t - 69.0) / 1.0)
    # ---- Caspian highlight
    if 68.6 <= t < 85.3:
        a = smooth((t - 68.6) / 0.5) * (1 - smooth((t - 84.4) / 0.9))
        if a > 0.01:
            p = np.round(scr(CASPIAN) * 16).astype(np.int32)
            ov = img.copy()
            cv2.fillPoly(ov, [p], C(70, 220, 240), cv2.LINE_AA, 4)
            cv2.addWeighted(ov, 0.42 * a, img, 1 - 0.42 * a, 0, img)
            cv2.polylines(img, [p], True, C(190, 250, 255), 3, cv2.LINE_AA, 4)
    # ---- Russia & Iran closed
    if 70.1 <= t < 72.9:
        a = smooth((t - 70.1) / 0.5) * (1 - smooth((t - 72.0) / 0.9))
        ov = img.copy()
        for nme in ("Russia", "Iran"):
            for ring in COUNTRIES[nme]:
                p = np.round(scr(ring) * 16).astype(np.int32)
                cv2.fillPoly(ov, [p], C(220, 30, 40), cv2.LINE_AA, 4)
        cv2.addWeighted(ov, 0.5 * a, img, 1 - 0.5 * a, 0, img)
    # ---- swim: boat + swimmers
    if 73.9 <= t < 85.3 and tip is not None:
        ta = 73.9
        boat_a = vis(t, ta, 84.4, 0.8)
        hexi(img, "boat", tip[0] + 95, tip[1] - 40, rs(48, 16, 30, 78) * popf(t, ta), (30, 110, 200), alpha=boat_a)
    if 78.2 <= t < 85.0 and tip is not None:
        for i, col in enumerate(((255, 120, 60), (80, 200, 255), (255, 220, 70), (120, 230, 130))):
            ta = 78.3 + i * 0.5
            if t < ta:
                continue
            p = tip + np.array([-40 - 30 * i, 34 + 12 * (i % 2)])
            rr = rs(22, 15, 16, 34) * popf(t, ta)
            cv2.circle(img, (int(p[0]), int(p[1])), int(rr), C(*col), -1, cv2.LINE_AA)
            cv2.circle(img, (int(p[0]), int(p[1])), int(rr), (255, 255, 255), 2, cv2.LINE_AA)
            for j in (0.7, 1.3):
                cv2.ellipse(img, (int(p[0]), int(p[1] + rr * 1.2)), (int(rr * 1.5 * j), int(rr * 0.3)), 0, 0, 180, (255, 255, 255), 2, cv2.LINE_AA)
    # ---- channel swim boat
    if 89.4 <= t < 93.6 and tip is not None:
        hexi(img, "boat", tip[0] - 85, tip[1] - 50, rs(46, 56, 30, 74) * popf(t, 89.4), (30, 110, 200), alpha=vis(t, 89.4, 93.0, 0.6))
    # ---- landing pin at Dover + Hull pin
    if 93.7 <= t < 106.9:
        c = scr(G(1.32, 51.13))
        if t < 99.5:
            pin(img, c[0], c[1], t)
    if 99.3 <= t < 107.0:
        c = scr(HULL_G)
        pin(img, c[0], c[1] + 4, t)
    # ---- house at Hull
    if 104.6 <= t < 107.2:
        c = scr(HULL_G)
        hexi(img, "house", c[0] + 150, c[1] - 70, rs(70, 70, 50, 110) * popf(t, 104.6), (40, 150, 90), alpha=vis(t, 104.6, 107.0, 0.4))
    # ---- confetti
    if 105.7 <= t < 107.2:
        c = scr(HULL_G)
        k = t - 105.7
        for i in range(70):
            ang = i * 2.399
            sp = 150 + (i * 37 % 160)
            x = c[0] + math.cos(ang) * sp * k * 1.4
            y = c[1] - 120 + math.sin(ang) * sp * k * 1.0 + 330 * k * k
            col = [(255, 80, 80), (80, 220, 255), (255, 220, 70), (120, 240, 140), (255, 140, 220)][i % 5]
            cv2.rectangle(img, (int(x), int(y)), (int(x) + 8, int(y) + 5), C(*col), -1)


def render(t):
    # ---- finale on the globe
    if t >= 107.0:
        g = render_globe(t, 107.21)
        if t < 107.45:           # cross-fade from the Hull scene
            base = render_world(t)
            a = smooth((t - 107.0) / 0.45)
            g = cv2.addWeighted(g, a, base, 1 - a, 0)
        return finish(g, t, globe=True)
    return finish(render_world(t), t)


def route_frac(t):
    if t < A + 1.6:
        return 0.0
    if t < 8.3:
        return F_BERING * smooth((t - (A + 1.6)) / (8.0 - (A + 1.6)))
    if t < 9.3:
        return F_BERING + (1 - F_BERING) * smooth((t - 8.3) / 1.0)
    if t < 11.13:
        return 1.0
    if t < 12.7:
        return 0.0
    return wp_frac(sched(t))



def clip_runs(g, cam, zn=140.0):
    """Project a polyline and clip it against the camera near plane (no mirrored lines)."""
    g = np.asarray(g, dtype=np.float64)
    sp, Z = forward(g, cam)
    runs, cur = [], []
    for i in range(len(g)):
        ok = Z[i] >= zn
        if i > 0:
            ok0 = Z[i - 1] >= zn
            if ok != ok0:
                u = (zn - Z[i - 1]) / (Z[i] - Z[i - 1])
                gc = g[i - 1] + (g[i] - g[i - 1]) * u
                pc = forward(gc, cam)[0]
                if ok0:
                    cur.append(pc); runs.append(np.array(cur)); cur = []
                else:
                    cur = [pc]
        if ok:
            cur.append(sp[i])
    if len(cur) > 1:
        runs.append(np.array(cur))
    out = []
    for r in runs:
        r = np.clip(np.nan_to_num(r, nan=0.0, posinf=1e5, neginf=-1e5), -1e5, 1e5)
        if len(r) > 1:
            out.append(np.round(r * 16).astype(np.int32))
    return out

def draw_route(img, cam, t):
    f = route_frac(t)
    if f <= 0:
        return None
    part = route_upto(f)
    sp, _ = forward(part[-1:], cam)
    wpx = float(np.clip(cam[2] * 0.7 + 3, 5, 16))
    if 10.65 < t < 11.13:
        wpx *= 1 - smooth((t - 10.65) / 0.45)
    if wpx < 1:
        return None
    runs = clip_runs(part, cam)
    for p in runs:
        cv2.polylines(img, [p + np.array([0, 32], np.int32)], False, C(10, 20, 20), int(wpx + 4), cv2.LINE_AA, 4)
    for p in runs:
        cv2.polylines(img, [p], False, C(196, 150, 0), int(wpx + 3), cv2.LINE_AA, 4)
    for p in runs:
        cv2.polylines(img, [p], False, C(255, 232, 20), int(wpx), cv2.LINE_AA, 4)
    for a_, b_ in SWIMS:
        if f > a_:
            seg = route_slice(a_, min(b_, f))
            if len(seg) > 1:
                for q in clip_runs(seg, cam):
                    cv2.polylines(img, [q], False, C(40, 150, 220), int(wpx + 3), cv2.LINE_AA, 4)
                    cv2.polylines(img, [q], False, C(150, 235, 255), int(wpx), cv2.LINE_AA, 4)
    return sp[0]


def render_world(t):
    cam = camera(t)
    img = base_image(cam)
    tip = draw_route(img, cam, t)
    scr = lambda g: forward(np.array(g, dtype=np.float64), cam)[0]
    s = cam[2]

    # opening hexagon badge (hook)
    if t < A + 3.2:
        p = scr(G(22.0, 39.0))
        a = 1 - smooth((t - (A + 1.4)) / 1.2)
        r = min(270.0, 52.0 * (s / 14.0) ** 1.15)
        k = min(max((t - 0.12) / 0.4, 0), 1)
        r *= smooth((t - 0.12) / 0.28) * (1 + 0.14 * math.sin(math.pi * k))
        if r > 3:
            badge(img, p[0], p[1], r, "hex", a, -34 * (1 - smooth(t / 1.4)))

    # hexagon transport icons (preview)
    if 8.4 <= t < 11.0:
        fade = 1 - smooth((t - 10.6) / 0.4)
        ov = img.copy()
        for i, (kind, lon) in enumerate((("car", 135), ("plane", 190), ("ship", 245))):
            ta = 8.5 + i * 0.22
            if t < ta:
                continue
            u = smooth((t - ta) / 0.28)
            pop = 1 + 0.25 * math.sin(min(max((t - ta) / 0.4, 0), 1) * math.pi)
            p = scr([lon, float(ym(22))])
            r = float(np.clip(70 * (s / 4.3) ** 0.9, 46, 140)) * u * pop
            if r > 4:
                red = smooth((t - (ta + 0.7)) / 0.25)
                col = tuple(int(a * (1 - red) + b * red) for a, b in zip((40, 150, 240), (210, 36, 46)))
                hexi(ov, kind, p[0], p[1] - 30 + math.sin(t * 3 + i) * 5, r, col, smooth((t - (ta + 0.9)) / 0.22))
        cv2.addWeighted(ov, fade, img, 1 - fade, 0, img)

    # Punta Arenas start pin + badge that follows the walker
    if t >= 12.1:
        p0 = scr(PUNTA)
        u = smooth((t - 12.1) / 0.4)
        if u > 0.02 and t < 100:
            ov = img.copy()
            cv2.circle(ov, (int(p0[0]), int(p0[1])), 12, C(230, 50, 60), -1, cv2.LINE_AA)
            cv2.circle(ov, (int(p0[0]), int(p0[1])), 12, C(255, 255, 255), 3, cv2.LINE_AA)
            cv2.addWeighted(ov, u, img, 1 - u, 0, img)
    if t >= 12.1 and tip is not None:
        u = smooth((t - 12.1) / 0.4)
        br = float(np.clip(40 * (s / 14.0) ** 0.5, 26, 58)) * u
        if 43.0 <= t < 51.5:      # friend walks beside him
            f2 = max(route_frac(t) - 0.0016, 0)
            tip2 = forward(route_upto(f2)[-1], cam)[0]
            badge(img, tip2[0] - 10, tip2[1] - br * 1.7 - 10, br * 0.85, "circle", 1.0, 0, cap=(40, 90, 170))
        if not (73.9 <= t < 84.8):
            badge(img, tip[0], tip[1] - br * 1.7, br, "circle", 1.0)
        else:
            badge(img, tip[0] - 5, tip[1] - br * 1.5, br, "circle", 1.0)
    draw_world(img, cam, t, tip)

    # dashed arrow to Hull (intro)
    arrow = None
    if 16.25 <= t < 19.6 and tip is not None:
        a = tip; b = scr(HULL_ARROW)
        prog = smooth((t - 16.4) / 1.1) * (1 - smooth((t - 18.9) / 0.6))
        d = b - a; L = float(np.hypot(*d))
        if L > 5 and prog > 0.01:
            n = d / L
            a2 = a + n * 70 + np.array([0, -62])
            dirv = (b - a2) / max(float(np.hypot(*(b - a2))), 1)
            end = a2 + (b - a2) * min(prog, 1.0) * (smooth((t - 16.4) / 1.1) > 0) * 1.0
            tot = float(np.hypot(*(end - a2)))
            pos = 0.0
            while pos < tot:
                q0 = a2 + dirv * pos; q1 = a2 + dirv * min(pos + 20, tot)
                cv2.line(img, tuple(np.round(q0).astype(int)), tuple(np.round(q1).astype(int)), C(255, 255, 255), 5, cv2.LINE_AA)
                pos += 32
            perp = np.array([-dirv[1], dirv[0]])
            tri = np.array([end + dirv * 6, end - dirv * 30 + perp * 17, end - dirv * 30 - perp * 17]).astype(np.int32)
            if prog > 0.15:
                cv2.fillPoly(img, [tri], C(255, 255, 255), cv2.LINE_AA)
            arrow = (end, prog)
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).convert("RGBA")
    text_overlays(img_pil, t, cam, tip, arrow)
    return cv2.cvtColor(np.array(img_pil.convert("RGB")), cv2.COLOR_RGB2BGR)


def text_overlays(pil, t, cam, tip, arrow):
    scr = lambda g: forward(np.array(g, dtype=np.float64), cam)[0]
    draw = ImageDraw.Draw(pil)
    s = cam[2]

    # ---- intro: "27 years walking"
    if A <= t < A + 2.2:
        p = scr(G(22.0, 39.0))
        u = smooth((t - A) / 0.25)
        fade = 1 - smooth((t - (A + 1.6)) / 0.5)
        tag(pil, YEARS_TXT + " years", p[0] + 20, p[1] - 150, 60, 8, "red", u * fade, 1.0, "ExtraBold")
        tag(pil, "walking", p[0] + 90, p[1] - 92, 54, 8, "white", u * fade, 1.0, "ExtraBold")
    # ---- Punta Arenas label + 1998
    if 12.9 <= t < 16.3:
        p = scr(PUNTA)
        u = smooth((t - 12.9) / 0.3)
        tag(pil, "Punta Arenas, Chile", p[0], p[1] + 38, 26, 0, "white", u, 1.0, "Bold")
    if T1998 <= t < 15.9:
        u = smooth((t - T1998) / 0.35)
        pop = 1 + 0.22 * math.sin(min(max((t - T1998) / 0.35, 0), 1) * math.pi)
        fade = 1 - smooth((t - 15.3) / 0.5)
        tag(pil, "1998", 190, 150, 120, 0, "white", u * fade, pop)
    # ---- bubble
    if 16.25 <= t < 19.4 and arrow is not None and tip is not None:
        u = smooth((t - 16.25) / 0.2) * (1 - smooth((t - 18.8) / 0.6))
        r = float(np.clip(40 * (s / 14.0) ** 0.5, 26, 58))
        bw, bh = 330, 150
        bx = int(max(14, min(W - bw - 14, tip[0] - 70))); by = int(tip[1] - r * 1.7 - r - bh - 46)
        full = ["I'll return home", "only on foot."]
        chars = int(len("".join(full)) * smooth((t - 16.4) / 1.3))
        layer = Image.new("RGBA", (W, H), (0, 0, 0, 0)); d2 = ImageDraw.Draw(layer)
        d2.rounded_rectangle((bx, by, bx + bw, by + bh), 34, fill=(255, 255, 255, 255))
        tx = int(min(max(tip[0], bx + 40), bx + bw - 40))
        d2.polygon([(tx - 18, by + bh - 4), (tx + 22, by + bh - 4), (tx - 6, by + bh + 34)], fill=(255, 255, 255, 255))
        f = font(40, "ExtraBold"); rem = chars
        for li, line in enumerate(full):
            shown = line[:max(0, rem)]; rem -= len(line)
            if shown:
                d2.text((bx + (bw - tw(d2, line, f)) / 2, by + 24 + li * 58), shown, font=f, fill=(18, 24, 40, 255))
        layer.putalpha(layer.split()[3].point(lambda v: int(v * u)))
        pil.alpha_composite(layer)
        if arrow[1] > 0.7:
            e = arrow[0]
            d3 = ImageDraw.Draw(pil); f2 = font(34, "ExtraBold")
            ss = "Hull, England"; w = tw(d3, ss, f2)
            d3.text((min(max(e[0] - w / 2, 12), W - w - 12), e[1] - 70), ss, font=f2, fill=(255, 255, 255), stroke_width=5, stroke_fill=(6, 12, 24))

    def at(g, dx=0, dy=0):
        p = scr(g); return p[0] + dx, p[1] + dy

    # ---- story tags -------------------------------------------------
    T2 = WT(4, "two")
    if T2 <= t < T2 + 3.4:
        x, y = at(G(-73.0, -12.0), 40, -40)
        tag(pil, "2 years", x, y, 70, 9, "white", vis(t, T2, T2 + 3.0, 0.4) * smooth((t - T2) / 0.2), popf(t, T2))
    if 24.9 <= t < 26.9:
        x, y = at(G(-77.7, 8.35), 0, 150)
        tag(pil, "Darién Gap", x, y, 56, -4, "white", vis(t, 24.4, 26.4, 0.5), popf(t, 24.4))
    T18 = WT(9, "18")
    if T18 <= t < 38.1:
        x, y = at(G(-80.2, 8.7), 60, -210)
        tag(pil, "18 days", x, y, 66, -7, "red", vis(t, T18, 37.6, 0.5), popf(t, T18), "ExtraBold")
    if 36.9 <= t < 38.1:
        if tip is not None:
            tag(pil, "NO VISA", tip[0] + 150, tip[1] + 215, 40, -9, "white", vis(t, 36.9, 37.6, 0.4), popf(t, 36.9))
    T06 = WT(10, "2006")
    if T06 <= t < 43.0:
        tag(pil, "2006", 170, 150, 110, 0, "white", vis(t, T06, 42.2, 0.5), popf(t, T06))
    TB = WT(10, "bering")
    if TB <= t < 44.4:
        x, y = at(G(-168.9, 65.9), 0, -120)
        a = vis(t, TB, 43.4, 0.8)
        d = ImageDraw.Draw(pil)
        tag(pil, "Bering Strait", x, y, 40, 0, "white", a, popf(t, TB), "ExtraBold")
    T14 = WT(12, "14")
    if T14 <= t < 49.3:
        x, y = at(G(-169.5, 66.1), 40, -210)
        tag(pil, "14 days", x, y, 66, 7, "white", vis(t, T14, 48.6, 0.5), popf(t, T14))
    T90 = WT(14, "90")
    if T90 <= t < 56.9:
        x, y = at(G(-170.0, 66.1), 30, 190)
        tag(pil, "every 90 days", x, y, 54, -6, "red", vis(t, T90, 56.2, 0.6), popf(t, T90), "ExtraBold")
    TBAN = WT(15, "ban")
    if TBAN <= t < 58.8:
        tag(pil, "BANNED  2013", W / 2, 360, 66, -6, "red", vis(t, TBAN, 58.0, 0.7), popf(t, TBAN), "ExtraBold")
    if 60.9 <= t < 63.5:
        x, y = at(G(-77.04, 38.9), 0, 90)
        tag(pil, "Russian Embassy, Washington", x, y, 34, 0, "white", vis(t, 60.9, 62.9, 0.5), popf(t, 60.9), "ExtraBold")
    T11 = WT(16, "11")
    if T11 <= t < 66.3:
        tag(pil, "11 years", 360, 420, 110, 8, "white", vis(t, T11, 65.8, 0.5), popf(t, T11))
    if 69.0 <= t < 73.6:
        x, y = at(G(50.2, 44.3), 0, -10)
        tag(pil, "Caspian Sea", x, y, 46, 0, "white", vis(t, 69.0, 73.0, 0.5), popf(t, 69.0), "ExtraBold")
    if 71.0 <= t < 72.9:
        for nm, g in (("CLOSED", G(48.0, 55.0)), ("CLOSED", G(54.0, 33.0))):
            x, y = at(g)
            tag(pil, nm, x, y, 46, -6, "white", vis(t, 70.9, 72.2, 0.5), popf(t, 70.9), "Black")
    if 74.9 <= t < 77.9 and tip is not None:
        tag(pil, "z z z", tip[0] + 105, tip[1] - 150, 46, -8, "white", vis(t, 75.4, 77.4, 0.5), popf(t, 75.4))
    if 78.4 <= t < 85.2:
        k = min(max((t - 78.6) / 5.2, 0), 1)
        day = max(1, int(round(31 * smooth(k))))
        tag(pil, f"Day {day}" if k < 1 else "31 days", 360, 300, 90, 0, "yellow" if k < 1 else "white", vis(t, 78.4, 84.6, 0.6), 1.0)
    T288 = WT(19, "288km")
    if T288 <= t < 85.0:
        tag(pil, "288 km", 360, 420, 80, 7, "red", vis(t, T288, 84.4, 0.6), popf(t, T288), "ExtraBold")
    if 85.3 <= t < 87.6:
        tag(pil, "2025", 170, 150, 110, 0, "white", vis(t, 85.3, 87.0, 0.5), popf(t, 85.3))
    if 88.2 <= t < 93.5:
        if tip is not None:
            tag(pil, "English Channel", tip[0] - 70, tip[1] + 150, 42, 0, "white", vis(t, 88.2, 93.0, 0.5), popf(t, 88.2), "ExtraBold")
    T20 = WT(21, "20")
    if T20 <= t < 93.5:
        tag(pil, "20 hours", 360, 250, 80, -6, "red", vis(t, T20, 92.9, 0.5), popf(t, T20), "ExtraBold")
    T3 = WT(21, "three")
    if T3 <= t < 93.5:
        tag(pil, "3 days", 360, 360, 80, 5, "white", vis(t, T3, 92.9, 0.5), popf(t, T3))
    TO = WT(22, "october")
    if TO <= t < 99.3:
        x, y = at(G(1.32, 51.13), 190, 60)
        tag(pil, "Oct 5, 2026", x, y, 52, -5, "white", vis(t, TO, 96.0, 0.6), popf(t, TO), "ExtraBold")
    T400 = WT(22, "400")
    if T400 <= t < 99.6:
        tag(pil, "400 km", 360, 330, 90, -6, "red", vis(t, T400, 99.0, 0.6), popf(t, T400), "ExtraBold")
    if 98.5 <= t < 105.2:
        x, y = at(HULL_G, 0, 60)
        tag(pil, "Hull", x, y, 44, 0, "white", vis(t, 98.5, 104.8, 0.5), popf(t, 98.5), "ExtraBold")
    TN = WT(23, "november")
    if TN <= t < 106.9:
        tag(pil, "Nov 2, 2026", 360, 300, 70, -4, "white", vis(t, TN, 106.4, 0.6), popf(t, TN), "ExtraBold")
    T28 = WT(23, "28")
    if T28 <= t < 106.9:
        tag(pil, "28 years + 1 day", 360, 420, 56, 5, "red", vis(t, T28, 106.4, 0.6), popf(t, T28), "ExtraBold")


def finish(img, t, globe=False):
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).convert("RGBA")
    if globe:
        k = t - 107.21
        items = [("50,000 km", 107.21, 150), ("4 continents", 108.91, 232), ("1 rule", 110.10, 314)]
        for text, t0, y in items:
            if t >= t0:
                u = popf(t, t0)
                tag(pil, text, 360, y, 62, 0, "blue", min(u, 1.0), u, "ExtraBold")
    draw = ImageDraw.Draw(pil)
    for a, b, g, hl in CHUNKS:
        if a <= t < b:
            f = font(42, "ExtraBold")
            sp = tw(draw, " ", f)
            ws = [tw(draw, w, f) for w in g]
            total = sum(ws) + sp * (len(g) - 1)
            x = (W - total) / 2; y = 1060
            for w, wd in zip(g, ws):
                col = (255, 214, 64) if key(w) in hl else (255, 255, 255)
                draw.text((x, y), w, font=f, fill=col, stroke_width=5, stroke_fill=(6, 12, 24))
                x += wd + sp
            break
    return cv2.cvtColor(np.array(pil.convert("RGB")), cv2.COLOR_RGB2BGR)


# =============================================================== motion blur + CLI
def cam_speed(t):
    a, b = camera(max(t - 0.017, 0)), camera(t + 0.017)
    d_pos = math.hypot((b[0] - a[0]) * b[2], (b[1] - a[1]) * b[2])
    d_zoom = abs(math.log(b[2] / a[2])) * 380
    d_rot = abs(b[3] - a[3]) * 360 + abs(b[4] - a[4]) * 260
    return d_pos + d_zoom + d_rot


def render_mb(t):
    if t < 2.0:
        offs = [-0.0167, -0.008, 0.0, 0.008, 0.0167]
    else:
        sp = cam_speed(t)
        if sp > 55:
            offs = [-0.016, -0.008, 0.0, 0.008, 0.016]
        elif sp > 22:
            offs = [-0.012, 0.0, 0.012]
        else:
            return render(t)
    acc = None
    for o in offs:
        fr = render(max(0.0, t + o)).astype(np.float32)
        acc = fr if acc is None else acc + fr
    return (acc / len(offs)).astype(np.uint8)


def render_chunk(a, b, out):
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                          "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
    for i in range(a, b):
        p.stdin.write(render_mb(i / FPS).tobytes())
    p.stdin.close(); p.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--test", type=float, nargs="*")
    ap.add_argument("--range", type=int, nargs=2)
    ap.add_argument("--end", type=float, default=None, help="render only the first N seconds (quick preview)")
    ap.add_argument("--out", default=os.path.join(HERE, "output", "karl_bushby_full.mp4"))
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    total = int(math.ceil((args.end or VIDEO_END) * FPS))
    if args.test is not None:
        fr = [cv2.resize(render(t), (360, 640)) for t in args.test]
        rows = []
        for i in range(0, len(fr), 8):
            row = fr[i:i + 8]
            while len(row) < 8:
                row.append(np.zeros_like(fr[0]))
            rows.append(np.concatenate(row, 1))
        cv2.imwrite(os.path.join(HERE, "output", "test.png"), np.concatenate(rows, 0))
        print("wrote output/test.png")
        return
    if args.range:
        render_chunk(args.range[0], args.range[1], os.path.join(HERE, "output", "part.mp4"))
        return
    n = max(1, args.workers)
    edges = [int(round(total * i / n)) for i in range(n + 1)]
    parts, procs = [], []
    import multiprocessing as mp
    for i in range(n):
        out = os.path.join(HERE, "output", f"part_{i:02d}.mp4")
        parts.append(out)
        pr = mp.Process(target=render_chunk, args=(edges[i], edges[i + 1], out))
        pr.start(); procs.append(pr)
    for pr in procs:
        pr.join()
        if pr.exitcode != 0:
            sys.exit("a render worker failed")
    lst = os.path.join(HERE, "output", "parts.txt")
    open(lst, "w").write("".join(f"file '{p}'\n" for p in parts))
    subprocess.check_call(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-i", AUDIO,
                           "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", args.out])
    for p in parts:
        os.remove(p)
    print("done ->", args.out)


if __name__ == "__main__":
    main()
