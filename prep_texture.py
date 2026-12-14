"""Builds the satellite-style terrain texture (mip levels) from the free
NASA Blue Marble + shaded-relief images shipped inside the `basemap-data` pip package.
Run once:  python prep_texture.py
"""
import os, numpy as np, cv2
from PIL import Image
import mpl_toolkits.basemap_data as bd
Image.MAX_IMAGE_PIXELS = None
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "tex"); os.makedirs(OUT, exist_ok=True)
d = os.path.dirname(bd.__file__) if hasattr(bd, "__file__") and bd.__file__ else list(bd.__path__)[0]
bm = np.array(Image.open(os.path.join(d, "bmng.jpg")).convert("RGB"))
sr = np.array(Image.open(os.path.join(d, "shadedrelief.jpg")).convert("RGB"))
H, W = sr.shape[:2]
L0 = np.zeros((H, W, 3), np.uint8)
band, pad = 450, 24
for y0 in range(0, H, band):
    a = max(0, y0 - pad); b = min(H, y0 + band + pad)
    by0 = a // 2; by1 = (b + 1) // 2
    seg = cv2.resize(bm[by0:by1], (W, (by1 - by0) * 2), interpolation=cv2.INTER_CUBIC)[(a - by0 * 2):(a - by0 * 2) + (b - a)].astype(np.float32)
    L = cv2.cvtColor(sr[a:b], cv2.COLOR_RGB2GRAY).astype(np.float32)
    hp = L - cv2.GaussianBlur(L, (0, 0), 5)
    mod = 1 + np.clip(hp * 0.035, -0.45, 0.45)
    out = seg * mod[..., None]
    blur = cv2.GaussianBlur(out, (0, 0), 2.0)
    out = np.clip(out + 0.6 * (out - blur), 0, 255)
    out = np.clip((out / 255.0) ** 0.93 * 255 * 1.04, 0, 255).astype(np.uint8)
    L0[y0:min(H, y0 + band)] = out[(y0 - a):(y0 - a) + min(band, H - y0)]
np.save(os.path.join(OUT, "L0.npy"), L0)
cur = L0
for k in range(1, 6):
    cur = cv2.resize(cur, (cur.shape[1] // 2, cur.shape[0] // 2), interpolation=cv2.INTER_AREA)
    np.save(os.path.join(OUT, f"L{k}.npy"), cur)
print("texture ready", L0.shape)
