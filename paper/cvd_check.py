"""Iki renkli paletin renk korlugu altinda ayirt edilebilirligini sinar.

Vienot, Brettel ve Mollon (1999) dikromat benzetimi + CIE Lab'da dE76.
Kullanicinin "bu cift kontrolden gecti" demesi yeterli degil; proje boyunca
her sayiyi dogruladik, rengi de dogruluyoruz.
"""
import itertools
import numpy as np

def srgb_to_lin(c):
    c = np.asarray(c, float) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

def lin_to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055) * 255

RGB2LMS = np.array([[0.31399022, 0.63951294, 0.04649755],
                    [0.15537241, 0.75789446, 0.08670142],
                    [0.01775239, 0.10944209, 0.87256922]])
LMS2RGB = np.linalg.inv(RGB2LMS)

SIM = {   # Vienot/Brettel dikromat izdusumleri
 "protanopia":   np.array([[0, 1.05118294, -0.05116099], [0, 1, 0], [0, 0, 1]]),
 "deuteranopia": np.array([[1, 0, 0], [0.9513092, 0, 0.04866992], [0, 0, 1]]),
 "tritanopia":   np.array([[1, 0, 0], [0, 1, 0], [-0.86744736, 1.86727089, 0]]),
}

def simulate(hexcol, kind):
    rgb = np.array([int(hexcol[i:i + 2], 16) for i in (1, 3, 5)], float)
    lms = RGB2LMS @ srgb_to_lin(rgb)
    return lin_to_srgb(LMS2RGB @ (SIM[kind] @ lms))

def to_lab(rgb):
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722],
                  [0.0193, 0.1192, 0.9505]])
    xyz = M @ srgb_to_lin(rgb) / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])

def lum(hexcol):
    rgb = np.array([int(hexcol[i:i + 2], 16) for i in (1, 3, 5)], float)
    return float(srgb_to_lin(rgb) @ np.array([0.2126, 0.7152, 0.0722]))

def report(name, cols):
    print(f"\n{name}: " + "  ".join(f"{k}={v}" for k, v in cols.items()))
    hexes = list(cols.values())
    rgbs = {h: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float) for h in hexes}
    worst = 1e9
    for a, b in itertools.combinations(hexes, 2):
        d0 = np.linalg.norm(to_lab(rgbs[a]) - to_lab(rgbs[b]))
        print(f"  normal gorus      dE76 {d0:6.1f}")
        for kind in SIM:
            da = np.linalg.norm(to_lab(simulate(a, kind)) - to_lab(simulate(b, kind)))
            worst = min(worst, da)
            print(f"  {kind:<16}  dE76 {da:6.1f}")
        print(f"  gri ton farki (bagil parlaklik): {abs(lum(a) - lum(b)):.3f}")
    print(f"  >>> en kotu durum dE76 = {worst:.1f}  ({'GECER' if worst >= 20 else 'ZAYIF'})")
    return worst

if __name__ == "__main__":
    report("secilen", {"mor": "#6A3D9A", "hardal": "#B8860B"})
    for p, m in [("#5E3C99", "#A67C00"), ("#703D9C", "#C8930A"), ("#5B2C8D", "#AD8403")]:
        report("aday", {"mor": p, "hardal": m})
