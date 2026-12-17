"""Art style reader.

Reads five engine art settings from a single reference frame:
colour theme, shading, prop design, fog and tone. The matching Godot world
(godot_world/) can then re-render any scene with the settings that were read.

Features: DINOv2 token mean and std (layers 5, 9, 12), DINOv2 means inside the
predicted ground / prop / structure regions (layers 9, 12), colour, edge and
fog-band statistics and the tone estimate. Heads saved with ext=1 also use
DINOv2 statistics of an exposure-normalised copy of the frame and hand-made edge
features (orientation histograms, structure-tensor coherence at two scales and
gradient histograms, globally and inside the prop region). Heads saved with ext=2
also use a colour-ratio block for tone (log R/G and log B/G histograms of unclipped
pixels, whole frame and far band, plus clipping shares). Classifier: ridge one-vs-rest, where
every setting except the theme also has a theme-conditional ridge that is
averaged with the global one. The frame and its mirror image are both scored.
"""
from pathlib import Path
import numpy as np
from PIL import Image
from .model import SceneToneMatch, load_frame, LUMA, WEIGHTS, MEAN, STD

SETTINGS = {
    "theme": ["natural", "neon night", "pastel", "noir", "sunset"],
    "shading": ["smooth", "cel", "ink outline"],
    "design": ["classic", "wonky handmade", "rounded toy"],
    "fog": ["clear", "normal", "dense"],
    "tone": ["cold", "neutral", "warm"],
}
NAMES = list(SETTINGS)
SIZES = [len(v) for v in SETTINGS.values()]


def _boxf(x, r):
    c = np.cumsum(np.cumsum(np.pad(x, ((r + 1, r), (r + 1, r)), mode="edge"), 0), 1)
    k = 2 * r + 1
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / k ** 2


class StyleReader:
    def __init__(self, base: SceneToneMatch | None = None, weights: str | Path = WEIGHTS, **kw):
        self.m = base or SceneToneMatch(weights=weights, **kw)
        z = np.load(Path(weights) / "style_head.npz")
        self.mu, self.sd = z["mu"].astype("f8"), z["sd"].astype("f8")
        self.nd, self.wcol = int(z["nd"]), float(z["wcol"])
        self.W = [z[f"W{i}"].astype("f8") for i in range(5)]
        self.Wc = {t: [z[f"Wc{t}_{i}"].astype("f8") for i in range(5)] for t in range(5)}
        self.ext = int(z["ext"]) if "ext" in z.files else 0

    # ---------- features
    def features(self, im: Image.Image, chroma: np.ndarray | None = None) -> np.ndarray:
        """Feature vector of one frame. `chroma` lets the mirror image reuse the colour-ratio block of the original."""
        m = self.m
        torch = m.torch
        seg = m.segment(im)
        depth, cls = seg["depth"].reshape(1440), seg["classes"].reshape(1440)
        a0 = (np.asarray(im.resize(tuple(m.cfg["dino_input"]), Image.Resampling.BICUBIC), "f4") / 255. - MEAN) / STD
        x = torch.from_numpy(a0[None]).permute(0, 3, 1, 2).contiguous().to(m.device)
        with torch.inference_mode():
            hs = m.dino(pixel_values=x, output_hidden_states=True).hidden_states
        toks = [hs[i][0, 1:].float().cpu().numpy() for i in m.cfg["dino_layers"]]
        d = []
        for t in toks:
            d += [t.mean(0), t.std(0)]
        for t in toks[1:]:
            for c in range(3):
                k = cls == c
                d.append(t[k].mean(0) if k.sum() >= 5 else t.mean(0))
        a = np.asarray(im, "f4") / 255.
        lum = a @ LUMA
        mx, mn = a.max(2), a.min(2)
        s = (mx - mn) / (mx + 1e-4)
        hue = np.asarray(im.convert("HSV"), "f4")[..., 0] / 255.
        hh = np.histogram(hue, 12, (0, 1), weights=s)[0] / (s.sum() + 1e-4)
        gx, gy = np.abs(np.diff(lum, axis=1))[:-1], np.abs(np.diff(lum, axis=0))[:, :-1]
        g = np.sqrt(gx ** 2 + gy ** 2)
        gh = np.histogram(np.log10(g + 1e-4), 10, (-4, 0))[0] / g.size
        col = np.concatenate([
            a.reshape(-1, 3).mean(0), a.reshape(-1, 3).std(0), np.percentile(lum, [5, 25, 50, 75, 95]),
            np.histogram(lum, 12, (0, 1))[0] / lum.size, np.histogram(s, 8, (0, 1))[0] / s.size, hh, gh,
            [s.mean(), (lum < .06).mean(), (g > .2).mean(), lum[:200].mean() - lum[400:].mean(), lum[:200].std(), lum[400:].std()],
            m._global(a), m._bands(a, depth), [m._base_tone(a, depth)]])
        base = np.concatenate(d + [col]).astype("f4")
        if not self.ext:
            return base
        dx, ex = self._extra(im, cls)
        out = [base[:4608], dx, base[4608:], ex]
        if self.ext >= 2:
            out.append(self._chroma(im, seg["depth"]) if chroma is None else chroma)
        return np.concatenate(out).astype("f4")

    @staticmethod
    def _chroma(im: Image.Image, depth: np.ndarray) -> np.ndarray:
        """Colour-ratio block for tone: log(R/G), log(B/G) histograms of unclipped pixels (whole frame, far band) and clipping shares."""
        a = np.asarray(im, "f4") / 255.
        H, W = a.shape[:2]
        gh, gw = depth.shape
        D = np.kron(depth, np.ones((H // gh, W // gw)))[:H, :W]
        far = D >= np.quantile(D, .6)
        ok = (a > .03).all(2) & (a < .97).all(2)
        lr = np.log(a[..., 0] + 1e-3) - np.log(a[..., 1] + 1e-3)
        lb = np.log(a[..., 2] + 1e-3) - np.log(a[..., 1] + 1e-3)
        f = []
        for reg in (ok, ok & far):
            n = max(reg.sum(), 1)
            h = np.histogram2d(np.clip(lr[reg], -2, 2), np.clip(lb[reg], -2, 2), 8, [[-2, 2], [-2, 2]])[0] / n
            any_ = reg.any()
            f += list(h.ravel()) + [lr[reg].mean() if any_ else 0., lb[reg].mean() if any_ else 0.,
                                    np.median(lr[reg]) if any_ else 0., np.median(lb[reg]) if any_ else 0., reg.mean()]
        f += list((a > .97).mean((0, 1))) + list((a < .03).mean((0, 1)))
        return np.array(f, "f4")

    def _dino_stats(self, im: Image.Image) -> np.ndarray:
        m = self.m
        torch = m.torch
        a0 = (np.asarray(im.resize(tuple(m.cfg["dino_input"]), Image.Resampling.BICUBIC), "f4") / 255. - MEAN) / STD
        x = torch.from_numpy(a0[None]).permute(0, 3, 1, 2).contiguous().to(m.device)
        with torch.inference_mode():
            hs = m.dino(pixel_values=x, output_hidden_states=True).hidden_states
        out = []
        for i in m.cfg["dino_layers"]:
            t = hs[i][0, 1:].float()
            out += [t.mean(0).cpu().numpy(), t.std(0).cpu().numpy()]
        return np.concatenate(out)

    def _extra(self, im: Image.Image, cls: np.ndarray):
        prop = np.kron(cls.reshape(30, 48) == 2, np.ones((20, 20), bool))
        a = np.asarray(im, "f4") / 255.
        med = float(np.median(a @ LUMA))
        g = float(np.clip(np.log(.42) / np.log(max(med, .01)), .35, 1.))
        ae = np.clip(a ** g, 0, 1)
        L = ae @ LUMA
        gy, gx = np.gradient(L)
        mag = np.hypot(gx, gy)
        ang = np.mod(np.arctan2(gy, gx), np.pi)
        J = [gx * gx, gy * gy, gx * gy]

        def coh(r):
            xx, yy, xy = [_boxf(j, r) for j in J]
            return np.sqrt((xx - yy) ** 2 + 4 * xy ** 2) / (xx + yy + 1e-6)

        cs, cl = coh(2), coh(10)
        edge = mag > .02
        f = []
        for reg in (np.ones_like(prop), prop):
            e = edge & reg
            n = max(e.sum(), 1)
            f += list(np.histogram(ang[e], 12, (0, np.pi), weights=mag[e])[0] / (mag[e].sum() + 1e-6))
            f += [cs[e].sum() / n, cl[e].sum() / n, (cl[e] / (cs[e] + 1e-3)).sum() / n, e.mean() / max(reg.mean(), 1e-3)]
            rr = reg.astype(bool)
            mm = mag[rr] if rr.any() else mag.ravel()
            f += list(np.histogram(np.log10(mm + 1e-4), 10, (-4, 0))[0] / mm.size) + [((mm > .002) & (mm < .02)).mean(), (mm <= .002).mean()]
        f += [g, med, prop.mean()]
        ime = Image.fromarray((ae * 255).astype("u1"))
        return self._dino_stats(ime), np.array(f, "f4")

    # ---------- classifier
    def _scores(self, x: np.ndarray) -> list:
        z = (x.astype("f8") - self.mu) / self.sd
        z[self.nd:] *= self.wcol
        z1 = np.r_[z, 1.]
        S = [z1 @ w for w in self.W]
        th = int(S[0].argmax())
        for i in range(1, 5):
            S[i] = .5 * S[i] + .5 * (z1 @ self.Wc[th][i])
        return S

    def read(self, image) -> dict:
        """Return the five settings read from one frame, with per-setting margins."""
        im = load_frame(image)
        x = self.features(im)
        c = x[-144:] if self.ext >= 2 else None
        a = self._scores(x)
        b = self._scores(self.features(im.transpose(Image.Transpose.FLIP_LEFT_RIGHT), chroma=c))
        out, levels, margin = {}, {}, {}
        for i, name in enumerate(NAMES):
            s = a[i] + b[i]
            k = int(s.argmax())
            levels[name] = k
            out[name] = SETTINGS[name][k]
            top = np.sort(s)[::-1]
            margin[name] = round(float(top[0] - top[1]), 3)
        return dict(settings=out, levels=levels, margin=margin)

    @staticmethod
    def godot_job(levels: dict) -> dict:
        """Settings in the job format of godot_world (theme, shade, design, fog, grade)."""
        return dict(theme=levels["theme"], shade=levels["shading"], design=levels["design"],
                    fog=levels["fog"], grade=levels["tone"] - 1)
