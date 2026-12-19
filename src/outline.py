"""Read font outlines as geometry. All coverage and compositing run in GLSL."""

from functools import lru_cache
from pathlib import Path

import moderngl as gl
import numpy as np
from fontTools.pens.basePen import BasePen
from fontTools.ttLib import TTFont


@lru_cache(None)
def face(name):
    file, idx = {
        "grotesk": ("HelveticaNeue.ttc", 1),
        "heavy": ("HelveticaNeue.ttc", 9),
        "roman": ("Bodoni 72.ttc", 0),
        "display": ("Didot.ttc", 0),
        "sb": ("Baskerville.ttc", 4),
        "italic": ("Baskerville.ttc", 3),
        "sans": ("Avenir Next.ttc", 2),
        "light": ("Avenir Next.ttc", 5),
        "fg": ("Futura.ttc", 2),
        "cond": ("Avenir Next Condensed.ttc", 8),
        "mono": ("IBMPlexMono-Medium.otf", 0),
        "boldmono": ("IBMPlexMono-SemiBold.otf", 0),
        "focal": ("Focal-Black-Web.otf", 0),
        "op": ("Optima.ttc", 0),
    }[name]
    for path in [
        Path.home() / "Library/Fonts",
        Path("/System/Library/Fonts"),
        Path("/System/Library/Fonts/Supplemental"),
    ]:
        if (path / file).is_file():
            f = TTFont(path / file, fontNumber=idx)
            return f.getGlyphSet(), f.getBestCmap(), f["head"].unitsPerEm
    raise ValueError(file)


class Curves(BasePen):
    def __init__(self, gs):
        super().__init__(gs)
        self.lines = []

    def _moveTo(self, p):
        self.lines.append([np.array(p)])

    def _lineTo(self, p):
        self.lines[-1].append(np.array(p))

    def _curveToOne(self, a, b, c):
        p = self.lines[-1][-1]
        u = np.linspace(0, 1, 17)[1:, None]
        self.lines[-1].extend(
            (1 - u) ** 3 * p
            + 3 * u * (1 - u) ** 2 * a
            + 3 * u * u * (1 - u) * b
            + u**3 * c
        )

    def _qCurveToOne(self, a, b):
        p = self.lines[-1][-1]
        u = np.linspace(0, 1, 13)[1:, None]
        self.lines[-1].extend((1 - u) ** 2 * p + 2 * u * (1 - u) * a + u * u * b)


@lru_cache(None)
def glyph(name, c):
    gs, cmap, em = face(name)
    pen = Curves(gs)
    g = gs[cmap[ord(c)]]
    g.draw(pen)
    return tuple(np.asarray(l) / em for l in pen.lines if len(l) > 2), g.width / em


class Die:
    def __init__(self, w, h):
        self.wh = np.float64([w, h])
        self.pieces = []

    def poly(self, points, ch=0, sign=1):
        # Each directed edge contributes a signed triangle. The shader sums the winding number.
        points = np.float64(points) / self.wh * 2 - 1
        count = len(points)
        if count < 3:
            return
        p = np.stack(
            (np.tile(points[0], (count - 2, 1)), points[1:-1], points[2:]), axis=1
        ).reshape(-1, 2)
        mesh = np.zeros((len(p), 5), np.float32)
        mesh[:, :2] = p
        mesh[:, ch + 2] = sign
        self.pieces.append(mesh)

    def text(
        self, s, x, y, w, h, font="sans", space=0, ch=0, align=0.5, slant=0, angle=0
    ):
        paths = []
        cursor = 0.0
        for c in s:
            contours, advance = glyph(font, c)
            paths.extend([p + [cursor, 0] for p in contours])
            cursor += advance + space
        allpts = np.vstack(paths) * [1, -1]
        minimum = allpts.min(axis=0)
        sx, sy = np.ptp(allpts, axis=0)
        if w is None:
            w = h * sx / sy
        if h is None:
            h = w * sy / sx
        rad = np.radians(angle)
        rot = np.array([[np.cos(rad), np.sin(rad)], [-np.sin(rad), np.cos(rad)]])
        for l in paths:
            p = (l * [1, -1] - minimum) * [w / sx, h / sy] - [w * align, 0]
            p[:, 0] += slant * (h / 2 - p[:, 1])
            self.poly(p @ rot + [x, y], ch)

    def circle(self, x, y, r, ch=0):
        a = np.linspace(0, 2 * np.pi, 181)
        self.poly(np.c_[x + r * np.cos(a), y + r * np.sin(a)], ch)

    def box(self, x, y, w, h, ch=0):
        self.poly([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], ch)

    def line(self, points, weight, ch=0):
        pts = np.asarray(points)
        delta = np.gradient(pts, axis=0)
        normal = delta[:, ::-1] * [-1, 1]
        offset = (
            normal
            / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
            * weight
            * 0.5
        )
        self.poly(np.vstack([pts + offset, (pts - offset)[::-1]]), ch)

    def bake(self, ctx, scale=8):
        size = tuple((self.wh * scale).astype(int))
        here = Path(__file__).parent

        def shader(name):
            return (here / name).read_text()

        program = ctx.program(
            vertex_shader=shader("edges.vert"), fragment_shader=shader("winding.frag")
        )
        tex = ctx.texture(size, 4, dtype="f2")
        fb = ctx.framebuffer([tex])
        fb.use()
        fb.clear()
        buf = ctx.buffer(np.vstack(self.pieces))
        mesh = ctx.vertex_array(program, [(buf, "2f 3f", "point", "layer")])
        ctx.enable(gl.BLEND)
        ctx.blend_func = gl.ONE, gl.ONE
        mesh.render(gl.TRIANGLES)
        ctx.disable(gl.BLEND)
        # Convert signed winding into coverage once, before area filtering.
        out = ctx.texture(size, 4, dtype="f1")
        resolve = ctx.program(
            vertex_shader=shader("screen.vert"), fragment_shader=shader("resolve.frag")
        )
        dst = ctx.framebuffer([out])
        dst.use()
        tex.use(0)
        quad = ctx.vertex_array(resolve, [])
        quad.render(vertices=3)
        out.repeat_x = out.repeat_y = False
        out.build_mipmaps()
        out.filter = (gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR)
        out.anisotropy = min(8.0, ctx.max_anisotropy)
        for o in [quad, mesh, fb, tex, buf, program, resolve, dst]:
            o.release()
        return out


def load_die(ctx, index, rebuild=False):
    """Load a shader-baked print separation or rebuild it from local font outlines."""
    from designs import designs
    from media import ROOT, cv

    if rebuild:
        return designs[index]().bake(ctx)
    file = ROOT / "dies" / f"{index}.png"
    img = cv.imread(str(file), cv.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(file)
    rgba = cv.cvtColor(img, cv.COLOR_BGR2RGBA)
    tex = ctx.texture((img.shape[1], img.shape[0]), 4, rgba.tobytes())
    tex.repeat_x = tex.repeat_y = False
    tex.build_mipmaps()
    tex.filter = gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR
    tex.anisotropy = min(8.0, ctx.max_anisotropy)
    return tex
