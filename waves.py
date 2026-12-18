from collections import namedtuple

import imageio_ffmpeg
import numpy as np
from numpy import abs, cos, exp, sin
from numpy import maximum as hi
from PIL import Image, ImageChops, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter


FPS = 60
SECONDS = 14
COLS, ROWS = 135, 160
SWELL = (2, 47)
FOAM = " .:~+oxO08@"


Page = namedtuple("Page", "letters rgb")
rng = np.random.default_rng(218493)
Y, X = np.indices((160, 135), dtype="f")
X = X - 67
Y = (Y - 79.5) * 1.5
S = 0.607 * X - 0.795 * Y
D = 0.795 * X + 0.607 * Y
seed, grain, glint, lit, frag = rng.random((5, *S.shape), dtype="f")
field = rng.uniform(-1, 1, (256, 256)).astype("f")


def smooth(v):
    v = np.clip(v, 0, 1)
    return v * v * (3 - 2 * v)


def step(a, b, v):
    return smooth((v - a) / (b - a))


def bell(x):
    return exp(-x * x)


def noise(x, y):
    x = x + 512
    y = np.asarray(y, dtype="f") + 512
    i = x.astype(np.int32)
    j = y.astype(np.int32)
    a = x - i.astype("f")
    b = y - j.astype("f")
    a = a * a * (3 - 2 * a)
    b = b * b * (3 - 2 * b)
    i0, i1 = i & 255, (i + 1) & 255
    j0, j1 = j & 255, (j + 1) & 255
    return ((1 - a) * field[j0, i0] + a * field[j0, i1]) * (1 - b) + (
        (1 - a) * field[j1, i0] + a * field[j1, i1]
    ) * b


def pick(text, level):
    ids = np.clip(level * len(text), 0, len(text) - 1).astype("i")
    return np.frombuffer(text.encode("ascii"), "u1")[ids]


def tint(a, b, v):
    a, b = np.asarray(a, "f"), np.asarray(b, "f")
    return a + (b - a) * np.clip(v, 0, 1)[..., None]


def page(letters, rgb):
    return Page(
        letters,
        np.where((letters != 32)[..., None], np.clip(rgb, 0, 255), 0).astype("u1"),
    )


bevel = (
    3.8 * sin(0.083 * S + 0.6) + 2.7 * sin(0.141 * S - 1.7) + 2.3 * noise(S / 14, 4.1)
)
phase = 0.0049 * S + 0.16 * sin(S * 0.056 + 1.7) + 0.033 * sin(S * 0.3)
coarse = noise(S / 6, 2.3)


def pulse(t, top, start, span, retreat):
    u = (t - start) / span
    flow = step(-0.25, 0.22, u)
    up = 1 - hi(0, 1 - u) ** 1.72
    v = (t - start - span) / retreat
    fall = step(0, 1.1, v)
    reach = -17 + (top + 17) * flow * (up - fall)
    return reach, flow * step(0.23, -0.12, v)


def shoreline(t, heights, S, phase, bevel, coarse):
    t = t + phase
    a, pa = pulse((t + 3) % 14 - 3, heights[0], -0.84, 3.02, 3.42)
    b, pb = pulse((t + 0.55) % 14 - 0.55, heights[1], 5.62, 3.13, 4.15)
    reach = hi(a, b)
    theta = 2 * np.pi * t / 14
    arc = bevel + 2.5 * sin(0.23 * S + 2 * theta) + 1.2 * sin(0.59 * S - 4 * theta)
    lip = noise(S * 0.83, 3 * sin(theta) + S * 0.09 + reach * 0.14)
    return reach + arc + 1.5 * lip + 1.6 * coarse, hi(pa, pb)


def drift(t, heights):
    return shoreline(t, heights, S, phase, bevel, coarse)


ripples = noise(0.064 * S, 0.28 * D + 0.85 * sin(S * 0.093))
dune = noise(0.046 * S, 0.075 * D) + 0.41 * ripples + 0.2 * noise(S * 0.15, D * 0.58)
sandshine = 0.39 + 0.42 * grain + 0.18 * dune + 0.13 * lit
fringe = step(80, 31, D + 4 * dune + 7 * grain) * step(114, 80, abs(S))
bed = pick(" ...'.,.:;+x", 0.08 + 0.65 * glint + 0.13 * dune)


def beach(t, edge):
    z = D - edge
    w = 2 * np.pi * t / 14
    high = (t - 7.29 + phase) % 14
    low = (t - 1.12 + phase) % 14
    wet = step(0.2, 1.19, high) * step(8.4, 1, high) * step(52, 41, D - bevel)
    wet = hi(wet, step(7, -1, D - bevel) * step(0.05, 0.84, low) * step(5.6, 1, low))
    wet = hi(wet, 0.8 * step(13, 0, z))
    light = fringe * sandshine * (0.91 + 0.23 * bell((D - 19) / 23))
    gain = light * (1 - 0.53 * wet)
    label = np.where(grain > 0.93, pick("+:o*", lit), bed)
    label = np.where((gain < 0.115) | (seed > fringe), 32, label)
    color = tint((129, 62, 34), (255, 184, 90), grain * 0.85 + 0.25 * dune)
    color = tint(color, (189, 104, 61), wet * 0.49)
    rgb = color * gain[..., None] * 1.42
    label = np.where(z <= 0, 32, label)

    reflected = wet * (0.6 + 0.37 * sin(S * 0.13 - D * 0.33 + 4 * w)) * step(29, 2, z)
    rgb += tint((44, 95, 138), (111, 226, 230), grain) * reflected[..., None]
    return page(label, rgb)


def sea(t, edge, rush, foam, swell):
    small, large = swell
    w = 2 * np.pi * t / 14
    z = edge - D

    q = S + 0.85 * sin(0.47 * D - 4 * w) + 1.93 * sin(D * 0.21 + 2 * w + S * 0.16)
    advect = step(-52, -7, D) * 0.74 + 0.12
    v = D - advect * edge + 0.065 * D * sin(S * 0.069 + 2 * w)
    dx = noise(q * 0.124 + 1.12 * cos(2 * w), v * 0.103 + 1.07 * sin(2 * w))
    dy = noise(q * 0.084 - 1.7 * sin(w), v * 0.137 + 1.2 * cos(w))
    p = q + dx * 4
    r = v + dy * 3.6
    eddy = noise(0.25 * p + sin(w), r * 0.27 - cos(2 * w))
    fines = noise(p * 0.59 + cos(3 * w), r * 0.54 + sin(2 * w))
    lace = abs(eddy + 0.24 * fines + 0.37 * dx)
    net = step(0.27, 0.015, lace)

    swell = (
        D + 0.9 * sin(S * 0.51 - 3 * w) + 2.4 * sin(0.094 * S + 3 * w) + 1.08 * coarse
    )
    satin = noise(S / 8 + 0.64 * sin(3 * w), swell * 0.55 + 3 * cos(2 * w))
    streak = sin(0.81 * swell - 16 * w + 2.4 * satin)
    ray = bell((S + 11 + 13 * sin(0.068 * D + 2 * w)) / 23)
    offshore = step(-84, -26, D + 7 * dx) * step(122, 88, abs(S))
    shallow = step(-40, 8, D - bevel)
    wave = step(0.39, 1, streak) * step(0.04, 0.86, satin + 0.53 * glint)
    water = (
        0.16
        + 0.26 * shallow
        + 0.31 * (dy + 0.55)
        + 0.095 * fines
        + wave * (0.59 + 0.48 * ray)
    )

    glints = step(0.31, 0.96, cos(0.36 * swell - 8 * w + dy + dx * 0.83)) * step(
        -0.56, 0.76, dx + 0.43 * eddy
    )
    water += glints * (0.49 + 0.38 * ray)
    water *= 0.89 + 0.21 * sin(0.22 * swell - 6 * w + 1.1 * dx)

    trail = np.zeros_like(D)
    lip = np.zeros_like(D)
    glimmer = np.zeros_like(D)
    for j, (start, speed) in enumerate([(-0.84, 16), (5.62, 19)]):
        a = (t + phase - start + 8) % 14 - 8
        center = (
            -17
            + speed * a
            + bevel * 0.75
            + 2.3 * sin(S * 0.15 - 3 * w + j)
            + 1.5 * coarse
        )
        dz = center - D + eddy * 1.7 + fines * 0.7
        rising = step(-4.2, -1, a) * step(0.76, -0.04, a)
        wake = step(0.08, -0.2, a) * step(-5, -0.5, a)
        trail += wake * (0.45 * bell((dz + 3) / 7) + 0.31 * bell((dz + 19) / 3.7))
        bright = step(-1.15, -0.84, a - abs(S + 16) * 0.007)
        lip += rising * bell(dz / (1.8 + 3.2 * bright)) * (0.39 + 1.12 * bright)
        glimmer += step(-0.34, 0.03, a - abs(S + 16) * 0.008) * step(2.44, 0.77, a)

    arrival = 5.68 + 0.0077 * abs(S + 13) + 0.062 * sin(S * 0.19)
    flash = step(-0.08, 0.17, t - arrival) * step(2.37, 0.32, t - arrival)
    energy = (0.26 + 0.74 * rush) * (0.70 + 0.60 * glimmer) + 0.59 * flash

    band = bell((z - 1.2) / 2.35)
    bubbly = step(-0.5, 2, z) * bell((z - 5) / (7 + 9 * rush + 5 * dy))
    veil = bell((z - 11 - 4 * dx - 2 * dy) / (13 + 6 * rush))
    pocket = step(0.18, 0.73, lace - 0.28 * fines)
    tidepool = step(-0.72, 0.34, dy + 0.43 * dx + 0.13 * eddy)
    cord = bell((z - 17 - 7 * dx - 3 * eddy) / (2 + 1.6 * dy))
    white = band * (0.71 + 0.43 * energy + 0.22 * grain) + bubbly * (
        0.34 + 0.60 * energy
    ) * (1 - 0.88 * pocket)
    white += veil * (0.35 + 0.42 * energy) * (1.08 * net + 0.48 * eddy + 0.44 * dy)
    white += (
        cord * tidepool * (0.29 + 0.45 * rush) + lip + 0.22 * step(0.86, 1.5, water)
    )
    white *= np.clip(
        0.76 + 0.52 * eddy + 0.33 * fines + 0.42 * net + 0.34 * glint, 0.12, 1.44
    )
    white += flash * bell((z - 6) / 11) * (0.59 * net + 0.18 + 0.25 * eddy)
    white = hi(0, white)
    blue = (
        water + 0.86 * trail + bell((z - 5) / 19) * (0.35 + 0.21 * energy) + lip * 0.31
    )
    blue *= 1 - 0.57 * pocket * veil
    turquoise = step(0.09, 1.2, 0.16 + 0.21 * dy + blue * 0.74)
    rgb = tint((20, 35, 102), (14, 147, 217), turquoise)
    rgb = tint(rgb, (29, 231, 224), step(0.1, 0.66, white + 0.29 * tidepool))
    rgb = tint(
        rgb, (117, 236, 255), step(0.14, 0.92, flash) * bell((z - 12) / 26) * 0.52
    )
    rgb = tint(rgb, (240, 253, 255), step(0.36, 1.04, white))
    power = np.clip(0.78 * blue + white, 0, 1.17) * offshore
    rgb *= power[..., None]
    marks = pick("  .'.-~=:+ix", 0.03 + 0.56 * blue + 0.23 * lit)
    fluff = pick(foam, 0.07 + white * 0.61 + 0.24 * lit + 0.11 * fines)
    marks = np.where(white > 0.21, fluff, marks)
    marks = np.where((white > 0.87) & (frag < 0.51), pick("oO8@%#*", glint), marks)
    marks = np.where(
        (white < 0.11) & (streak > 0.37) & (blue > 0.48), pick("-=~", frag), marks
    )
    marks = np.where((z < 0) | (power < 0.083), 32, marks)
    spray = (
        step(0, -1, z)
        * step(-3.4 - 10 * energy, -0.6, z)
        * (0.14 + 0.38 * energy)
        * (0.9 + 0.63 * eddy)
    )
    mote = (frag < spray) & (z < 0)
    marks = np.where(mote, pick(".:+*o", grain), marks)
    rgb = np.where(
        mote[..., None],
        tint((37, 141, 187), (231, 255, 253), grain)
        * step(-0.01, 0.09, spray - frag)[..., None],
        rgb,
    )

    film = step(0.05, 1.8, -z) * step(13, 2, -z) * step(0.5, 0.03, rush)
    fleck = film * step(0.80, 1, grain) * step(-0.39, 0.69, dy + 0.35 * eddy)
    film_mask = (fleck > 0.18) & ~mote
    marks = np.where(film_mask, pick(".:o+", lit), marks)
    rgb = np.where(
        film_mask[..., None], tint((61, 127, 158), (167, 236, 255), fleck), rgb
    )

    for start, top, span in ((-0.84, small + 17, 3.02), (5.62, large + 17, 3.13)):
        age = (t - start - emission + 3) % 14 - 3
        live = (age > 0) & (age < life)
        if not np.any(live):
            continue
        a = age[live]
        u = emission[live]
        p = pos[live]
        bx = col[live]
        phase0 = phase[by[live], bx]
        location = u + phase0
        theta = 2 * np.pi * (location + start) / 14
        flow = step(-0.25, 0.22, location / span)
        run = -17 + top * flow * (1 - hi(0, 1 - location / span) ** 1.72)
        head = (
            run
            + bevel[by[live], bx]
            + 2.5 * sin(0.23 * p + 2 * theta)
            + 1.2 * sin(0.59 * p - 4 * theta)
            + 1.6 * coarse[by[live], bx]
        )
        speed = top * 1.72 * (1 - location / span) ** 0.72 / span
        stretch = a / life[live]
        d = head + a * (speed * 0.80 + kicks[live]) * (1 - 0.36 * stretch)
        across = p + a * cross[live]
        x = np.rint(0.607 * across + 0.795 * d + 67).astype(int)
        y = np.rint(
            (-0.795 * across + 0.607 * d - 27 * a * (life[live] - a)) / 1.5 + 79.5
        ).astype(int)
        inside = (x >= 0) & (x < 135) & (y >= 0) & (y < 160)
        x, y = x[inside], y[inside]
        factor = step(0, 0.14, stretch) * step(1, 0.46, stretch)
        spray_color = (
            tint((121, 219, 245), (245, 255, 255), spark[live]) * factor[:, None]
        )
        keep = np.max(spray_color[inside], axis=1) > hi(33, rgb[y, x, 1])
        marks[y[keep], x[keep]] = pick("..:+*o", spark[live][inside][keep])
        rgb[y[keep], x[keep]] = spray_color[inside][keep]
    return page(marks, rgb)


count = 940
pos = rng.uniform(-93, 93, count)
col = np.rint(0.607 * pos + 67).astype(int)
by = np.rint(-0.795 * pos / 1.5 + 79.5).astype(int)
emission = 0.24 + 1.96 * rng.random(count) ** 1.36
life = rng.uniform(0.23, 0.63, count)
kicks = rng.uniform(6, 32, count)
cross = rng.uniform(-11, 11, count)
spark = rng.random(count)


def waves(t):
    t %= SECONDS
    edge, v = drift(t, SWELL)
    chars, rgb = beach(t, edge)
    surf = sea(t, edge, v, FOAM, SWELL)
    wet = surf.letters != 32
    chars[wet] = surf.letters[wet]
    rgb[wet] = surf.rgb[wet]
    return chars, rgb


def font(size):
    for file in (
        "IBMPlexMono-Medium.ttf",
        "DejaVuSansMono.ttf",
        "consola.ttf",
        "Menlo.ttc",
    ):
        try:
            return ImageFont.truetype(file, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def glyphs():
    mono = font(140)
    tile = np.zeros((128, 12, 8), np.uint8)
    for n in range(33, 127):
        plate = Image.new("L", (136, 192))
        ImageDraw.Draw(plate).text(
            (68, 140), chr(n), font=mono, anchor="ms", fill=255, stroke_width=2
        )
        box = plate.getbbox()
        ch = plate.crop(box)
        w = min(87, ch.width)
        h = min(128, ch.height)
        top = max(4, min(141 - h, box[1] - 15))
        if chr(n) in ".,'":
            top = 66
        if chr(n) in "-~+=*":
            top = (144 - h) // 2
        blank = Image.new("L", (96, 144))
        blank.paste(ch.resize((w, h), Image.Resampling.LANCZOS), ((96 - w) // 2, top))
        tile[n] = np.rint(
            255
            * (np.array(blank.resize((8, 12), Image.Resampling.BOX), dtype="f") / 255)
            ** 0.7
        )
    return tile


ATLAS = glyphs()


def print_art(letters, ink):
    assert letters.min() >= 32 and letters.max() <= 126
    cells = ATLAS[letters].astype("uint16")
    pix = (cells[..., None] * ink[:, :, None, None, :] + 127) // 255
    paper = Image.fromarray(
        pix.astype("u1").transpose(0, 2, 1, 3, 4).reshape(1920, 1080, 3)
    )
    light = (cells.mean((2, 3), dtype="f") / 255)[..., None] * ink
    near = gaussian_filter(light, (0.76, 1.14, 0))
    far = gaussian_filter(light**2 / 255, (2.7, 4.05, 0))
    halo = Image.fromarray(
        np.clip(0.42 * near + 1.07 * far, 0, 255).astype("u1")
    ).resize(paper.size, Image.Resampling.BILINEAR)
    return ImageChops.screen(paper, halo)


def render(filename="Waves.mp4"):
    stream = imageio_ffmpeg.write_frames(
        filename,
        (1080, 1920),
        fps=FPS,
        codec="libx264",
        quality=None,
        macro_block_size=1,
        output_params=["-crf", "14", "-preset", "fast", "-movflags", "+faststart"],
    )
    stream.send(None)
    try:
        for frame in range(SECONDS * FPS):
            stream.send(print_art(*waves(frame / FPS)).tobytes())
    finally:
        stream.close()


if __name__ == "__main__":
    render()
