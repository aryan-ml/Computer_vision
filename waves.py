import argparse
import base64
import fcntl
import mmap
import multiprocessing
import os
import select
import shutil
import struct
import subprocess
import sys
import time
from collections import deque, namedtuple

import numpy as np
from numpy import abs, cos, exp, sin
from numpy import maximum as hi


FPS = 60
TERM_FPS = 24
SECONDS = 14
COLS, ROWS = 135, 160
SWELL = (2, 47)
FOAM = " .:~+oxO08@"


Page = namedtuple("Page", "letters rgb")
rng = np.random.default_rng(218493)
field = rng.uniform(-1, 1, (256, 256)).astype("f")

# Runtime grid state (initialized by configure_grid)
GRID_COLS = COLS
GRID_ROWS = ROWS
ASPECT = 1.5
UNIT = 1.0
CX = 67.0
CY = 79.5
COS_A = 0.607
SIN_A = 0.795
D_CENTER = 0.0
LANDSCAPE = False

Y = X = S = D = None
seed = grain = glint = lit = frag = None
bevel = phase = coarse = None
ripples = dune = sandshine = fringe = bed = None
pos = emission = life = kicks = cross = spark = None
p_bevel = p_phase = p_coarse = None
col = by = None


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


def shore_profile(s):
    bev = (
        3.8 * sin(0.083 * s + 0.6)
        + 2.7 * sin(0.141 * s - 1.7)
        + 2.3 * noise(s / 14, 4.1)
    )
    ph = 0.0049 * s + 0.16 * sin(s * 0.056 + 1.7) + 0.033 * sin(s * 0.3)
    cr = noise(s / 6, 2.3)
    return bev, ph, cr


def configure_grid(cols=COLS, rows=ROWS, landscape=False, aspect=None):
    global GRID_COLS, GRID_ROWS, ASPECT, UNIT, CX, CY, COS_A, SIN_A, D_CENTER, LANDSCAPE
    global Y, X, S, D, seed, grain, glint, lit, frag
    global bevel, phase, coarse
    global ripples, dune, sandshine, fringe, bed
    global pos, emission, life, kicks, cross, spark
    global p_bevel, p_phase, p_coarse, col, by

    cols = max(20, int(cols))
    rows = max(10, int(rows))
    GRID_COLS, GRID_ROWS = cols, rows
    LANDSCAPE = landscape
    CX = (cols - 1) / 2.0
    CY = (rows - 1) / 2.0

    if landscape:
        ASPECT = 2.0 if aspect is None else float(aspect)
        angle = np.deg2rad(16.0)
        COS_A = float(np.cos(angle))
        SIN_A = float(np.sin(angle))
        D_CENTER = 10.0
        UNIT = 108.0 / max(1.0, rows * ASPECT)
    else:
        ASPECT = 1.5 if aspect is None else float(aspect)
        COS_A = 0.607
        SIN_A = 0.795
        D_CENTER = 0.0
        UNIT = 1.0

    grid_rng = np.random.default_rng(218493)
    gy, gx = np.indices((rows, cols), dtype="f")
    X = (gx - CX) * UNIT
    Y = (gy - CY) * ASPECT * UNIT
    S = COS_A * X - SIN_A * Y
    D = SIN_A * X + COS_A * Y + D_CENTER
    seed, grain, glint, lit, frag = grid_rng.random((5, *S.shape), dtype="f")

    bevel, phase, coarse = shore_profile(S)

    ripples = noise(0.064 * S, 0.28 * D + 0.85 * sin(S * 0.093))
    dune = noise(0.046 * S, 0.075 * D) + 0.41 * ripples + 0.2 * noise(S * 0.15, D * 0.58)
    sandshine = 0.39 + 0.42 * grain + 0.18 * dune + 0.13 * lit
    if landscape:
        fringe = np.ones_like(D)
    else:
        fringe = step(80, 31, D + 4 * dune + 7 * grain) * step(114, 80, abs(S))
    bed = pick(" ...'.,.:;+x", 0.08 + 0.65 * glint + 0.13 * dune)

    if landscape:
        s_span = float(max(abs(S).max(), 93.0))
        count = int(np.clip(cols * 8, 600, 2200))
    else:
        s_span = 93.0
        count = 940

    pos = grid_rng.uniform(-s_span, s_span, count).astype("f")
    p_bevel, p_phase, p_coarse = shore_profile(pos)
    col = np.clip(np.rint(COS_A * pos / UNIT + CX).astype(int), 0, cols - 1)
    by = np.clip(
        np.rint((-SIN_A * pos - COS_A * D_CENTER) / (ASPECT * UNIT) + CY).astype(int),
        0,
        rows - 1,
    )
    emission = (0.24 + 1.96 * grid_rng.random(count) ** 1.36).astype("f")
    life = grid_rng.uniform(0.23, 0.63, count).astype("f")
    kicks = grid_rng.uniform(6, 32, count).astype("f")
    cross = grid_rng.uniform(-11, 11, count).astype("f")
    spark = grid_rng.random(count).astype("f")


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
    ray = bell((S + 11 + 13 * sin(0.068 * D + 2 * w)) / (36 if LANDSCAPE else 23))
    if LANDSCAPE:
        offshore = np.ones_like(D)
    else:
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
        phase0 = p_phase[live]
        location = u + phase0
        theta = 2 * np.pi * (location + start) / 14
        flow = step(-0.25, 0.22, location / span)
        run = -17 + top * flow * (1 - hi(0, 1 - location / span) ** 1.72)
        head = (
            run
            + p_bevel[live]
            + 2.5 * sin(0.23 * p + 2 * theta)
            + 1.2 * sin(0.59 * p - 4 * theta)
            + 1.6 * p_coarse[live]
        )
        speed = top * 1.72 * (1 - location / span) ** 0.72 / span
        stretch = a / life[live]
        d = head + a * (speed * 0.80 + kicks[live]) * (1 - 0.36 * stretch)
        across = p + a * cross[live]
        dd = d - D_CENTER
        x = np.rint((COS_A * across + SIN_A * dd) / UNIT + CX).astype(int)
        y = np.rint(
            (-SIN_A * across + COS_A * dd - 27 * a * (life[live] - a))
            / (ASPECT * UNIT)
            + CY
        ).astype(int)
        inside = (x >= 0) & (x < GRID_COLS) & (y >= 0) & (y < GRID_ROWS)
        x, y = x[inside], y[inside]
        factor = step(0, 0.14, stretch) * step(1, 0.46, stretch)
        spray_color = (
            tint((121, 219, 245), (245, 255, 255), spark[live]) * factor[:, None]
        )
        keep = np.max(spray_color[inside], axis=1) > hi(33, rgb[y, x, 1])
        marks[y[keep], x[keep]] = pick("..:+*o", spark[live][inside][keep])
        rgb[y[keep], x[keep]] = spray_color[inside][keep]
    return page(marks, rgb)


def waves(t):
    t %= SECONDS
    edge, v = drift(t, SWELL)
    chars, rgb = beach(t, edge)
    surf = sea(t, edge, v, FOAM, SWELL)
    wet = surf.letters != 32
    chars[wet] = surf.letters[wet]
    rgb[wet] = surf.rgb[wet]
    return chars, rgb


def format_terminal_frame(chars, rgb):
    # Quantize RGB slightly (step of 4) to reduce ANSI escape overhead while preserving gradients.
    q = (rgb >> 2) << 2
    rows_out = []
    append_row = rows_out.append
    q_list = q.tolist()
    c_list = chars.tolist()
    for crow, qrow in zip(c_list, q_list):
        parts = []
        append = parts.append
        last = None
        spaces = 0
        for code, color in zip(crow, qrow):
            if code == 32:
                spaces += 1
                continue
            if spaces:
                append(" " * spaces)
                spaces = 0
            if color != last:
                r, g, b = color
                append(f"\x1b[38;2;{r};{g};{b}m")
                last = color
            append(chr(code))
        if spaces:
            append(" " * spaces)
        append_row("".join(parts))
    return "\x1b[?2026h\x1b[H" + "\x1b[0;40m\r\n".join(rows_out) + "\x1b[?2026l"


def _quit_key_pressed(fd):
    if fd is None:
        return False
    while True:
        ready, _, _ = select.select([fd], [], [], 0)
        if not ready:
            return False
        ch = os.read(fd, 1)
        if not ch or ch in (b"q", b"Q", b"\x03", b"\x1b"):
            return True


def render_terminal(fps=TERM_FPS, speed=1.0, max_frames=None):
    is_tty = sys.stdin.isatty()
    fd = sys.stdin.fileno() if is_tty else None
    old_attrs = None
    termios = None
    tty = None
    if is_tty:
        import termios as _termios
        import tty as _tty

        termios = _termios
        tty = _tty
        old_attrs = termios.tcgetattr(fd)
        tty.setcbreak(fd)

    cols, rows = shutil.get_terminal_size((120, 36))
    configure_grid(cols, rows, landscape=True)

    out = sys.stdout
    # Alternate screen, hide cursor, disable auto-wrap, black background, clear once.
    out.write("\x1b[?1049h\x1b[?25l\x1b[?7l\x1b[40m\x1b[2J\x1b[H")
    out.flush()

    frame_dt = 1.0 / max(1.0, float(fps))
    t0 = time.monotonic()
    frames = 0
    try:
        while True:
            loop_start = time.monotonic()
            size = shutil.get_terminal_size((cols, rows))
            if (size.columns, size.lines) != (cols, rows):
                cols, rows = size.columns, size.lines
                configure_grid(cols, rows, landscape=True)
                out.write("\x1b[40m\x1b[2J\x1b[H")

            t = (loop_start - t0) * speed
            chars, rgb = waves(t)
            out.write("\x1b[40m" + format_terminal_frame(chars, rgb))
            out.flush()

            frames += 1
            if max_frames is not None and frames >= max_frames:
                break
            if _quit_key_pressed(fd):
                break

            sleep_for = frame_dt - (time.monotonic() - loop_start)
            if sleep_for > 0:
                if fd is not None:
                    ready, _, _ = select.select([fd], [], [], sleep_for)
                    if ready and _quit_key_pressed(fd):
                        break
                else:
                    time.sleep(sleep_for)
    except KeyboardInterrupt:
        pass
    finally:
        out.write("\x1b[?2026l\x1b[0m\x1b[?7h\x1b[?25h\x1b[?1049l")
        out.flush()
        if old_attrs is not None and termios is not None:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)


def find_mono_font():
    candidates = [
        "IBMPlexMono-Medium.ttf",
        os.path.expanduser("~/.fonts/JetBrainsMono-Regular.ttf"),
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "DejaVuSansMono.ttf",
        "consola.ttf",
        "Menlo.ttc",
    ]
    for path in candidates:
        if os.path.isabs(path) and os.path.isfile(path):
            return path
    for family in ("IBM Plex Mono:medium", "JetBrains Mono", "DejaVu Sans Mono"):
        try:
            res = subprocess.run(
                ["fc-match", "-f", "%{file}", family],
                capture_output=True,
                text=True,
                timeout=2,
            )
            found = res.stdout.strip()
            if res.returncode == 0 and found and os.path.isfile(found):
                return found
        except (OSError, subprocess.SubprocessError):
            continue
    return None


def font(size):
    from PIL import ImageFont

    candidates = []
    best = find_mono_font()
    if best:
        candidates.append(best)
    candidates.extend(
        ("IBMPlexMono-Medium.ttf", "DejaVuSansMono.ttf", "consola.ttf", "Menlo.ttc")
    )
    for file in candidates:
        try:
            return ImageFont.truetype(file, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def glyphs(cell_w=8, cell_h=12):
    from PIL import Image, ImageDraw

    mono = font(140)
    tile = np.zeros((128, cell_h, cell_w), np.uint8)
    for n in range(33, 127):
        plate = Image.new("L", (136, 192))
        ImageDraw.Draw(plate).text(
            (68, 140), chr(n), font=mono, anchor="ms", fill=255, stroke_width=2
        )
        box = plate.getbbox()
        if not box:
            continue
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
            * (np.array(blank.resize((cell_w, cell_h), Image.Resampling.BOX), dtype="f") / 255)
            ** 0.7
        )
    return tile


def print_art(letters, ink, atlas, cell_w=8, cell_h=12, atlas_mean=None):
    from PIL import Image, ImageChops
    from scipy.ndimage import gaussian_filter

    rows, cols = letters.shape
    height, width = rows * cell_h, cols * cell_w
    cells = atlas[letters].astype("uint16")
    pix = (cells[..., None] * ink[:, :, None, None, :] + 127) // 255
    paper = Image.fromarray(
        pix.astype("u1").transpose(0, 2, 1, 3, 4).reshape(height, width, 3)
    )
    if atlas_mean is None:
        light = (cells.mean((2, 3), dtype="f") / 255)[..., None] * ink
    else:
        light = atlas_mean[letters][..., None] * ink
    near = gaussian_filter(light, (0.76, 1.14, 0))
    far = gaussian_filter(light**2 / 255, (2.7, 4.05, 0))
    halo = Image.fromarray(
        np.clip(0.42 * near + 1.07 * far, 0, 255).astype("u1")
    ).resize(paper.size, Image.Resampling.BILINEAR)
    return ImageChops.screen(paper, halo)


def is_kitty_terminal():
    term = os.environ.get("TERM", "").lower()
    return bool(os.environ.get("KITTY_WINDOW_ID")) or "kitty" in term


def get_terminal_window():
    """Return (cols, rows, xpixel, ypixel) for stdout terminal."""
    size = shutil.get_terminal_size((120, 36))
    cols, rows = size.columns, size.lines
    xpix = ypix = 0
    if sys.stdout.isatty():
        try:
            import termios

            packed = fcntl.ioctl(
                sys.stdout.fileno(), termios.TIOCGWINSZ, b"\x00" * 8
            )
            r, c, x, y = struct.unpack("HHHH", packed)
            if c > 0 and r > 0:
                cols, rows = c, r
            xpix, ypix = x, y
        except OSError:
            pass
    return cols, rows, xpix, ypix


def kitty_grid_for_terminal(xpix, ypix, res="4k"):
    """Pick (grid_cols, grid_rows, cell_w, cell_h) for crisp landscape output."""
    if res == "1080p":
        cell_w, cell_h = 8, 12
        max_w, max_h = 1920, 1080
    elif res == "1440p":
        cell_w, cell_h = 12, 18
        max_w, max_h = 2560, 1440
    else:
        # True 4K UHD (240x90 @ 16x24 = 3840x2160 on 16:9).
        cell_w, cell_h = 16, 24
        max_w, max_h = 3840, 2160

    if xpix > 0 and ypix > 0:
        ar = xpix / ypix
        # Snap standard widescreen windows (16:9 / 16:10 with titlebar) to exact 16:9
        # so the cached 4K loop is reused across maximized/resized windows.
        if 1.55 <= ar <= 1.95:
            grid_cols = max_w // cell_w
            grid_rows = max_h // cell_h
            return grid_cols, grid_rows, cell_w, cell_h
        # Fit within (max_w, max_h) while matching unusual aspect ratios (e.g. ultrawide).
        w = max_w
        h = w / ar
        if h > max_h:
            h = max_h
            w = h * ar
        grid_cols = max(120, int(round(w / cell_w)))
        grid_rows = max(45, int(round(h / cell_h)))
        # H.264 yuv420p requires even pixel dimensions.
        if (grid_cols * cell_w) % 2:
            grid_cols += 1
        if (grid_rows * cell_h) % 2:
            grid_rows += 1
    else:
        grid_cols = max_w // cell_w
        grid_rows = max_h // cell_h
    return grid_cols, grid_rows, cell_w, cell_h


class _KittyInputReader:
    """Separates Kitty graphics APC replies (ESC _ G ... ESC \\) from quit keys."""

    def __init__(self, fd):
        self.fd = fd
        self.buf = bytearray()
        self.acks = 0
        self.errors = []
        self.quit = False
        self.esc_time = None

    def _consume(self):
        buf = self.buf
        while buf:
            if buf[0] == 0x1B:
                if len(buf) == 1:
                    # Wait briefly in case an APC reply starts next.
                    if self.esc_time is None:
                        self.esc_time = time.monotonic()
                    return
                self.esc_time = None
                if buf[1:3] == b"_G":
                    end_st = buf.find(b"\x1b\\", 3)
                    end_bel = buf.find(b"\x07", 3)
                    if end_st == -1 and end_bel == -1:
                        return
                    if end_st != -1 and (end_bel == -1 or end_st < end_bel):
                        payload = bytes(buf[3:end_st])
                        del buf[: end_st + 2]
                    else:
                        payload = bytes(buf[3:end_bel])
                        del buf[: end_bel + 1]
                    if b";OK" in payload:
                        self.acks += 1
                    else:
                        self.errors.append(payload.decode("utf-8", "replace"))
                        self.acks += 1
                    continue
                if buf[1:2] in (b"[", b"O", b"_", b"P"):
                    # Drop generic escape sequence up to final byte.
                    end = -1
                    for idx in range(2, len(buf)):
                        b = buf[idx]
                        if buf[1] == ord("[") and 0x40 <= b <= 0x7E:
                            end = idx + 1
                            break
                        if buf[1] in (ord("_"), ord("P")) and b == 0x5C and buf[idx - 1] == 0x1B:
                            end = idx + 1
                            break
                        if buf[1] == ord("O") and idx >= 2:
                            end = idx + 1
                            break
                    if end == -1:
                        return
                    del buf[:end]
                    continue
                # Standalone Escape key or unknown escape -> quit.
                self.quit = True
                del buf[:1]
                return

            ch = buf[0]
            del buf[:1]
            if ch in (ord("q"), ord("Q"), 0x03):
                self.quit = True
                return

    def poll(self, timeout=0.0):
        if self.fd is None:
            if timeout > 0:
                time.sleep(timeout)
            return
        deadline = time.monotonic() + timeout
        while True:
            wait = max(0.0, deadline - time.monotonic())
            ready, _, _ = select.select([self.fd], [], [], wait)
            if not ready:
                if (
                    self.buf == b"\x1b"
                    and self.esc_time is not None
                    and time.monotonic() - self.esc_time >= 0.05
                ):
                    self.quit = True
                    self.buf.clear()
                    self.esc_time = None
                return
            data = os.read(self.fd, 4096)
            if not data:
                self.quit = True
                return
            self.buf.extend(data)
            self._consume()
            if self.quit or timeout == 0.0:
                return
            # Return right away when we just want non-blocking drain.
            if not select.select([self.fd], [], [], 0)[0]:
                return

    def wait_for_ack(self, target_acks, timeout=0.5):
        deadline = time.monotonic() + timeout
        while self.acks < target_acks and not self.quit:
            rem = deadline - time.monotonic()
            if rem <= 0:
                break
            self.poll(rem)


# Worker state shared via fork in render_kitty
_KITTY_ATLAS = None
_KITTY_ATLAS_MEAN = None
_KITTY_CELL_W = 16
_KITTY_CELL_H = 24


def _kitty_render_worker(job):
    slot_path, t = job
    img = print_art(
        *waves(t),
        _KITTY_ATLAS,
        cell_w=_KITTY_CELL_W,
        cell_h=_KITTY_CELL_H,
        atlas_mean=_KITTY_ATLAS_MEAN,
    )
    raw = img.tobytes()
    with open(slot_path, "wb") as f:
        f.write(raw)
    return slot_path


def render_kitty(fps=TERM_FPS, speed=1.0, res="4k", workers=None, max_frames=None):
    global _KITTY_ATLAS, _KITTY_ATLAS_MEAN, _KITTY_CELL_W, _KITTY_CELL_H

    cols, rows, xpix, ypix = get_terminal_window()
    grid_cols, grid_rows, cell_w, cell_h = kitty_grid_for_terminal(xpix, ypix, res=res)
    width = grid_cols * cell_w
    height = grid_rows * cell_h

    configure_grid(grid_cols, grid_rows, landscape=True, aspect=cell_h / cell_w)
    atlas = glyphs(cell_w=cell_w, cell_h=cell_h)
    atlas_mean = atlas.mean((1, 2), dtype="f") / 255.0

    _KITTY_ATLAS = atlas
    _KITTY_ATLAS_MEAN = atlas_mean
    _KITTY_CELL_W = cell_w
    _KITTY_CELL_H = cell_h

    cpu = os.cpu_count() or 4
    if workers is None:
        workers = min(6, max(2, cpu - 2))
    workers = max(1, int(workers))

    shm_dir = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else None
    pid = os.getpid()
    num_slots = workers + 2
    slot_paths = [
        os.path.join(shm_dir or "/tmp", f"waves-kitty-{pid}-{idx}.rgb")
        for idx in range(num_slots)
    ]
    slot_b64 = [
        base64.standard_b64encode(p.encode("utf-8")).decode("ascii")
        for p in slot_paths
    ]

    is_tty = sys.stdin.isatty()
    fd = sys.stdin.fileno() if is_tty else None
    old_attrs = None
    termios = None
    if is_tty:
        import termios as _termios
        import tty as _tty

        termios = _termios
        old_attrs = termios.tcgetattr(fd)
        _tty.setcbreak(fd)

    reader = _KittyInputReader(fd)
    out = sys.stdout
    out.write("\x1b[?1049h\x1b[?25l\x1b[?7l\x1b[40m\x1b[2J\x1b[H")
    out.flush()

    pool = None
    if workers > 1:
        ctx = multiprocessing.get_context("fork")
        pool = ctx.Pool(processes=workers)

    frame_dt = 1.0 / max(1.0, float(fps))
    free_slots = deque(range(num_slots))
    in_flight = deque()
    displayed_slot = None
    next_seq = 0
    sent_frames = 0
    displayed_frames = 0
    last_show = 0.0

    def submit_next():
        nonlocal next_seq
        if not free_slots:
            return
        if max_frames is not None and next_seq >= max_frames:
            return
        slot = free_slots.popleft()
        t = (next_seq * frame_dt) * speed
        next_seq += 1
        job = (slot_paths[slot], t)
        if pool is not None:
            in_flight.append((slot, pool.apply_async(_kitty_render_worker, (job,))))
        else:
            in_flight.append((slot, _kitty_render_worker(job)))

    try:
        # Prime pipeline immediately so all CPU cores start working together.
        for _ in range(min(workers + 1, num_slots)):
            submit_next()

        while in_flight:
            slot, handle = in_flight.popleft()
            if pool is not None:
                while not handle.ready():
                    reader.poll(0.004)
                    if reader.quit:
                        break
                if reader.quit:
                    break
                handle.get()

            # Pace smoothly to target FPS while checking quit keys.
            if last_show > 0:
                while True:
                    wait = frame_dt - (time.monotonic() - last_show)
                    if wait <= 0:
                        break
                    reader.poll(min(wait, 0.01))
                    if reader.quit:
                        break
                if reader.quit:
                    break

            cols, rows, _, _ = get_terminal_window()
            # Keep filling the pipeline while Kitty uploads the current frame.
            submit_next()

            # Transmit & display in-place (image id=1, placement id=1) filling exact window.
            out.write(
                f"\x1b[H\x1b_Ga=T,t=f,f=24,s={width},v={height},i=1,p=1,C=1,"
                f"c={cols},r={rows};{slot_b64[slot]}\x1b\\"
            )
            out.flush()
            last_show = time.monotonic()
            sent_frames += 1

            # Wait for Kitty OK reply before recycling previous slot (prevents tearing & /dev/shm buildup).
            if is_tty:
                reader.wait_for_ack(sent_frames, timeout=0.5)
            if displayed_slot is not None:
                free_slots.append(displayed_slot)
            displayed_slot = slot
            displayed_frames += 1

            if max_frames is not None and displayed_frames >= max_frames:
                break
            if reader.quit:
                break
            # Keep the pipeline full.
            while len(in_flight) < workers + 1 and free_slots:
                if max_frames is not None and next_seq >= max_frames:
                    break
                submit_next()
    except KeyboardInterrupt:
        pass
    finally:
        if pool is not None:
            pool.terminate()
            pool.join()
        out.write("\x1b_Ga=d,d=a,q=2\x1b\\\x1b[0m\x1b[?7h\x1b[?25h\x1b[?1049l")
        out.flush()
        if old_attrs is not None and termios is not None:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)
        for p in slot_paths:
            try:
                os.unlink(p)
            except OSError:
                pass


def _kitty_render_bytes_worker(t):
    img = print_art(
        *waves(t),
        _KITTY_ATLAS,
        cell_w=_KITTY_CELL_W,
        cell_h=_KITTY_CELL_H,
        atlas_mean=_KITTY_ATLAS_MEAN,
    )
    return img.tobytes()


def kitty_cache_path(res, width, height, fps):
    cache_root = os.path.join(
        os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")), "waves"
    )
    fps_tag = int(round(fps))
    return os.path.join(cache_root, f"waves_{res}_{width}x{height}_{fps_tag}fps.mp4")


def build_kitty_cache(
    cache_path, grid_cols, grid_rows, cell_w, cell_h, fps=TERM_FPS, workers=None
):
    """Pre-render the exact 14-second seamless loop once into an MP4 cache."""
    global _KITTY_ATLAS, _KITTY_ATLAS_MEAN, _KITTY_CELL_W, _KITTY_CELL_H
    import imageio_ffmpeg

    width = grid_cols * cell_w
    height = grid_rows * cell_h
    fps_int = max(1, int(round(fps)))
    total_frames = SECONDS * fps_int

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    tmp_path = cache_path + f".{os.getpid()}.tmp.mp4"

    configure_grid(grid_cols, grid_rows, landscape=True, aspect=cell_h / cell_w)
    atlas = glyphs(cell_w=cell_w, cell_h=cell_h)
    atlas_mean = atlas.mean((1, 2), dtype="f") / 255.0
    _KITTY_ATLAS = atlas
    _KITTY_ATLAS_MEAN = atlas_mean
    _KITTY_CELL_W = cell_w
    _KITTY_CELL_H = cell_h

    cpu = os.cpu_count() or 4
    if workers is None:
        workers = min(6, max(2, cpu - 2))
    workers = max(1, int(workers))

    sys.stderr.write(
        f"Building one-time {width}x{height} {fps_int}fps seamless loop cache "
        f"({total_frames} frames, {workers} workers)...\n"
    )
    sys.stderr.flush()

    times = [i / fps_int for i in range(total_frames)]
    t0 = time.monotonic()

    # Fork workers BEFORE opening ffmpeg's stdin pipe so workers never inherit
    # an extra write-end FD that would block EOF during stream.close().
    pool = None
    if workers > 1:
        ctx = multiprocessing.get_context("fork")
        pool = ctx.Pool(processes=workers)

    stream = imageio_ffmpeg.write_frames(
        tmp_path,
        (width, height),
        fps=fps_int,
        codec="libx264",
        quality=None,
        pix_fmt_out="yuv420p",
        macro_block_size=1,
        output_params=["-crf", "12", "-preset", "fast", "-movflags", "+faststart"],
    )
    stream.send(None)

    completed = False
    try:
        if pool is not None:
            results = pool.imap(_kitty_render_bytes_worker, times, chunksize=1)
        else:
            results = (_kitty_render_bytes_worker(t) for t in times)

        for idx, raw in enumerate(results, 1):
            stream.send(raw)
            if idx == 1 or idx % 8 == 0 or idx == total_frames:
                elapsed = time.monotonic() - t0
                rate = idx / max(1e-6, elapsed)
                eta = (total_frames - idx) / max(1e-6, rate)
                pct = 100.0 * idx / total_frames
                sys.stderr.write(
                    f"\r  {pct:5.1f}% ({idx}/{total_frames}) | {rate:4.1f} fps | ETA {eta:4.1f}s   "
                )
                sys.stderr.flush()
        if pool is not None:
            pool.close()
            pool.join()
            pool = None
        stream.close()
        os.replace(tmp_path, cache_path)
        completed = True
        size_mb = os.path.getsize(cache_path) / (1024 * 1024)
        sys.stderr.write(
            f"\nSaved loop cache: {cache_path} ({size_mb:.1f} MB) in {time.monotonic()-t0:.1f}s\n"
        )
        sys.stderr.flush()
    finally:
        if pool is not None:
            pool.terminate()
            pool.join()
        if not completed:
            try:
                stream.close()
            except Exception:
                pass
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _read_exact_with_quit(pipe, mv, reader):
    """Read `len(mv)` bytes directly into preallocated memoryview while checking quit keys."""
    pos = 0
    total = len(mv)
    chunk_size = 4 * 1024 * 1024
    while pos < total:
        end = min(total, pos + chunk_size)
        n = pipe.readinto(mv[pos:end])
        if not n:
            return False
        pos += n
        reader.poll(0.0)
        if reader.quit:
            return False
    return True


def render_kitty_cached(
    fps=TERM_FPS, speed=1.0, res="4k", workers=None, rebuild=False, max_frames=None
):
    """Play a pre-rendered seamless 14s loop in Kitty at near-zero CPU."""
    import imageio_ffmpeg

    cols, rows, xpix, ypix = get_terminal_window()
    grid_cols, grid_rows, cell_w, cell_h = kitty_grid_for_terminal(xpix, ypix, res=res)
    width = grid_cols * cell_w
    height = grid_rows * cell_h
    fps_int = max(1, int(round(fps)))

    cache_path = kitty_cache_path(res, width, height, fps_int)
    if rebuild or not os.path.isfile(cache_path) or os.path.getsize(cache_path) == 0:
        build_kitty_cache(
            cache_path, grid_cols, grid_rows, cell_w, cell_h, fps=fps_int, workers=workers
        )

    frame_bytes = width * height * 3
    shm_dir = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else "/tmp"
    pid = os.getpid()
    slot_paths = [
        os.path.join(shm_dir, f"waves-kitty-{pid}-{idx}.rgb") for idx in range(2)
    ]
    slot_b64 = [
        base64.standard_b64encode(p.encode("utf-8")).decode("ascii")
        for p in slot_paths
    ]
    slot_fds = []
    slot_mmaps = []
    slot_mvs = []
    for p in slot_paths:
        sfd = os.open(p, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
        os.ftruncate(sfd, frame_bytes)
        mm = mmap.mmap(sfd, frame_bytes)
        slot_fds.append(sfd)
        slot_mmaps.append(mm)
        slot_mvs.append(memoryview(mm))

    is_tty = sys.stdin.isatty()
    fd = sys.stdin.fileno() if is_tty else None
    old_attrs = None
    termios = None
    if is_tty:
        import termios as _termios
        import tty as _tty

        termios = _termios
        old_attrs = termios.tcgetattr(fd)
        _tty.setcbreak(fd)

    reader = _KittyInputReader(fd)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    proc = subprocess.Popen(
        [
            ffmpeg_exe,
            "-v",
            "quiet",
            "-threads",
            "4",
            "-stream_loop",
            "-1",
            "-i",
            cache_path,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )

    out = sys.stdout
    out.write("\x1b[?1049h\x1b[?25l\x1b[?7l\x1b[40m\x1b[2J\x1b[H")
    out.flush()

    frame_dt = 1.0 / max(1.0, float(fps_int) * max(0.05, float(speed)))
    slot = 0
    sent_frames = 0
    last_show = 0.0
    try:
        while True:
            ok = _read_exact_with_quit(proc.stdout, slot_mvs[slot], reader)
            if not ok or reader.quit:
                break

            if last_show > 0:
                while True:
                    wait = frame_dt - (time.monotonic() - last_show)
                    if wait <= 0:
                        break
                    reader.poll(min(wait, 0.01))
                    if reader.quit:
                        break
                if reader.quit:
                    break

            cols, rows, _, _ = get_terminal_window()
            out.write(
                f"\x1b[H\x1b_Ga=T,t=f,f=24,s={width},v={height},i=1,p=1,C=1,"
                f"c={cols},r={rows};{slot_b64[slot]}\x1b\\"
            )
            out.flush()
            last_show = time.monotonic()
            sent_frames += 1

            if is_tty:
                reader.wait_for_ack(sent_frames, timeout=0.5)
            slot ^= 1

            if max_frames is not None and sent_frames >= max_frames:
                break
            if reader.quit:
                break
    except KeyboardInterrupt:
        pass
    finally:
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except Exception:
                pass
        try:
            proc.terminate()
            proc.wait(timeout=1)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=1)
            except Exception:
                pass
        out.write("\x1b_Ga=d,d=a,q=2\x1b\\\x1b[0m\x1b[?7h\x1b[?25h\x1b[?1049l")
        out.flush()
        if old_attrs is not None and termios is not None:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)
        for mv in slot_mvs:
            try:
                mv.release()
            except Exception:
                pass
        for mm in slot_mmaps:
            try:
                mm.close()
            except Exception:
                pass
        for sfd in slot_fds:
            try:
                os.close(sfd)
            except OSError:
                pass
        for p in slot_paths:
            try:
                os.unlink(p)
            except OSError:
                pass


def render(filename="Waves.mp4"):
    import imageio_ffmpeg

    configure_grid(COLS, ROWS, landscape=False)
    atlas = glyphs()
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
            stream.send(print_art(*waves(frame / FPS), atlas).tobytes())
    finally:
        stream.close()


def main():
    parser = argparse.ArgumentParser(
        description="Animated ASCII waves (4K Kitty graphics loop by default in Kitty)."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--kitty",
        action="store_true",
        help="Force 4K Kitty graphics protocol mode (default in Kitty).",
    )
    mode.add_argument(
        "--ansi",
        action="store_true",
        help="Force plain truecolor ANSI terminal mode.",
    )
    mode.add_argument(
        "--video",
        action="store_true",
        help="Render portrait Waves.mp4 instead of running in the terminal.",
    )
    parser.add_argument(
        "--res",
        choices=("4k", "1440p", "1080p"),
        default="4k",
        help="Render resolution for Kitty mode (default: 4k).",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Render Kitty frames live instead of using the low-CPU cached loop.",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild the cached seamless loop video before playing.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Parallel render worker processes for Kitty mode (default: auto).",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=TERM_FPS,
        help=f"Target FPS for terminal animation (default: {TERM_FPS}).",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Animation speed multiplier (default: 1.0).",
    )
    args = parser.parse_args()
    if args.video:
        render()
    elif args.kitty or (not args.ansi and is_kitty_terminal()):
        if args.live:
            render_kitty(
                fps=args.fps, speed=args.speed, res=args.res, workers=args.workers
            )
        else:
            render_kitty_cached(
                fps=args.fps,
                speed=args.speed,
                res=args.res,
                workers=args.workers,
                rebuild=args.rebuild,
            )
    else:
        render_terminal(fps=args.fps, speed=args.speed)


if __name__ == "__main__":
    main()
