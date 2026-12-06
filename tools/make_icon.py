"""Build assets/icon.ico from assets/icon.png (rendered from assets/icon.svg: PDF page -> table -> Excel badge).
16 and 24 px get a simplified frame (a table with a green header): the page, the 'PDF' text and the badge blur there."""

import os

from PIL import Image, ImageDraw

TEAL, GREEN, WHITE = (15, 118, 110, 255), (22, 163, 74, 255), (255, 255, 255, 255)
SIZES = [16, 24, 32, 48, 64, 128, 256]


def small(n: int) -> Image.Image:
    s = 16  # draw at 16x, downsample
    im = Image.new("RGBA", (n * s, n * s), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    u = n * s / 16
    d.rounded_rectangle([0, 0, 16 * u - 1, 16 * u - 1], radius=3.5 * u, fill=TEAL)
    d.rectangle([3 * u, 3.5 * u, 13 * u, 12.5 * u], fill=WHITE)
    d.rectangle([3 * u, 3.5 * u, 13 * u, 6 * u], fill=GREEN)
    for y in (9.2,):
        d.line([3 * u, y * u, 13 * u, y * u], fill=GREEN, width=int(u))
    for x in (6.4, 9.7):
        d.line([x * u, 3.5 * u, x * u, 12.5 * u], fill=GREEN, width=int(u))
    return im.resize((n, n), Image.LANCZOS)


if __name__ == "__main__":
    here = os.path.join(os.path.dirname(__file__), "..", "assets")
    big = Image.open(os.path.join(here, "icon.png")).convert("RGBA")
    frames = [small(n) if n <= 24 else big.resize((n, n), Image.LANCZOS) for n in SIZES]
    out = os.path.join(here, "icon.ico")
    frames[-1].save(out, format="ICO", sizes=[(n, n) for n in SIZES], append_images=frames[:-1])
    got = sorted(Image.open(out).info.get("sizes", set()))
    assert got == [(n, n) for n in SIZES], got
    ico = Image.open(out); ico.size = (16, 16); ico.load()
    assert ico.getpixel((8, 4))[:3] == GREEN[:3] or ico.getpixel((8, 4))[1] > 120, "16 px frame is the simplified one"
    print("wrote", os.path.abspath(out), got)
