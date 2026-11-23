"""Render the app icon (table grid + check mark, same mark as the UI header) to assets/icon.ico."""

import os

from PIL import Image, ImageDraw

S = 1024  # draw large, downsample for clean edges
TEAL, INK = (15, 118, 110, 255), (16, 48, 44, 255)


def draw() -> Image.Image:
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    u = S / 24  # same 24-unit grid as the header SVG
    d.rounded_rectangle([1.5 * u, 1.5 * u, 22.5 * u, 22.5 * u], radius=4 * u, fill=TEAL)
    w = int(1.6 * u)
    d.line([5 * u, 8.5 * u, 19 * u, 8.5 * u], fill=INK, width=w)
    d.line([5 * u, 13 * u, 19 * u, 13 * u], fill=INK, width=w)
    d.line([10 * u, 5 * u, 10 * u, 19 * u], fill=INK, width=w)
    d.line([(13.2 * u, 16.4 * u), (15.1 * u, 18.3 * u), (18.8 * u, 14.2 * u)], fill=INK, width=int(2 * u), joint="curve")
    return im


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(__file__), "..", "assets", "icon.ico")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    big = draw()
    big.resize((256, 256), Image.LANCZOS).save(out, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    big.resize((256, 256), Image.LANCZOS).save(out.replace(".ico", ".png"))
    print("wrote", os.path.abspath(out))
