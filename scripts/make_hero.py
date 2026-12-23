"""Build docs/assets/hero.png, the labelled README figure, from committed 033 and 035 figures.

Usage: uv run python scripts/make_hero.py docs/assets/hero.png
"""

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

R = Path("docs/results/033-kept-model-v5")
RECON = R / "ae-l128-vae-beta0.1-pose-l0.03-k48v5-smpl_proc_v5-20261221T220833Z/recon_val.png"
SKELETON = R / "probe-k48v5-on-v3-20261222T044502Z/skeleton_val.png"
FITTED = (
    Path("docs/results")
    / "035-fitted-prior-v5/fitted-prior-035-on-v3-20261223T214623Z/samples_K48v5.png"
)
W, H, LEFT, TOP, GAP, COLS = 192, 256, 430, 44, 4, 4
WHITE, GREY = (255, 255, 255), (205, 205, 205)
ROWS = [
    (
        "1. Input",
        "A computer-made picture of a body in\na pose the model has never seen.",
    ),
    (
        "2. Redraw: works",
        "The model squeezed picture 1 into\n128 numbers, then drew it again.\n"
        "Blurry hands and feet are its\nmain mistake.",
    ),
    (
        "3. Read the pose: works",
        "Orange = the joints read from those\nnumbers. Blue = the true joints.\n"
        "Orange on top of blue is good.\nTypical miss: about 5 cm.",
    ),
    (
        "4. Invent, plain random",
        "No input picture: random numbers in.\nExtra limbs and loose blobs are\n"
        "failures. 1 in 3 passes a simple\noutline check.",
    ),
    (
        "5. Invent, learned random",
        "Same model, but the numbers are drawn\nfrom where real bodies sit.\n"
        "2 in 3 pass. Better, not clean:\nstray limbs remain.",
    ),
]


def tile(sheet: Image.Image, col: int, row: int) -> Image.Image:
    x, y = GAP + col * (W + GAP), 20 + row * (H + GAP)
    return sheet.crop((x, y, x + W, y + H))


def main(out_path: str) -> None:
    recon, skeleton, fitted = (Image.open(p).convert("RGB") for p in (RECON, SKELETON, FITTED))
    big, small = ImageFont.load_default(size=26), ImageFont.load_default(size=19)
    step = H + 8
    out = Image.new("RGB", (LEFT + COLS * (W + GAP), 2 * TOP + 5 * step), (40, 40, 40))
    draw = ImageDraw.Draw(out)
    for y, name, note in [
        (TOP // 2, "Body", "Columns: one body each"),
        (TOP + 3 * step + TOP // 2, "Invented", "Columns: unrelated to the bodies above"),
    ]:
        draw.text((16, y), note, font=small, fill=GREY, anchor="lm")
        for c in range(COLS):
            x = LEFT + c * (W + GAP) + W // 2
            draw.text((x, y), f"{name} {c + 1}", font=small, fill=WHITE, anchor="mm")
    for r, (title, text) in enumerate(ROWS):
        y = TOP + r * step + (TOP if r >= 3 else 0)
        draw.text((16, y + 40), title, font=big, fill=WHITE)
        draw.multiline_text((16, y + 84), text, font=small, fill=GREY, spacing=7)
        # columns 0 and 7 of the 035 sheet: `prior` and `gmm50`
        tiles = [
            [tile(recon, 0, c) for c in range(COLS)],
            [tile(recon, 1, c) for c in range(COLS)],
            [tile(skeleton, 2, c) for c in range(COLS)],
            [tile(fitted, 0, c) for c in range(COLS)],
            [tile(fitted, 7, c) for c in range(COLS)],
        ][r]
        for c, im in enumerate(tiles):
            out.paste(im, (LEFT + c * (W + GAP), y + 4))
    out.save(out_path)


if __name__ == "__main__":
    main(sys.argv[1])
