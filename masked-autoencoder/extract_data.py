"""Pull the numbers and pixels for this page out of a chizkidd/masked-autoencoder checkout.

Usage: python3 extract_data.py /path/to/masked-autoencoder /path/to/mask-ratio-pictures > data.json      (needs numpy and pillow)
results/recon_epoch0200.png is an unscaled grid (8 images of 32x32, 2 px gaps; rows: original, masked input, reconstruction),
so the original pixels, the mask the model was given and its output can all be read back exactly as saved (8 bits per colour).
The second folder holds recon_mask10.png to recon_mask90.png, the same grid from `train.py --mode visualize` at nine ratios.
Their masks are nested, so one digit per patch says when it is first hidden (1 = from 10% up, 0 = never), and only hidden patches are stored.
"""
import base64, csv, json, os, sys

import numpy as np
from PIL import Image


def read_grid(path, keep):
    """The 3 rows of 8 images, and which patches are hidden in each image."""
    grid = np.asarray(Image.open(path).convert("RGB"))
    assert grid.shape == (104, 274, 3), f"{path}: unexpected size"
    rows = np.stack([[grid[2 + 34 * r:34 + 34 * r, 2 + 34 * c:34 + 34 * c] for c in range(8)] for r in range(3)])
    o, m, k = (np.stack([patches(x) for x in row]) for row in rows)
    hidden = (o != m).any(2)
    assert (~hidden).sum(1).tolist() == [keep] * 8 and (o == k)[~hidden].all(), f"{path}: unexpected grid layout"
    return rows, hidden


def patches(x):
    return x.reshape(8, 4, 8, 4, 3).transpose(0, 2, 1, 3, 4).reshape(64, 48)


def main(d, ratio_dir):
    rows, hidden = read_grid(os.path.join(d, "results/recon_epoch0200.png"), 16)
    masks = ["".join("1" if v else "0" for v in h) for h in hidden]
    b64 = lambda a: base64.b64encode(a.tobytes()).decode()

    level, before, fills = np.zeros((8, 64), int), np.zeros((8, 64), bool), []
    for k in range(1, 10):
        r, h = read_grid(os.path.join(ratio_dir, f"recon_mask{10 * k}.png"), 64 * (10 - k) // 10)
        assert (r[0] == rows[0]).all(), f"{10 * k}%: not the same 8 images"
        assert (h | ~before).all(), f"{10 * k}%: masks are not nested"
        level[h & ~before] = k
        before = h
        fills += [patches(r[2, i])[h[i]] for i in range(8)]

    def curve(name):
        rows, hours, out = list(csv.DictReader(open(os.path.join(d, "results", name + ".csv"), encoding="utf-8"))), 0.0, []
        for r in rows:
            hours += float(r["seconds"] or 0) / 3600
            if r["val_metric"]:
                out.append([int(r["epoch"]), round(hours, 4), round(float(r["val_metric"]), 5)])
        return {"hours": round(hours, 4), "val": out, "train_loss": [[int(r["epoch"]), round(float(r["loss"]), 4)] for r in rows if r["loss"]]}

    out = {"source": "chizkidd/masked-autoencoder results/, ViT-B on CIFAR-10, one Modal L4 per run, one seed each",
           "images": b64(rows[0]), "recon": b64(rows[2]), "masks": masks,
           "ratios": {"level": ["".join(map(str, v)) for v in level], "fill": b64(np.concatenate(fills))}}
    out.update({n: curve(n) for n in ("pretrain", "finetune", "linprobe", "scratch")})
    for n in ("finetune", "linprobe", "scratch"):
        del out[n]["train_loss"]
    json.dump(out, sys.stdout, separators=(",", ":"))
    sys.stdout.write("\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
