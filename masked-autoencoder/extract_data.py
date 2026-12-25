"""Pull the numbers and pixels for this page out of a chizkidd/masked-autoencoder checkout.

Usage: python3 extract_data.py /path/to/masked-autoencoder > data.json      (needs numpy and pillow)
results/recon_epoch0200.png is an unscaled grid (8 images of 32x32, 2 px gaps; rows: original, masked input, reconstruction),
so the original pixels, the mask the model was given and its output can all be read back exactly as saved (8 bits per colour).
"""
import base64, csv, json, os, sys

import numpy as np
from PIL import Image


def main(d):
    grid = np.asarray(Image.open(os.path.join(d, "results/recon_epoch0200.png")).convert("RGB"))
    cell = lambda r, c: grid[2 + 34 * r:34 + 34 * r, 2 + 34 * c:34 + 34 * c]
    patches = lambda x: x.reshape(8, 4, 8, 4, 3).transpose(0, 2, 1, 3, 4).reshape(64, 48).astype(int)
    masks = []
    for c in range(8):
        o, m, k = (patches(cell(r, c)) for r in range(3))
        visible = np.abs(o - m).max(1) == 0
        assert visible.sum() == 16 and (o[visible] == k[visible]).all(), f"image {c}: unexpected grid layout"
        masks.append("".join("0" if v else "1" for v in visible))
    b64 = lambda r: base64.b64encode(np.stack([cell(r, c) for c in range(8)]).tobytes()).decode()

    def curve(name):
        rows, hours, out = list(csv.DictReader(open(os.path.join(d, "results", name + ".csv"), encoding="utf-8"))), 0.0, []
        for r in rows:
            hours += float(r["seconds"] or 0) / 3600
            if r["val_metric"]:
                out.append([int(r["epoch"]), round(hours, 4), round(float(r["val_metric"]), 5)])
        return {"hours": round(hours, 4), "val": out, "train_loss": [[int(r["epoch"]), round(float(r["loss"]), 4)] for r in rows if r["loss"]]}

    out = {"source": "chizkidd/masked-autoencoder results/, ViT-B on CIFAR-10, one Modal L4 per run, one seed each",
           "images": b64(0), "recon": b64(2), "masks": masks}
    out.update({n: curve(n) for n in ("pretrain", "finetune", "linprobe", "scratch")})
    for n in ("finetune", "linprobe", "scratch"):
        del out[n]["train_loss"]
    json.dump(out, sys.stdout, separators=(",", ":"))
    sys.stdout.write("\n")


if __name__ == "__main__":
    main(sys.argv[1])
