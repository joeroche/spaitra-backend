import base64
import io
import json
from pathlib import Path

from PIL import Image, ImageFilter, ImageOps

from retrieval.features import local_features
from retrieval.index import Index
from retrieval.methods import normalize
from retrieval.text import text_features


def photo(p: Path) -> str:
    im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
    im.thumbnail((480, 360) if p.suffix == ".jpg" else (96, 96))
    if "wallet" in p.name:
        im = im.filter(ImageFilter.GaussianBlur(2))
    b = io.BytesIO()
    im.save(b, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def main() -> None:
    base = Path("src/visual_memory/tests")
    paths = sorted((base / "demo_database").glob("*.png")) + sorted(
        (base / "input_images").glob("wallet*.jpg")
    )
    names = [
        "AirPods",
        "Compressed air",
        "Dog treats",
        "Dumbbell",
        "Tennis ball",
        "Wallet",
    ]
    descriptions = dict(
        zip(
            names,
            [
                "a wireless earbud case",
                "a can of compressed air",
                "a bottle of dog treats",
                "a dumbbell",
                "a tennis ball",
                "a wallet",
            ],
            strict=True,
        )
    )
    prompts = text_features(names, descriptions)
    f, _t = local_features(paths, "mps")
    idx = Index.fit(f[:6], names, prompts)

    data = {
        "names": names,
        "photos": [photo(p) for p in paths],
        "visual": idx.components(f[6:])[0].tolist(),
        "text": (normalize(f[6:]) @ idx.prompts.T).tolist(),
    }
    target = Path(".audit/demo.html")
    target.parent.mkdir(exist_ok=True)
    target.write_text(
        Path(__file__)
        .with_suffix(".html")
        .read_text()
        .replace("DATA", json.dumps(data))
    )


if __name__ == "__main__":
    main()
