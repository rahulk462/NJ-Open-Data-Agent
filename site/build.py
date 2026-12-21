"""Build the static website into _site/ (deployed to GitHub Pages by .github/workflows/deploy.yml).

  python site/build.py [--relay-url https://essex-agent-gemini.<you>.workers.dev] [--out _site]
  python site/build.py --prompt-hashes        # print the SHA-256 hashes the relay should accept

Then preview with:  python -m http.server 8000 --directory _site
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

DATA_FILES = ["acs_county.csv", "acs_municipalities.csv", "acs_tracts.csv", "blocks_2020.csv",
              "decennial_municipalities.csv", "gazetteer_municipalities.csv", "gazetteer_tracts.csv",
              "manifest.json", "middlesex_facilities.csv", "municipalities.geojson", "ride_shuttle_routes.geojson",
              "ride_shuttle_stops.csv", "transit_stops.csv", "walkability_blockgroups.csv"]


def prompt_hashes() -> str:
    from essex_agent import browser
    return ",".join(hashlib.sha256(t.encode()).hexdigest() for t in browser.prompt_texts())


def build_zip(dest: Path) -> None:
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted((ROOT / "essex_agent").rglob("*")):
            rel = p.relative_to(ROOT)
            if p.is_file() and "__pycache__" not in p.parts and p.suffix in (".py", ".json") \
                    and rel.parts[:2] != ("essex_agent", "static") and p.name != "fetch.py":
                z.write(p, rel.as_posix())
        for name in DATA_FILES:
            z.write(ROOT / "data" / "processed" / name, f"data/processed/{name}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--relay-url", default="")
    ap.add_argument("--out", default=str(ROOT / "_site"))
    ap.add_argument("--prompt-hashes", action="store_true")
    args = ap.parse_args(argv)
    if args.prompt_hashes:
        print(prompt_hashes())
        return
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for f in ("index.html", "app.js"):
        shutil.copy(SITE / f, out / f)
    build_zip(out / "agent.zip")
    (out / "config.json").write_text(json.dumps({"relay_url": args.relay_url.strip()}))
    (out / ".nojekyll").write_text("")
    print(f"built {out} ({(out / 'agent.zip').stat().st_size / 1e6:.1f} MB agent.zip), relay: {args.relay_url or 'none'}")


if __name__ == "__main__":
    main()
