"""Download NASA PCoE C-MAPSS or import an existing archive (standard library)."""
import argparse
import hashlib
import io
from pathlib import Path
import urllib.request
import zipfile

URLS = [
    "https://data.nasa.gov/docs/legacy/CMAPSSData.zip",
    "https://zenodo.org/records/15346912/files/CMAPSSData.zip?download=1",
]
EXPECTED = {f"{prefix}_FD{i:03}.txt" for i in range(1, 5) for prefix in ("train", "test", "RUL")}
ZENODO_MD5 = "79a22f36e80606c69d0e9e4da5bb2b7a"

def extract(blob, out):
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        mapping = {Path(name).name: name for name in z.namelist() if Path(name).name in EXPECTED}
        if set(mapping) != EXPECTED:
            raise ValueError(f"Archive incomplete: {sorted(EXPECTED - set(mapping))}")
        out.mkdir(parents=True, exist_ok=True)
        for base, name in mapping.items():
            content = z.read(name)
            if not content.strip():
                raise ValueError(f"Empty file: {base}")
            (out / base).write_bytes(content)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--archive", type=Path)
    p.add_argument("--out", type=Path, default=Path("data"))
    args = p.parse_args()
    if args.archive:
        extract(args.archive.read_bytes(), args.out)
        print("Imported local archive.")
        return
    for url in URLS:
        try:
            print(f"Downloading {url}", flush=True)
            request = urllib.request.Request(url, headers={"User-Agent": "PredictMaint-AI/1.0"})
            with urllib.request.urlopen(request, timeout=40) as r:
                blob = r.read(40_000_001)
            if len(blob) > 40_000_000:
                raise ValueError("Unexpected archive size")
            if "zenodo.org" in url and hashlib.md5(blob).hexdigest() != ZENODO_MD5:
                raise ValueError("Zenodo checksum mismatch")
            extract(blob, args.out)
            print(f"Installed files in {args.out}; sha256={hashlib.sha256(blob).hexdigest()}")
            return
        except Exception as exc:
            print(f"Failed: {exc}")
    p.exit(1, "Download unavailable. See README; use --archive CMAPSSData.zip.\n")

if __name__ == "__main__":
    main()
