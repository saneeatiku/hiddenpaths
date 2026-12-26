"""Fetch the SocioPatterns files from public mirrors at pinned commits and verify them."""
import hashlib, sys, urllib.request
from pathlib import Path

BASE = ("https://raw.githubusercontent.com/researchrepro6-lab/dsg-temporal-reachability/"
        "b00739dfddc6923f90f59ae09a2d05ebc65fea8d/data/raw/")
FILES = {"hospital.dat": "f1c68f750495ebf0857229a8c41f341ac5609bd93ec8bb629a243f581a546cba",
         "primaryschool.dat": "d778f413d6a6bee4f20cfb1baa8697f7dbde93310788e3a4981e056d6cdb6411"}
root = Path(__file__).resolve().parents[1] / "data"
root.mkdir(exist_ok=True)
for name, digest in FILES.items():
    path = root / name
    if not path.exists():
        urllib.request.urlretrieve(BASE + name, path)
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    if got != digest:
        sys.exit(f"checksum mismatch for {name}: {got}")
    print("ok", name)
