#!/usr/bin/env python3
"""Check the rsync'd copy of /root/VLA_Research against research.manifest.json.partial (size + sha256 per file).

Reports: ok, missing, size/hash mismatch (file changed on Vast after the manifest, or a bad copy), and files present
locally but absent from the manifest. Writes a JSON report next to the backup. Read-only on the backup.
"""
import argparse
import hashlib
import json
from pathlib import Path

BASE = Path("/media/binh/New Volume/VLA_Project/07_Archive/Vast_Final_20261211")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(BASE / "research.manifest.json.partial"))
    ap.add_argument("--root", default=str(BASE / "rsync_research"), help="directory that contains VLA_Research/")
    ap.add_argument("--out", default=str(BASE / "verify_report.json"))
    a = ap.parse_args()
    man = json.load(open(a.manifest))
    root = Path(a.root)
    ok, missing, size_bad, hash_bad = 0, [], [], []
    files = {k: v for k, v in man["entries"].items() if v["kind"] == "file"}
    for i, (rel, v) in enumerate(sorted(files.items())):
        p = root / rel
        if not p.is_file():
            missing.append(rel)
            continue
        if p.stat().st_size != v["size"]:
            size_bad.append([rel, v["size"], p.stat().st_size])
            continue
        if sha256(p) != v["sha256"]:
            hash_bad.append(rel)
            continue
        ok += 1
        if i % 5000 == 0:
            print(f"{i}/{len(files)}", flush=True)
    local = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and not p.is_symlink()}
    extra = sorted(local - set(files))
    rep = dict(manifest_files=len(files), ok=ok, missing=len(missing), size_mismatch=len(size_bad),
               hash_mismatch=len(hash_bad), extra_local=len(extra),
               examples=dict(missing=missing[:30], size_mismatch=size_bad[:30], hash_mismatch=hash_bad[:30],
                             extra_local=extra[:30]))
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "examples"}))


if __name__ == "__main__":
    main()
