"""Verify ordered, owner-private Blender cache shards against a local manifest.
Only byte-level validation; never downloads, reads credentials, or shares assets.
"""
import argparse
import hashlib
import json
from pathlib import Path

def verify(manifest_path, base):
    data = json.loads(manifest_path.read_text())
    scene = data["scene"]
    parts = data["shards"]
    assert parts and len({p["path"] for p in parts}) == len(parts)
    total = hashlib.sha256()
    count = 0
    for part in parts:
        path = (base / part["path"]).resolve()
        assert path.is_relative_to(base.resolve()), "shard outside chosen base"
        local = hashlib.sha256()
        size = 0
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                local.update(chunk)
                total.update(chunk)
                size += len(chunk)
        assert size == part["bytes"] and local.hexdigest() == part["sha"], f"shard mismatch: {path.name}"
        count += size
    assert count == scene["bytes"] and total.hexdigest() == scene["sha256"], "assembled scene mismatch"
    return {"verifiedParts": len(parts), "verifiedBytes": count, "assembledSceneSHA256": total.hexdigest()}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--base", type=Path, default=Path.cwd())
    args = parser.parse_args()
    print(json.dumps(verify(args.manifest, args.base), indent=2))
