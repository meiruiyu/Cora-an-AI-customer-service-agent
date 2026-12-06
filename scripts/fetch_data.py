"""Download public, pinned data with provenance and SHA-256 checksums."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAU = "59a200c6d575d595120f1cb70fea53cef0632f6b"
TAU2 = "65e418bb7cea9cbf546811ac9ec96e7f4468e6c4"
SOURCES = {
    "gpt-4o-retail.json": ("tau-bench", TAU, "historical_trajectories/gpt-4o-retail.json"),
    "sonnet-35-new-retail.json": ("tau-bench", TAU, "historical_trajectories/sonnet-35-new-retail.json"),
    "tau-bench-LICENSE": ("tau-bench", TAU, "LICENSE"),
    "retail_policy.md": ("tau2-bench", TAU2, "data/tau2/domains/retail/policy.md"),
    "tau2-bench-LICENSE": ("tau2-bench", TAU2, "LICENSE"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    output = ROOT / "data/upstream"
    output.mkdir(parents=True, exist_ok=True)
    manifest = {}
    expected_path = output / "sources.json"
    expected = json.loads(expected_path.read_text()) if expected_path.exists() else {}
    for name, (repo, commit, relative) in SOURCES.items():
        url = f"https://raw.githubusercontent.com/sierra-research/{repo}/{commit}/{relative}"
        dest = output / name
        if args.force or not dest.exists():
            temporary = dest.with_suffix(dest.suffix + ".part")
            subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error",
                            "--retry", "3", "--max-time", "180", url, "-o", str(temporary)], check=True)
            temporary.replace(dest)
        sha = hashlib.sha256(dest.read_bytes()).hexdigest()
        if name in expected and expected[name]["sha256"] != sha:
            raise RuntimeError(f"Checksum mismatch for {name}; refusing unverified data")
        manifest[name] = {"url": url, "commit": commit, "sha256": sha, "bytes": dest.stat().st_size}
        print(f"Verified {name}: {sha[:12]}")
    expected_path.write_text(json.dumps(manifest, indent=2) + "\n")
    (ROOT / "cora/retail_policy.md").write_bytes((output / "retail_policy.md").read_bytes())


if __name__ == "__main__":
    main()
