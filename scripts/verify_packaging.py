"""Record reproducibility metadata after checks, without including secrets/state."""
import hashlib
import json
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def main():
    def installed(package):
        try:
            return version(package)
        except PackageNotFoundError:
            return None
    sources = {}
    for pattern in ["cora/**/*.py", "cora/*.md", "cora/static/*", "training/*.py", "evaluation/*.py", "tests/*.py"]:
        for p in sorted(Path(".").glob(pattern)):
            sources[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    for name in ["Dockerfile", "compose.yaml", "pyproject.toml", "data/upstream/sources.json"]:
        p = Path(name)
        sources[name] = hashlib.sha256(p.read_bytes()).hexdigest()
    result = {"python": platform.python_version(), "platform": platform.platform(),
              "packages": {p: installed(p) for p in ["fastapi", "pydantic", "torch", "transformers", "peft", "trl", "pytest"]},
              "source_sha256": sources,
              "note": "Source metadata only; check docs/VALIDATION.md and actual result files for executed checks."}
    Path("artifacts/verification.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
