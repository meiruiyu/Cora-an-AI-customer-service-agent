"""Create a reviewable code bundle without databases, environments or base weights."""
import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("output/Cora_Code.zip"))
    p.add_argument("--include-smoke-adapter", action="store_true")
    args = p.parse_args()
    patterns = ["cora/**/*.py", "cora/*.md", "cora/static/*", "training/*.py", "evaluation/*.py",
        "tests/*.py", "scripts/*.py", "docs/*.md", "data/upstream/*.md", "data/upstream/*LICENSE",
        "data/upstream/sources.json", "artifacts/*.json", ".github/workflows/*.yml",
        "README.md", "LICENSE", "Makefile", "Dockerfile", "compose.yaml", "pyproject.toml",
        "requirements*.txt", "uv.lock", ".gitignore", ".dockerignore", ".env.example"]
    if args.include_smoke_adapter:
        patterns.extend(["models/cora-sft-smoke/adapter*", "models/cora-sft-smoke/training_run.json",
                         "models/cora-sft-smoke/README.md"])
    paths = sorted({path for pattern in patterns for path in Path(".").glob(pattern) if path.is_file()})
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with ZipFile(args.output, "w", ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, "Cora/" + path.as_posix())
    print(f"{args.output}: {len(paths)} files, {args.output.stat().st_size} bytes")


if __name__ == "__main__":
    main()
