"""Download a free Qwen model once for offline inference and training."""
import argparse
import json
from pathlib import Path

from huggingface_hub import snapshot_download


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--revision", default="7ae557604adf67be50417f59c2c2f167def9a775")
    parser.add_argument("--output", default="models/qwen-base")
    args = parser.parse_args()
    path = snapshot_download(args.model, revision=args.revision, local_dir=args.output,
                             allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.md"])
    metadata = Path(path, ".cache/huggingface/download/config.json.metadata")
    manifest = {**vars(args), "resolved_commit": metadata.read_text().splitlines()[0] if metadata.exists() else args.revision}
    Path(path, "cora_download.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(path)


if __name__ == "__main__":
    main()
