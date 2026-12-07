"""Run the complete dev benchmark twice in fresh processes with equal budgets."""

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from evaluate import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=14)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--semantic-weight", type=float, default=1)
    parser.add_argument("--semantic-candidates", type=int, default=64)
    parser.add_argument("--diversify", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            name: version(name) for name in ("onnxruntime", "tokenizers", "numpy")
        },
        "model_sha256": {},
        "top_k": args.top_k,
        "expansion_depth": args.depth,
        "rank_constant": 60,
        "semantic_weight": args.semantic_weight,
        "semantic_candidates": args.semantic_candidates,
        "diversify": args.diversify,
        "timings": {},
    }
    for name in ("tokenizer.json", "model.onnx"):
        with (args.model / name).open("rb") as stream:
            manifest["model_sha256"][name] = hashlib.file_digest(
                stream, "sha256"
            ).hexdigest()
    cli = Path(sys.executable).with_name("navisio-compare")
    for mode in ("lexical", "hybrid"):
        cmd = [
            str(cli),
            "batch",
            "--top-k",
            str(args.top_k),
            "--expansion-depth",
            str(args.depth),
            "--out",
            str(args.out / mode),
        ]
        if mode == "hybrid":
            cmd.extend(
                [
                    "--embedding-model",
                    str(args.model),
                    "--semantic-weight",
                    str(args.semantic_weight),
                    "--semantic-candidates",
                    str(args.semantic_candidates),
                ]
            )
            if args.diversify:
                cmd.append("--diversify")
        rss = args.out / (mode + "_peak_rss_kib.txt")
        if sys.platform.startswith("linux") and shutil.which("/usr/bin/time"):
            cmd = ["/usr/bin/time", "-f", "%M", "-o", str(rss), *cmd]
        start = perf_counter()
        subprocess.run(cmd, check=True)
        manifest["timings"][mode] = {
            "wall_seconds": perf_counter() - start,
            "peak_rss_kib": int(rss.read_text()) if rss.exists() else None,
        }
    (args.out / "configuration.json").write_text(json.dumps(manifest, indent=2) + "\n")
    evaluate(
        args.out,
        Path("eval/retrieval/passage_judgments.csv"),
        Path("data/document_registry.json"),
    )


if __name__ == "__main__":
    main()
