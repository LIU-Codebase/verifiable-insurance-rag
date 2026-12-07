import json
from pathlib import Path

from .extraction import replay
from .frozen import freeze, save_new, unpack
from .ollama_local import BASE, MODEL, Ollama
from .provider import ChatProvider, OllamaProvider, Settings


def model_arguments(parser):
    parser.add_argument("--model")
    parser.add_argument(
        "--endpoint", help="Chat completions URL or Ollama loopback origin"
    )
    parser.add_argument("--allow-external", action="store_true")
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--timeout", type=float, default=120)


def settings(args):
    backend = getattr(args, "backend", "chat")
    return Settings(
        args.model or (MODEL if backend == "ollama" else "navisio-local"),
        args.endpoint
        or (
            BASE if backend == "ollama" else "http://127.0.0.1:8080/v1/chat/completions"
        ),
        args.temperature,
        args.max_tokens,
        args.timeout,
        args.allow_external,
    )


def add_commands(commands):
    freeze_cmd = commands.add_parser("freeze")
    freeze_cmd.add_argument("--result", type=Path, required=True)
    freeze_cmd.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Recorded retrieval configuration as JSON",
    )
    freeze_cmd.add_argument("--out", type=Path, required=True)
    extract = commands.add_parser("extract")
    extract.add_argument("--input", type=Path, required=True)
    extract.add_argument("--out", type=Path, required=True)
    extract.add_argument(
        "--mode", choices=["deterministic", "llm", "both"], default="deterministic"
    )
    extract.add_argument(
        "--batched",
        action="store_true",
        help="Audit small provision-level requests incrementally",
    )
    extract.add_argument("--context-tokens", type=int, default=8192)
    extract.add_argument(
        "--tokenizer-json", help="Matching local model tokenizer for budget estimation"
    )
    extract.add_argument("--retries", type=int, default=1)
    extract.add_argument("--backend", choices=["chat", "ollama"], default="chat")
    model_arguments(extract)


def execute(args, corpus):
    try:
        return execute_checked(args, corpus)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"Invalid replay input or configuration: {exc}") from exc


def execute_checked(args, corpus):
    if args.out.exists():
        raise ValueError("Choose a new output path")
    if args.command == "freeze":
        bundle = freeze(
            json.loads(args.result.read_text()), json.loads(args.config.read_text())
        )
        unpack(bundle, corpus)
        save_new(args.out, bundle)
        return 0
    frozen = unpack(json.loads(args.input.read_text()), corpus)
    provider = (
        OllamaProvider(args.context_tokens)
        if args.backend == "ollama"
        else ChatProvider()
    )
    smoke = None
    if isinstance(provider, OllamaProvider) and args.mode != "deterministic":
        from .ollama_pilot import probes

        config = settings(args)
        client = Ollama(config.endpoint, config.timeout)
        try:
            provider.identity = client.identity(config.model)
            smoke = dict(probes(client, config.model))
            if any(row["issue"] for row in smoke.values()):
                raise ValueError("Ollama smoke gate failed")
        except (ValueError, KeyError, TypeError, OSError) as exc:
            fallback = (
                replay(frozen, "deterministic", provider, config)
                if args.mode == "both"
                else {"input_hash": frozen.input_hash, "products": []}
            )
            save_new(
                args.out,
                {
                    **fallback,
                    "requested_mode": args.mode,
                    "ollama_error": str(exc),
                    "ollama_identity": provider.identity,
                    "ollama_smoke": smoke,
                },
            )
            print(f"{exc}; see {args.out}")
            return 1
    if args.batched:
        from itertools import count

        from .batched import Budget, batched_replay

        config = settings(args)
        budget = Budget(args.context_tokens, args.retries, args.tokenizer_json)
        if args.mode == "deterministic" or config.max_tokens >= budget.context_tokens:
            raise ValueError(
                "--batched needs llm or both and a context larger than the output allowance"
            )
        journal = args.out.with_name(args.out.name + ".batches")
        journal.mkdir(parents=True, exist_ok=False)
        index = count(1)

        def checkpoint(batch):
            save_new(
                journal / f"{next(index):04}.json",
                {"input_hash": frozen.input_hash, "batch": batch},
            )

        output = batched_replay(
            frozen,
            args.mode,
            provider,
            config,
            budget,
            checkpoint,
        )
    else:
        output = replay(frozen, args.mode, provider, settings(args))
    if isinstance(provider, OllamaProvider) and provider.identity:
        output["ollama_identity"] = provider.identity
        output["ollama_smoke"] = smoke
    save_new(args.out, output)
    statuses = [r["status"] for r in output.get("products", [])]
    print(f"{args.out} · {frozen.input_hash} · {statuses or ['deterministic']}")
    if args.batched:
        return int(not output["all_batches_audited"])
    return int(
        any(s in {"provider_error", "malformed_response", "partial"} for s in statuses)
    )
