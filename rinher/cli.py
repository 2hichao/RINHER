"""Command line entry points for preparing caches, training and evaluating."""
from __future__ import annotations
import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
import sys

from .data import Dataset


def data_args(p):
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--version", default="v1")
    p.add_argument("--max-arity", type=int, default=7)
    p.add_argument("--allow-triple-overlap", action="store_true",
                   help="Relax main-triple check only; verify benchmark provenance first")


def compute_args(p):
    p.add_argument("--device", default="auto")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--trust-pickle", action="store_true")
    p.add_argument("--missing-features", choices=["error", "zero"], default="error")
    p.add_argument("--cache", type=Path)
    p.add_argument("--allow-toy-cache", action="store_true",
                   help="Permit synthetic embeddings only for development tests")


def create_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    toy = sub.add_parser("toy", help="Create a synthetic benchmark")
    toy.add_argument("--data-root", type=Path, required=True)
    audit = sub.add_parser("audit", help="Validate inductive partitions")
    data_args(audit)
    prep = sub.add_parser("prepare", help="Generate and encode masked-query rationales")
    data_args(prep)
    prep.add_argument("--out", type=Path, required=True)
    prep.add_argument("--model", default="gpt-4o")
    prep.add_argument("--encoder", default="sentence-transformers/all-MiniLM-L6-v2")
    prep.add_argument("--encoder-revision")
    prep.add_argument("--encoder-device", default="cpu")
    prep.add_argument("--labels", type=Path)
    prep.add_argument("--anonymize-seed", type=int)
    prep.add_argument("--condition", choices=["clean", "generic", "contradictory"], default="clean")
    prep.add_argument("--toy", action="store_true", help="No API call: synthetic development use only")
    prep.add_argument("--toy-dim", type=int, default=32)

    train = sub.add_parser("train", help="Train and select best checkpoint on validation")
    data_args(train)
    compute_args(train)
    train.add_argument("--task", choices=["FATI", "SOTI", "LSC", "TR-EF", "TR-NEF", "PSR"], required=True)
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--dim", type=int, default=200)
    train.add_argument("--heads", type=int, default=4)
    train.add_argument("--hidden", type=int, default=512)
    train.add_argument("--layers", type=int, default=2)
    train.add_argument("--hops", type=int, default=2)
    train.add_argument("--budget", type=int, default=16)
    train.add_argument("--max-degree", type=int, default=32)
    train.add_argument("--dropout", type=float, default=0.2)
    train.add_argument("--batch-size", type=int, default=128)
    train.add_argument("--epochs", type=int)
    train.add_argument("--negatives", type=int)
    train.add_argument("--lr", type=float, default=1e-4)
    train.add_argument("--weight-decay", type=float, default=0.01)
    train.add_argument("--lambda-cons", type=float, default=0.3)
    train.add_argument("--patience", type=int, default=30)
    train.add_argument("--fusion", choices=["token", "none", "input", "final", "late"], default="token")
    train.add_argument("--positions", choices=["full", "simple", "same"], default="full")
    train.add_argument("--late-alpha", type=float, default=1)
    train.add_argument("--consistency", choices=["cosine", "mse", "infonce"], default="cosine")
    train.add_argument("--rationale-mode", choices=["clean", "random", "mismatch"], default="clean")
    train.add_argument("--prediction", choices=["both", "primary", "qualifier"], default="both")
    train.add_argument("--max-queries", type=int, default=0, help="Debug-only cap per partition")
    evaluate = sub.add_parser("evaluate", help="Evaluate saved validation-selected checkpoint")
    data_args(evaluate)
    compute_args(evaluate)
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    evaluate.add_argument("--split", choices=["valid", "test"], default="test")
    evaluate.add_argument("--out", type=Path, required=True)
    evaluate.add_argument("--rationale-mode", choices=["clean", "random", "mismatch"])
    evaluate.add_argument("--allow-cache-change", action="store_true",
                          help="Explicitly allow perturbation cache for robustness evaluation")
    evaluate.add_argument("--max-queries", type=int)
    evaluate.add_argument("--lsc-eval-negatives", default="1", help="Number of local negatives, or all")
    return parser


def main(argv=None):
    args = create_parser().parse_args(argv)
    if args.command == "toy":
        from .toy import write_toy
        print(write_toy(args.data_root))
        return
    ds = Dataset.load(args.data_root, args.dataset, args.version, args.max_arity,
                      not args.allow_triple_overlap)
    if args.command == "audit":
        print(json.dumps({"dataset": ds.name, "version": ds.version,
                          "fingerprint": ds.fingerprint(),
                          "facts": {p: len(v) for p, v in ds.facts.items()},
                          "train_entities": len(ds.pool("train")),
                          "inference_entities": len(ds.pool("test")),
                          "shared_roles": len(ds.roles)}, indent=2))
        return
    if args.command == "prepare":
        from .rationales import prepare
        if args.toy and ds.name != "TOY":
            raise ValueError("--toy is reserved for the TOY fixture")
        prepare(ds, args.out, model=args.model, encoder=args.encoder,
                labels_path=args.labels, anonymous_seed=args.anonymize_seed,
                condition=args.condition, toy=args.toy, toy_dim=args.toy_dim,
                encoder_revision=args.encoder_revision, encoder_device=args.encoder_device)
        return

    import torch
    from .engine import Pipeline, TrainConfig, set_seed
    from .features import load_features
    from .model import ModelConfig, RINHER
    from .rationales import RationaleCache

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if args.threads < 1:
        raise ValueError("threads must be positive")
    torch.set_num_threads(args.threads)
    cache = RationaleCache(args.cache, ds) if args.cache else None
    if cache and cache.metadata.get("toy") and not args.allow_toy_cache:
        raise ValueError("Toy embeddings may not be used without --allow-toy-cache")
    if args.command == "train":
        task = {"TR-EF": "FATI", "TR-NEF": "SOTI", "PSR": "LSC"}.get(args.task, args.task)
    else:
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if saved["dataset"]["fingerprint"] != ds.fingerprint() or saved["roles"] != ds.roles:
            raise ValueError("Checkpoint belongs to a different dataset or arity")
        task = saved["model_config"]["task"]
        old_cache = saved["cache_fingerprint"]
        if old_cache != (cache.fingerprint if cache else None) and not args.allow_cache_change:
            raise ValueError("Cache differs from training; use --allow-cache-change only intentionally")
    features, feature_dim = (load_features(ds.root, ds.pool("train") | ds.pool("test"),
                                        trust_pickle=args.trust_pickle,
                                        missing=args.missing_features)
                             if task == "FATI" else (None, 0))
    if args.command == "train":
        config = ModelConfig(task=task, dim=args.dim, heads=args.heads, hidden=args.hidden,
                             layers=args.layers, hops=args.hops, max_arity=args.max_arity,
                             max_degree=args.max_degree, dropout=args.dropout,
                             rationale_dim=cache.dim if cache else 384, feature_dim=feature_dim,
                             fusion=args.fusion, positions=args.positions, late_alpha=args.late_alpha,
                             consistency=args.consistency)
        tr = TrainConfig(seed=args.seed, budget=args.budget, batch_size=args.batch_size,
                         epochs=args.epochs if args.epochs is not None else (50 if task == "LSC" else 300),
                         negatives=args.negatives if args.negatives is not None else (1 if task == "LSC" else 50),
                         lr=args.lr, weight_decay=args.weight_decay,
                         consistency_weight=0.0 if args.fusion == "none" else args.lambda_cons,
                         rationale_mode=args.rationale_mode, patience=args.patience,
                         prediction=args.prediction, max_queries=args.max_queries)
        if task == "LSC" and tr.negatives != 1:
            raise ValueError("LSC reference protocol uses one local negative per query")
    else:
        config = ModelConfig(**saved["model_config"])
        tr = replace(TrainConfig(**saved["train_config"]), lsc_eval_negatives=args.lsc_eval_negatives)
        if args.rationale_mode is not None:
            tr = replace(tr, rationale_mode=args.rationale_mode)
        if args.max_queries is not None:
            tr = replace(tr, max_queries=args.max_queries)
        if config.feature_dim != feature_dim or (config.fusion != "none" and (cache is None or config.rationale_dim != cache.dim)):
            raise ValueError("Checkpoint feature or rationale dimensions do not match")
    set_seed(tr.seed)
    model = RINHER(ds.roles, config).to(device)
    pipeline = Pipeline(ds, model, tr, cache, features)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == "train" and ((args.out / "best.pt").exists() or (args.out / "history.jsonl").exists()):
        raise FileExistsError("Run directory already exists")
    provenance = {"model": asdict(config), "training": asdict(tr),
                  "dataset": ds.name, "version": ds.version,
                  "dataset_fingerprint": ds.fingerprint(),
                  "device": device, "torch": str(torch.__version__),
                  "numpy": __import__("numpy").__version__,
                  "python": sys.version, "cache": cache.metadata if cache else None,
                  "cache_fingerprint": cache.fingerprint if cache else None,
                  "missing_features": args.missing_features,
                  "allow_triple_overlap": args.allow_triple_overlap,
                  "reference_implementation": True}
    if args.command == "train":
        (args.out / "config.json").write_text(json.dumps(provenance, indent=2))
        epoch = pipeline.fit(args.out)
        print(f"Selected validation epoch {epoch}; call evaluate on the held-out test split.")
    else:
        model.load_state_dict(saved["weights"])
        provenance["checkpoint"] = str(args.checkpoint)
        (args.out / "evaluation_config.json").write_text(json.dumps(provenance, indent=2))
        result = pipeline.evaluate(args.split, args.out / f"{args.split}_predictions.jsonl")
        (args.out / f"{args.split}_metrics.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
