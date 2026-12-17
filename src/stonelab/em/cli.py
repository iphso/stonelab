"""stonelab-em: build validation cases, run one case, submit a sweep, compare results.

    stonelab-em cases  OUT_DIR                     write the validation suite's case files
    stonelab-em run    CASE.json --backend B --out DIR
    stonelab-em submit CASE_DIR --backend B --run NAME [--dry-run]   (on the cluster login node)
    stonelab-em compare RUN_DIR...                 tabulate results against the closed form
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from .problem import Problem
from .results import EigenResult


def _run(args: argparse.Namespace) -> int:
    from .backends import get_backend

    problem = Problem.load(args.case)
    backend = get_backend(args.backend)
    backend.check(problem)
    out = Path(args.out)
    result = backend.run(problem, out / "work")
    if _is_root():
        result.save(out)
        problem.save(out / "case.json")
        print(json.dumps({"backend": result.backend, "problem": result.problem,
                          "frequencies_hz": result.frequencies.tolist()}, indent=2))
    return 0


def _is_root() -> bool:
    try:
        from mpi4py import MPI
    except ImportError:
        return True
    return MPI.COMM_WORLD.Get_rank() == 0


def _cases(args: argparse.Namespace) -> int:
    from .validation import validation_cases

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for problem in validation_cases():
        print(problem.save(out / f"{problem.name}.json"))
    return 0


def _submit(args: argparse.Namespace) -> int:
    import importlib

    from .backends import get_backend

    try:  # cluster submission is site configuration, kept outside the public package
        cluster = importlib.import_module("stonelab.cluster")
    except ModuleNotFoundError:
        raise SystemExit("submit needs stonelab.cluster and the cluster/ configs for your site") from None

    backend = get_backend(args.backend)
    target = cluster.TARGETS[backend.cluster]
    cases = sorted(Path(args.case_dir).glob("*.json"))
    for c in cases:
        backend.check(Problem.load(c))
    run_dir = cluster.runs_dir(target) / args.run
    print(cluster.submit(cases, args.backend, run_dir, target, dry_run=args.dry_run))
    return 0


def _compare(args: argparse.Namespace) -> int:
    from .validation import compare

    rows = []
    for run in args.runs:
        for result_dir in sorted(Path(run).glob("*/result.json")):
            result = EigenResult.load(result_dir.parent)
            case = result_dir.parent / "case.json"
            rows.extend(compare(result, Problem.load(case) if case.exists() else None))
    for r in rows:
        err = "-" if r["rel_error"] is None else f"{r['rel_error']:.2e}"
        q = "inf" if r["q"] is None or math.isinf(r["q"]) else f"{r['q']:.4g}"
        print(f"{r['problem']:<28} {r['backend']:<10} f={r['frequency']:.6e} Hz  Q={q:<10} err={err}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="stonelab-em", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("case")
    p.add_argument("--backend", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=_run)
    p = sub.add_parser("cases")
    p.add_argument("out")
    p.set_defaults(func=_cases)
    p = sub.add_parser("submit")
    p.add_argument("case_dir")
    p.add_argument("--backend", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=_submit)
    p = sub.add_parser("compare")
    p.add_argument("runs", nargs="+")
    p.set_defaults(func=_compare)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
