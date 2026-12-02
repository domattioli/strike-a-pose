"""Goal verdict report of the generative pose VAE (spec 021 FR-004; spec 022 FR-007).

    uv run --locked python scripts/generative.py report
        --v1 TRAIN SAMPLE RT --v2 TRAIN SAMPLE RT --l2 RUN [--l2 RUN ...] --r0 RUN [--r0 RUN ...]
        [--extra NAME TRAIN SAMPLE RT ...] [--names A B] [--versus NAME ...] [--tried STEP ...]
        [--split {val,test,both}] [--json PATH]

Prints one Markdown table per split, the `<B> vs <A> prior` comparison (A, B: the --v1 / --v2
labels, default V1 / V2), one `<A> vs <NAME> prior` line per --versus (an --extra name) and a
last line `VERDICT <GOAL-MET|PARTIAL|INCOMPLETE> failing=<axes or -> next=<text or ->` (verdict
of the --v1 entry over the requested splits; --tried steps are skipped in `next`). Without
--names / --versus / --tried the output is spec 021's byte for byte. Exit 0 on any verdict,
2 on a usage or missing-path error.
"""

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

from strike_a_pose.eval.generative import (
    GENERATIVE_VERSION,
    STEPS,
    axis_checks,
    compare_prior,
    format_markdown,
    goal_line_pixel,
    goal_verdict,
    load_gen_entry,
    mean_mse,
)


def _num(x: float) -> float | None:
    return None if math.isnan(x) else x


def _report(a: argparse.Namespace) -> int:
    splits = ("val", "test") if a.split == "both" else (a.split,)
    n1, n2 = a.names or ("V1", "V2")
    try:
        v1 = load_gen_entry(n1, *a.v1, splits=splits)
        v2 = load_gen_entry(n2, *a.v2, splits=splits)
        extras = [load_gen_entry(n, *p, splits=splits) for n, *p in a.extra or []]
        l2, r0 = mean_mse(a.l2, splits), mean_mse(a.r0, splits)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except (OSError, KeyError, ValueError) as e:
        print(f"error: {e!r}", file=sys.stderr)
        return 2
    entries = [v1, v2, *extras]
    seen: set[str] = set()
    for e in entries:  # spec 022: duplicate names, then unknown --versus, before any stdout
        if e.name in seen:
            print(f"error: duplicate entry name {e.name!r}", file=sys.stderr)
            return 2
        seen.add(e.name)
    by_name = {e.name: e for e in extras}
    for n in a.versus or []:
        if n not in by_name:
            print(f"error: --versus {n!r} is not an --extra name", file=sys.stderr)
            return 2
    out = [f"## {s}\n\n{format_markdown(entries, l2, r0, s)}" for s in splits]
    label, diff, sd = compare_prior(v1, v2)
    lines = [f"{n2} vs {n1} prior: {label} (diff {diff:+.3f}, sd {sd:.3f})"]
    versus = {}
    for n in a.versus or []:
        vl, vd, vs = compare_prior(v1, by_name[n])
        versus[n] = {"label": vl, "diff": _num(vd), "sd": _num(vs)}
        lines.append(f"{n1} vs {n} prior: {vl} (diff {vd:+.3f}, sd {vs:.3f})")
    checks = axis_checks(v1, l2, splits)
    tried = tuple(a.tried or ())
    verdict, failing, nxt = goal_verdict(checks, tried)
    print("\n\n".join(out) + "\n\n" + "\n".join(lines))
    print(f"VERDICT {verdict} failing={','.join(failing) or '-'} next={nxt or '-'}")
    if a.json:
        new = a.names is not None or bool(a.versus) or bool(a.tried)
        doc = {
            "generative_version": GENERATIVE_VERSION if new else 1,
            "verdict": verdict,
            "failing": failing,
            "next": nxt,
            "checks": checks,
            "goal_line_pixel": goal_line_pixel(v1, r0, splits),
            "compare": {"label": label, "diff": _num(diff), "sd": _num(sd)},
            **({"names": [n1, n2], "versus": versus, "tried": list(tried)} if new else {}),
            "entries": {e.name: asdict(e) for e in entries},
        }
        Path(a.json).write_text(json.dumps(doc, indent=2) + "\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    rp = sub.add_parser("report")
    for k in ("--v1", "--v2"):
        rp.add_argument(k, nargs=3, required=True, metavar=("TRAIN", "SAMPLE", "RT"))
    rp.add_argument("--l2", action="append", required=True, metavar="RUN")
    rp.add_argument("--r0", action="append", required=True, metavar="RUN")
    rp.add_argument("--extra", nargs=4, action="append", metavar=("NAME", "TRAIN", "SAMPLE", "RT"))
    rp.add_argument("--names", nargs=2, metavar=("A", "B"), help="labels of --v1 / --v2")
    rp.add_argument("--versus", action="append", metavar="NAME", help="an --extra name")
    rp.add_argument("--tried", action="append", choices=STEPS, help="step already tried")
    rp.add_argument("--split", choices=("val", "test", "both"), default="val")
    rp.add_argument("--json", metavar="PATH")
    return _report(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
