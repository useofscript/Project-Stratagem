"""How many processor threads the chat server answers with on the CPU.

PyTorch normally starts one thread per processor core. On a big server, like
a Dell PowerEdge R740 with two Xeons and 40 to 100 threads, that is usually
*slower* when writing an answer one word at a time: each word is a few small
sums, so dozens of threads spend more time waiting for each other (and for
memory that belongs to the other processor) than working.

So with ``auto`` (the default) the server times a few thread counts when it
starts, on the model it will answer with, and keeps the fastest one. It
prefers fewer threads when the difference is tiny, which leaves the rest of
the server free for other programs (like a game server).

You can also run this file to see the numbers for a computer::

    python -m stratagem_model.cpu_threads                 # a practice model at the real size
    python -m stratagem_model.cpu_threads --checkpoint DIR

It never fails on speed: computers differ too much for that.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time
from pathlib import Path
from typing import Any, Callable

import torch

# Thread counts above this are never tried: answering one word at a time
# never gets faster past this point, and trying costs start-up time.
MAX_TRY = 32
# A smaller thread count wins when it is at most this much slower.
CLOSE_ENOUGH = 1.05
# Words timed per try in the start-up check.
CHECK_WORDS = 16


def parse_threads(text: str | int | None) -> int | None:
    """``auto`` (or empty) gives ``None``; otherwise a whole number of threads, 1 or more."""
    if text is None:
        return None
    if isinstance(text, int):
        value = text
    else:
        cleaned = str(text).strip().lower()
        if cleaned in {"", "auto"}:
            return None
        try:
            value = int(cleaned)
        except ValueError:
            raise ValueError("threads must be auto or a whole number such as 8") from None
    if value < 1:
        raise ValueError("threads must be 1 or more")
    return value


def cgroup_cpu_limit(root: Path = Path("/sys/fs/cgroup")) -> float | None:
    """CPUs a container or systemd limit allows (``CPUQuota=``, ``docker --cpus``), or None for no limit."""
    try:
        quota, period = (root / "cpu.max").read_text(encoding="utf-8").split()[:2]  # cgroup v2
        if quota != "max" and float(period) > 0:
            return float(quota) / float(period)
        return None
    except (OSError, ValueError):
        pass
    try:  # cgroup v1
        quota = float((root / "cpu" / "cpu.cfs_quota_us").read_text(encoding="utf-8"))
        period = float((root / "cpu" / "cpu.cfs_period_us").read_text(encoding="utf-8"))
        if quota > 0 and period > 0:
            return quota / period
    except (OSError, ValueError):
        pass
    return None


def usable_cpus(limit: float | None = None) -> int:
    """Logical CPUs this program may use: the ones it is allowed to run on, within any CPU limit."""
    try:
        count = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):  # Windows and macOS have no sched_getaffinity
        count = os.cpu_count() or 1
    limit = cgroup_cpu_limit() if limit is None else limit
    if limit:
        count = min(count, max(1, math.ceil(limit)))
    return max(1, count)


def candidates(cpus: int, cap: int = MAX_TRY) -> list[int]:
    """Thread counts worth timing on a computer with ``cpus`` usable logical CPUs."""
    top = max(1, min(cpus, cap))
    counts = {1, top}
    step = 2
    while step < top:
        counts.add(step)
        step *= 2
    # Half the logical CPUs is often one thread per real core (Hyper-Threading).
    if cpus >= 4 and cpus // 2 <= cap:
        counts.add(cpus // 2)
    return sorted(counts)


def pick_fastest(times: dict[int, float], close_enough: float = CLOSE_ENOUGH) -> int:
    """The smallest thread count whose time is within ``close_enough`` of the best time."""
    if not times:
        raise ValueError("nothing was timed")
    best = min(times.values())
    return min(count for count, seconds in times.items() if seconds <= best * close_enough)


def _decode_seconds(model: torch.nn.Module, steps: int, repeats: int) -> float:
    from .quantize import decode_seconds

    return decode_seconds(model, steps=steps, repeats=repeats)


def choose_threads(model: torch.nn.Module, choice: str | int | None = "auto", *,
                   cpus: int | None = None,
                   timer: Callable[[torch.nn.Module, int, int], float] = _decode_seconds) -> dict[str, Any]:
    """Set PyTorch's thread count for answering with ``model`` and report the choice.

    Only matters on the CPU; on a graphics card nothing changes. With
    ``auto`` it times each candidate count and keeps the fastest (fewer
    threads when it's close). A number is used as given, but never more than
    this program may use.
    """
    device = next(model.parameters()).device
    wanted = parse_threads(choice)
    if device.type != "cpu":
        return {"threads": torch.get_num_threads(), "note": "Threads: not changed (answering on the GPU)"}
    cpus = usable_cpus() if cpus is None else cpus
    if wanted is not None:
        threads = min(wanted, cpus)
        torch.set_num_threads(threads)
        capped = f" (asked for {wanted}, this program may use {cpus})" if threads != wanted else ""
        return {"threads": threads, "cpus": cpus, "note": f"Threads: {threads} of {cpus}, as set{capped}"}
    before = torch.get_num_threads()
    times: dict[int, float] = {}
    for count in candidates(cpus):
        torch.set_num_threads(count)
        try:
            times[count] = timer(model, CHECK_WORDS, 2)
        except Exception:  # a timing problem must never stop the chat server
            continue
    if not times:
        torch.set_num_threads(before)
        return {"threads": before, "cpus": cpus,
                "note": f"Threads: {before} of {cpus} (PyTorch's choice; the speed check couldn't run)"}
    threads = pick_fastest(times)
    torch.set_num_threads(threads)
    rates = {count: round(CHECK_WORDS / seconds, 1) for count, seconds in times.items() if seconds > 0}
    tried = ", ".join(f"{count}: {rate}" for count, rate in rates.items())
    return {"threads": threads, "cpus": cpus, "words_per_second": rates,
            "note": f"Threads: {threads} of {cpus}, the fastest here (words per second by threads: {tried})"}


# ----- The speed table (CI and by hand) -----

def practice_model(size_name: str | None = None) -> torch.nn.Module:
    """A model with random weights at the real size (``model/text_model.json``), for timing only."""
    from .model import StratagemLM
    from .model_sizes import SIZES, chosen_size

    size = SIZES[size_name] if size_name else chosen_size()
    torch.manual_seed(0)
    return StratagemLM(size.config(16384)).eval()


def speed_table(model: torch.nn.Module, *, cpus: int | None = None, words: int = 32,
                with_int8: bool = True) -> dict[str, Any]:
    """Words per second for each candidate thread count, normal copy and (if it works here) 8-bit copy."""
    from .quantize import int8_copy, weight_bytes

    cpus = usable_cpus() if cpus is None else cpus
    copies: dict[str, torch.nn.Module] = {"float32": model}
    if with_int8:
        try:
            copies["int8"] = int8_copy(model)
        except Exception as exc:  # 8-bit isn't in every PyTorch
            print(f"8-bit copy not available here: {type(exc).__name__}")
    before = torch.get_num_threads()
    rows = []
    try:
        for count in candidates(cpus):
            torch.set_num_threads(count)
            row: dict[str, Any] = {"threads": count}
            for name, copy in copies.items():
                seconds = _decode_seconds(copy, words, 2)
                row[name] = round(words / seconds, 1) if seconds > 0 else None
            rows.append(row)
    finally:
        torch.set_num_threads(before)
    best = {name: max(rows, key=lambda row, name=name: row.get(name) or 0)["threads"] for name in copies}
    return {
        "machine": platform.platform(),
        "processor": _processor_name(),
        "cpus": cpus,
        "pytorch_default_threads": before,
        "parameters": sum(p.numel() for p in model.parameters()),
        "weights_mb": {name: round(weight_bytes(copy) / 2**20) for name, copy in copies.items()},
        "words": words,
        "rows": rows,
        "best_threads": best,
    }


def _processor_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def summary_markdown(report: dict[str, Any], where: str) -> str:
    copies = [name for name in ("float32", "int8") if name in report["weights_mb"]]
    lines = [
        "### CPU answering speed by thread count",
        "",
        f"Measured on {where}: {report['processor']}, {report['cpus']} usable threads. "
        "**These are not R740 numbers**; run `python -m stratagem_model.cpu_threads` on the server for those.",
        "",
        f"Model: {report['parameters'] / 1e6:.0f}M parameters with random weights "
        f"({', '.join(f'{name} {mb} MB' for name, mb in report['weights_mb'].items())}). "
        f"Words per second while writing {report['words']} words after a short prompt.",
        "",
        "| Threads | " + " | ".join(f"{name} words/s" for name in copies) + " |",
        "| --- | " + " | ".join("---" for _ in copies) + " |",
    ]
    for row in report["rows"]:
        lines.append(f"| {row['threads']} | " + " | ".join(str(row.get(name, "-")) for name in copies) + " |")
    lines += ["", "Fastest: " + ", ".join(f"{name} with {count} threads" for name, count in report["best_threads"].items())
              + f" (PyTorch would use {report['pytorch_default_threads']} by itself).", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", help="Folder with model.pt, config.json and tokenizer.json "
                        "(default: a practice model at the real size with random weights)")
    parser.add_argument("--size", help="Practice model size from model_sizes.py (default: model/text_model.json)")
    parser.add_argument("--words", type=int, default=32, help="Words written per timing")
    parser.add_argument("--no-int8", action="store_true", help="Skip the 8-bit copy")
    parser.add_argument("--where", default="this computer", help="Where the numbers come from, for the summary")
    parser.add_argument("--output", type=Path, help="Write the numbers here as JSON")
    parser.add_argument("--summary", type=Path, help="Add a Markdown table to this file (GitHub's job summary)")
    args = parser.parse_args()
    started = time.perf_counter()
    if args.checkpoint:
        from .serve import load_model

        model, _, _ = load_model(args.checkpoint, "cpu", "float32")
    else:
        model = practice_model(args.size)
    report = speed_table(model, words=args.words, with_int8=not args.no_int8)
    report["seconds"] = round(time.perf_counter() - started, 1)
    text = summary_markdown(report, args.where)
    print(text)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.summary:
        with args.summary.open("a", encoding="utf-8") as handle:
            handle.write(text + "\n")


if __name__ == "__main__":
    main()
