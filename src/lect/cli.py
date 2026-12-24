"""Command-line interface for `lect`."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence

from lect.detector import Detector, resolve_model_path
from lect.download import MODEL_SPECS, cache_dir, download_model
from lect.types import Detection, Mode, Segment

_STDIN_BATCH_SIZE = 512


def _configure_stdio() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            pass


def _format_human(det: Detection, *, top_k: int) -> str:
    tags: list[str] = []
    if det.iso639_1:
        tags.append(det.iso639_1)
    if det.is_romanized:
        tags.append("romanized")
    if det.is_noise:
        tags.append("noise")
    elif not det.is_reliable:
        tags.append("low-confidence")
    tag_s = f" [{', '.join(tags)}]" if tags else ""
    line = f"{det.label:<10s} {det.prob * 100:5.1f}%{tag_s}"
    if top_k > 1 and len(det.top_k) > 1:
        alts = ", ".join(f"{c.label}:{c.prob * 100:.1f}%" for c in det.top_k[:top_k])
        line += f"  ({alts})"
    return line


def _det_to_dict(det: Detection, text: str | None = None) -> dict[str, object]:
    out: dict[str, object] = {
        "label": det.label,
        "language": det.language,
        "iso639_1": det.iso639_1,
        "script": det.script,
        "prob": round(det.prob, 6),
        "is_reliable": det.is_reliable,
        "is_romanized": det.is_romanized,
        "is_noise": det.is_noise,
        "used_stage2": det.used_stage2,
        "top_k": [{"label": c.label, "prob": round(c.prob, 6)} for c in det.top_k],
    }
    if text is not None:
        out["text"] = text
    return out


def _seg_to_dict(seg: Segment) -> dict[str, object]:
    return {
        "start": seg.start,
        "end": seg.end,
        "text": seg.text,
        "label": seg.label,
        "language": seg.language,
        "iso639_1": seg.iso639_1,
        "script": seg.script,
        "prob": round(seg.prob, 6),
        "is_reliable": seg.is_reliable,
        "is_romanized": seg.is_romanized,
        "is_noise": seg.is_noise,
    }


def _format_segment(seg: Segment) -> str:
    tags: list[str] = []
    if seg.iso639_1:
        tags.append(seg.iso639_1)
    if seg.is_romanized:
        tags.append("romanized")
    if seg.is_noise:
        tags.append("noise")
    elif not seg.is_reliable:
        tags.append("low-confidence")
    tag_s = f" [{', '.join(tags)}]" if tags else ""
    return f"[{seg.start}:{seg.end}]\t{seg.label:<10s} {seg.prob * 100:5.1f}%{tag_s}\t{seg.text}"


def _cmd_download(argv: Sequence[str]) -> int:
    p = argparse.ArgumentParser(prog="lect download", description="Pre-download verified .lect model weights.")
    p.add_argument("--variant", choices=sorted(MODEL_SPECS), default="default")
    p.add_argument("--force", action="store_true", help="Re-download even if cached and valid.")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)
    path = download_model(args.variant, force=args.force, show_progress=not args.quiet)
    print(f"Ready: {path} ({path.stat().st_size / (1024 * 1024):.2f} MB)")
    return 0


def _cmd_info(argv: Sequence[str]) -> int:
    p = argparse.ArgumentParser(prog="lect info", description="Show resolved model path, cache, and supported classes.")
    p.add_argument("--model", default=None, help="Explicit .lect bundle path.")
    args = p.parse_args(argv)
    print(f"Cache dir: {cache_dir()}")
    explicit = args.model is not None or bool(os.environ.get("LECT_MODEL_PATH"))
    try:
        mpath = resolve_model_path(args.model, auto_download=False)
    except FileNotFoundError as exc:
        if explicit:
            print(f"Error    : {exc}", file=sys.stderr)
            return 1
        print("Model    : not downloaded yet (run `lect download` or call `lect.detect(...)`)")
        return 0
    except ValueError as exc:
        print(f"Error    : {exc}", file=sys.stderr)
        return 1
    det = Detector(mpath)
    print(f"Model    : {det.model_name} ({mpath})")
    print(f"Size     : {mpath.stat().st_size / (1024 * 1024):.2f} MB")
    print(f"Stage-2  : {'enabled' if det.has_stage2 else 'disabled (Stage-1 only)'}")
    print(f"Labels   : {len(det.labels)} classes")
    return 0


def _cmd_languages(argv: Sequence[str]) -> int:
    p = argparse.ArgumentParser(prog="lect languages", description="List supported canonical lang_Script labels.")
    p.add_argument("--model", default=None)
    args = p.parse_args(argv)
    det = Detector(args.model)
    for lbl in det.labels:
        print(lbl)
    return 0


def _flush_batch(
    det: Detector,
    batch: list[str],
    *,
    mode: Mode,
    top_k: int,
    cands: list[str] | None,
    as_json: bool,
) -> None:
    if not batch:
        return
    results = det.detect_batch(batch, mode=mode, top_k=top_k, candidates=cands)
    for s, res in zip(batch, results, strict=True):
        if as_json:
            print(json.dumps(_det_to_dict(res, text=s), ensure_ascii=False))
        else:
            print(f"{_format_human(res, top_k=top_k)}\t{s}")
    batch.clear()


def _run(argv: Sequence[str] | None = None) -> int:
    _configure_stdio()
    raw_args = list(sys.argv[1:] if argv is None else argv)

    # Dispatch clean utility subcommands only when unambiguous
    if raw_args:
        cmd = raw_args[0]
        if cmd == "download" and (len(raw_args) == 1 or raw_args[1].startswith("-")):
            return _cmd_download(raw_args[1:])
        if cmd == "info" and (len(raw_args) == 1 or raw_args[1].startswith("-")):
            return _cmd_info(raw_args[1:])
        if cmd == "languages" and (len(raw_args) == 1 or raw_args[1].startswith("-")):
            return _cmd_languages(raw_args[1:])

    parser = argparse.ArgumentParser(
        prog="lect",
        description="Fast, accurate, zero-dependency language identification (122 classes, 25 romanizations).",
        epilog="Utility subcommands: `lect download`, `lect info`, `lect languages`.",
    )
    parser.add_argument("text", nargs="*", help="Text to identify (omit to read line-by-line from stdin).")
    parser.add_argument("-m", "--mode", choices=["auto", "fast", "accurate", "stage2"], default="auto")
    parser.add_argument("-k", "--top-k", type=int, default=1, help="Number of top candidates to display.")
    parser.add_argument("-c", "--candidates", default=None, help="Comma-separated candidate languages (e.g. en,fr,zh).")
    parser.add_argument(
        "-s",
        "--segments",
        action="store_true",
        help="Segment multilingual input into contiguous language spans.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    parser.add_argument("--model", default=None, help="Path to a local .lect bundle.")
    args = parser.parse_args(raw_args)

    mode: Mode = args.mode
    top_k = max(1, args.top_k)
    cands = [c.strip() for c in args.candidates.split(",") if c.strip()] if args.candidates else None
    det = Detector(args.model, mode=mode)

    if args.segments:
        if args.text:
            query = " ".join(args.text)
        elif not sys.stdin.isatty():
            query = sys.stdin.read()
        else:
            parser.print_help()
            return 0
        segs = det.detect_segments(query, mode=mode, candidates=cands)
        if args.as_json:
            print(json.dumps([_seg_to_dict(seg) for seg in segs], ensure_ascii=False))
        else:
            for seg in segs:
                print(_format_segment(seg))
        return 0

    if args.text:
        query = " ".join(args.text)
        res = det.detect(query, mode=mode, top_k=top_k, candidates=cands)
        if args.as_json:
            print(json.dumps(_det_to_dict(res), ensure_ascii=False))
        else:
            print(_format_human(res, top_k=args.top_k))
        return 0

    if sys.stdin.isatty():
        parser.print_help()
        return 0

    batch: list[str] = []
    for line in sys.stdin:
        s = line.rstrip("\r\n")
        if not s:
            continue
        batch.append(s)
        if len(batch) >= _STDIN_BATCH_SIZE:
            _flush_batch(det, batch, mode=mode, top_k=top_k, cands=cands, as_json=args.as_json)
    _flush_batch(det, batch, mode=mode, top_k=top_k, cands=cands, as_json=args.as_json)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    try:
        return _run(argv)
    except BrokenPipeError:
        try:
            sys.stdout.close()
        except OSError:
            pass
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
