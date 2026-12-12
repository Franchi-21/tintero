"""Sweep Qwen4 MTP or DFlash2 policies against greedy single-token decoding.

Pass one comma-separated token ID file per prompt. Each configuration uses a
fresh native process. The first run of each prompt is included in the output.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def generate(proc, prompt, length):
    proc.stdin.write(f"GEN {length} temperature=0 seed=42 {prompt}\n")
    proc.stdin.flush()
    tokens = []
    for line in proc.stdout:
        if line.startswith("T "):
            tokens.append(int(line.split()[1]))
        elif line.startswith("ERR"):
            raise RuntimeError(line.strip())
        elif line.startswith("DONE "):
            fields = line.split()
            if len(fields) < 9 or int(fields[1]) != len(tokens) or int(fields[2]) != prompt.count(",") + 1:
                raise RuntimeError(f"incomplete request: {line}")
            if int(fields[8]):
                raise RuntimeError("unexpected prefix reuse")
            elapsed = float(fields[4])
            accepted, offered = map(int, fields[6:8])
            return dict(tokens=tokens, generated=len(tokens), finish=fields[5],
                        prompt_ms=float(fields[3]), decode_ms=elapsed,
                        tok_s=(len(tokens) - 1) * 1000 / elapsed if elapsed > 0 else None,
                        accepted=accepted, offered=offered,
                        accepted_per_ms=accepted / elapsed if elapsed > 0 else None)
    raise RuntimeError("engine exited before DONE")


def first_mismatch(reference, tokens):
    for i, (a, b) in enumerate(zip(reference, tokens), 1):
        if a != b:
            return i
    if len(reference) != len(tokens):
        return min(len(reference), len(tokens)) + 1
    return None


def run(args, prompts, steps, threshold, reference):
    env = dict(os.environ, TINTERO_QWEN4_MTP=str(int(steps != 0)),
               TINTERO_QWEN4_MTP_STEPS=str(max(1, steps)), TINTERO_QWEN4_MTP_MIN_P=str(threshold),
               TINTERO_QWEN4_PREFIX="0", TINTERO_QWEN4_SUFFIX_DRAFT="0",
               TINTERO_QWEN4_EXPERT_PROFILE="0", TINTERO_SPEC_METRICS="1")
    cmd = [str(args.engine.resolve()), "--model", str(args.model), "--max-context", str(args.context), "--serve"]
    mode = "reference" if not steps else "dflash" if args.dflash else "mtp"
    if mode == "dflash":
        env["TINTERO_QWEN4_DRAFT_N"] = str(steps)
        cmd.extend(["--draft", str(args.dflash)])
    ok = True
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env) as proc:
        try:
            info = {}
            for line in proc.stdout:
                if line.startswith("INFO "):
                    info.update(item.split("=", 1) for item in line.split() if "=" in item)
                if line.startswith("READY"):
                    break
            else:
                raise RuntimeError("engine exited before READY")
            if steps and info.get(mode) != "1":
                raise RuntimeError(f"requested {mode} head is inactive")
            for rep in range(args.repeat):
                for name, prompt in prompts.items():
                    result = generate(proc, prompt, args.length)
                    if not result["tokens"] or (not steps and result["offered"]):
                        raise RuntimeError("invalid generation or unexpected drafts in the reference")
                    if steps and result["generated"] > 2 and not result["offered"]:
                        raise RuntimeError("no drafts offered")
                    mismatch = first_mismatch(reference.setdefault(name, result["tokens"]), result["tokens"])
                    ok &= mismatch is None
                    print(json.dumps(dict(prompt=name, repeat=rep, mode=mode, steps=steps,
                                          min_p=threshold if mode == "mtp" else None,
                                          first_mismatch=mismatch, **result)), flush=True)
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            if proc.wait(timeout=60):
                raise RuntimeError("engine exited with an error")
        finally:
            if proc.poll() is None:
                proc.terminate()
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("prompts", type=Path, nargs="+")
    parser.add_argument("--steps", type=int, nargs="+", choices=range(1, 8), default=[3, 5, 7])
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument("--min-p", type=float, nargs="+", default=[0.55])
    policy.add_argument("--dflash", type=Path, help="DFlash2 GGUF to sweep instead of embedded MTP")
    parser.add_argument("--length", type=int, default=256)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--context", type=int, default=131072)
    args = parser.parse_args()
    if args.length < 3 or args.repeat < 1 or any(not 0 <= p <= 1 for p in args.min_p):
        parser.error("length must be >=3, repeat >=1 and thresholds in [0,1]")
    prompts = {}
    for path in args.prompts:
        ids = [int(x) for x in path.read_text().strip().split(",")]
        if len(ids) + args.length > args.context or min(ids) < 0:
            parser.error(f"invalid token or context exceeded in {path}")
        prompts[str(path)] = ",".join(map(str, ids))
    reference = {}
    ok = run(args, prompts, 0, 0, reference)
    for steps in args.steps:
        for threshold in args.min_p:
            ok &= run(args, prompts, steps, threshold, reference)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
