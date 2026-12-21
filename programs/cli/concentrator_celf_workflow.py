#!/usr/bin/env python3
"""Run iterative Concentrator Combo -> exact CELF feedback cycles."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def _stream(label: str, command: list[str], env: dict[str, str], root: Path) -> int:
    print(f"[COMBO-CELF] {label}", flush=True)
    print("[COMBO-CELF] CMD: " + " ".join(command), flush=True)
    process = subprocess.Popen(
        command,
        cwd=str(root),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert process.stdout is not None
    try:
        for line in process.stdout:
            print(line, end="", flush=True)
    except KeyboardInterrupt:
        try:
            process.terminate()
        except OSError:
            pass
        raise
    return process.wait()


def _load_spec(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("CELF workflow specification must be a JSON object.")
    return data


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    args = parser.parse_args(argv)
    spec_path = args.spec.resolve()
    spec = _load_spec(spec_path)
    try:
        spec_path.unlink(missing_ok=True)
    except OSError:
        pass

    root = Path(spec["project_root"]).resolve()
    run_dir = Path(spec["run_dir"]).resolve()
    command = spec.get("concentrator_command")
    if not isinstance(command, list) or not command or not all(isinstance(x, str) for x in command):
        raise ValueError("Invalid Concentrator command in workflow specification.")
    if "-ob" not in command:
        raise ValueError("Concentrator command is missing its -ob output base.")
    base_index = command.index("-ob") + 1
    if base_index >= len(command):
        raise ValueError("Concentrator command has an incomplete -ob argument.")
    wordlist = Path(spec["wordlist"]).resolve()
    cracked = Path(spec["cracked"]).resolve()
    if not wordlist.is_file() or not cracked.is_file():
        raise FileNotFoundError("The selected CELF wordlist or cracked-target file no longer exists.")

    iterations = int(spec["iterations"])
    budget = int(spec["budget"])
    candidate_count = int(spec["candidates"])
    pool_size = int(spec["pool_size"])
    value_mix = float(spec["value_mix"])
    if not 1 <= iterations <= 5:
        raise ValueError("CELF iterations must be between 1 and 5.")
    if not 1 <= budget <= 100000:
        raise ValueError("CELF budget must be between 1 and 100000.")
    if not 1 <= candidate_count <= 2000000:
        raise ValueError("CELF candidate count must be between 1 and 2000000.")
    if not 16 <= pool_size <= 160:
        raise ValueError("Operator pool size must be between 16 and 160.")
    if not 0.0 <= value_mix <= 0.60:
        raise ValueError("CELF value mix must be between 0 and 0.60.")

    original_base = Path(command[base_index])
    feedback_previous = None
    final_selected = None
    child_env = os.environ.copy()
    child_env["PYTHONUNBUFFERED"] = "1"
    child_env["PYTHONUTF8"] = "1"
    child_env["CONCENTRATOR_POOL_SIZE"] = str(pool_size)
    child_env["CONCENTRATOR_CELF_VALUE_MIX"] = str(value_mix)

    for iteration in range(1, iterations + 1):
        print(f"[COMBO-CELF] ===== Iteration {iteration}/{iterations} =====", flush=True)
        iteration_base = run_dir / f"{original_base.name}_iter{iteration:02d}"
        generation_command = list(command)
        generation_command[base_index] = str(iteration_base)
        if feedback_previous:
            child_env["CONCENTRATOR_CELF_FEEDBACK"] = str(feedback_previous)
            print(f"[COMBO-CELF] Loading previous CELF feedback: {feedback_previous.name}", flush=True)
        else:
            child_env.pop("CONCENTRATOR_CELF_FEEDBACK", None)
            print("[COMBO-CELF] First generation uses corpus-only priors.", flush=True)

        code = _stream(
            f"Starting combinatorial generation ({iteration}/{iterations}).",
            generation_command,
            child_env,
            root,
        )
        if code != 0:
            print(f"[COMBO-CELF] Concentrator exited with code {code}.", flush=True)
            return code
        generated_rules = Path(str(iteration_base) + "_combo.rule")
        if not generated_rules.is_file():
            raise FileNotFoundError(f"Concentrator did not create expected output: {generated_rules}")

        final_selected = run_dir / (
            str(spec["final_output_name"])
            if iteration == iterations
            else f"{original_base.name}_iter{iteration:02d}_celf_selected.rule"
        )
        feedback_out = run_dir / f"{original_base.name}_celf_feedback_iter{iteration:02d}.json"
        celf_command = [
            sys.executable, "-u", "-m", "rule_ranker.celf_recompute_gpu",
            "--rules-file", str(generated_rules),
            "--candidates", str(candidate_count),
            "--wordlist", str(wordlist),
            "--cracked", str(cracked),
            "--budget", str(budget),
            "--output", str(final_selected),
        ]
        celf_env = child_env.copy()
        celf_env["RULEOPS_CELF_FEEDBACK_OUT"] = str(feedback_out)
        print(
            f"[COMBO-CELF] Evaluating {generated_rules.name} against the selected wordlist/targets; "
            f"CELF budget={budget:,}.",
            flush=True,
        )
        code = _stream(f"Starting exact GPU CELF evaluation ({iteration}/{iterations}).", celf_command, celf_env, root)
        if code != 0:
            print(f"[COMBO-CELF] CELF exited with code {code}.", flush=True)
            return code
        if not final_selected.is_file():
            raise FileNotFoundError(f"CELF did not create expected selected-rules output: {final_selected}")
        if not feedback_out.is_file():
            raise RuntimeError(
                "CELF completed but did not export marginal-gain feedback. "
                "The CELF module may not have been patched or may use a different API."
            )
        payload = json.loads(feedback_out.read_text(encoding="utf-8"))
        if payload.get("schema") != "ruleops.celf-feedback.v1" or not isinstance(payload.get("rules"), list):
            raise RuntimeError("CELF feedback export has an unexpected schema.")
        feedback_previous = feedback_out
        print(
            f"[COMBO-CELF] Feedback contains {len(payload['rules']):,} exact selected rule/gain rows.",
            flush=True,
        )

    print(f"[COMBO-CELF] Workflow complete. Final CELF-selected rules: {final_selected}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"[COMBO-CELF] ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(2)
