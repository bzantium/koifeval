"""Run koifeval over an existing nemo-skills koifeval output.jsonl and verify
that strict/loose results match the embedded `strict_eval`/`loose_eval` fields
produced by the original 1412-line implementation.

Usage:
    python scripts/validate_against_existing.py \
        --existing_output /path/to/eval-results/koifeval/output.jsonl
"""

import argparse
import json
import os
import sys
import tempfile

from koifeval.evaluation_main import evaluation_main


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--existing_output", required=True)
    args = parser.parse_args()

    samples = load_jsonl(args.existing_output)
    print(f"Loaded {len(samples)} samples from {args.existing_output}")

    with tempfile.TemporaryDirectory() as d:
        in_path = os.path.join(d, "in.jsonl")
        out_dir = os.path.join(d, "out")
        os.makedirs(out_dir, exist_ok=True)
        with open(in_path, "w", encoding="utf-8") as f:
            for s in samples:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")

        evaluation_main(in_path, in_path, out_dir)

        new_strict = load_jsonl(os.path.join(out_dir, "eval_results_strict.jsonl"))
        new_loose = load_jsonl(os.path.join(out_dir, "eval_results_loose.jsonl"))

    print(f"Got {len(new_strict)} strict + {len(new_loose)} loose new results")

    by_prompt_strict = {r["prompt"]: r for r in new_strict}
    by_prompt_loose = {r["prompt"]: r for r in new_loose}

    mismatches = {"strict_all": 0, "strict_list": 0, "loose_all": 0, "loose_list": 0}
    examples = {k: [] for k in mismatches}

    for s in samples:
        prompt = s["prompt"]
        old_strict = s["strict_eval"]
        old_loose = s["loose_eval"]
        new_s = by_prompt_strict.get(prompt)
        new_l = by_prompt_loose.get(prompt)
        if new_s is None or new_l is None:
            print(f"WARN: missing new result for prompt key={s.get('key')}")
            continue

        if new_s["follow_all_instructions"] != old_strict["follow_all_instructions"]:
            mismatches["strict_all"] += 1
            if len(examples["strict_all"]) < 3:
                examples["strict_all"].append(s.get("key"))
        if new_s["follow_instruction_list"] != old_strict["follow_instruction_list"]:
            mismatches["strict_list"] += 1
            if len(examples["strict_list"]) < 3:
                examples["strict_list"].append(
                    (s.get("key"), old_strict["follow_instruction_list"], new_s["follow_instruction_list"])
                )
        if new_l["follow_all_instructions"] != old_loose["follow_all_instructions"]:
            mismatches["loose_all"] += 1
            if len(examples["loose_all"]) < 3:
                examples["loose_all"].append(s.get("key"))
        if new_l["follow_instruction_list"] != old_loose["follow_instruction_list"]:
            mismatches["loose_list"] += 1
            if len(examples["loose_list"]) < 3:
                examples["loose_list"].append(
                    (s.get("key"), old_loose["follow_instruction_list"], new_l["follow_instruction_list"])
                )

    n = len(samples)
    print()
    print("=" * 60)
    print(f"PARITY REPORT (n={n})")
    print("=" * 60)
    for k, v in mismatches.items():
        rate = 100 * v / n
        print(f"  {k:14s}: {v:4d} mismatches ({rate:.2f}%)")
    print()
    for k, exs in examples.items():
        if exs:
            print(f"  {k} examples:")
            for e in exs:
                print(f"    {e}")

    new_pstrict = sum(r["follow_all_instructions"] for r in new_strict) / len(new_strict) * 100
    new_ploose = sum(r["follow_all_instructions"] for r in new_loose) / len(new_loose) * 100
    old_pstrict = sum(s["strict_eval"]["follow_all_instructions"] for s in samples) / n * 100
    old_ploose = sum(s["loose_eval"]["follow_all_instructions"] for s in samples) / n * 100
    print()
    print(f"  prompt_strict: old={old_pstrict:.2f}  new={new_pstrict:.2f}")
    print(f"  prompt_loose : old={old_ploose:.2f}  new={new_ploose:.2f}")

    total_mismatch = sum(mismatches.values())
    if total_mismatch == 0:
        print("\n  PASS — exact parity with existing implementation.")
        return 0
    else:
        print(f"\n  FAIL — {total_mismatch} field-level mismatches.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
