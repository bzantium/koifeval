# Copyright 2023 The Google Research Authors.
# Korean adaptation Copyright 2025 the IFEval-Ko authors and contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CLI entry point for running Korean IFEval over a jsonl file."""

import argparse
import logging
import os

from koifeval.evaluation_lib import (
    read_prompt_list,
    read_prompt_to_response_dict,
    test_instruction_following_loose,
    test_instruction_following_strict,
    write_outputs,
)

LOG = logging.getLogger("koifeval")


def evaluation_main(input_data, input_response_data, output_dir):
    """Run strict + loose IFEval-Ko over a jsonl file and write per-mode results."""
    inputs = read_prompt_list(input_data)
    prompt_to_response = read_prompt_to_response_dict(input_response_data)

    for func, output_file_name in [
        (test_instruction_following_strict, "eval_results_strict"),
        (test_instruction_following_loose, "eval_results_loose"),
    ]:
        LOG.info("Generating %s...", output_file_name)
        outputs = []
        for inp in inputs:
            outputs.append(func(inp, prompt_to_response))
        follow_all_instructions = [o.follow_all_instructions for o in outputs]
        accuracy = sum(follow_all_instructions) / len(outputs)
        LOG.info("Accuracy: %f", accuracy)

        output_path = os.path.join(output_dir, output_file_name + ".jsonl")
        write_outputs(output_path, outputs)
        LOG.info("Generated: %s", output_path)


def main():
    parser = argparse.ArgumentParser(description="Run Korean IFEval over a jsonl file.")
    parser.add_argument("--input_data", required=True, help="Path to input prompts jsonl.")
    parser.add_argument(
        "--input_response_data", required=True, help="Path to model response jsonl (may equal --input_data)."
    )
    parser.add_argument("--output_dir", required=True, help="Directory for eval_results_{strict,loose}.jsonl.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    os.makedirs(args.output_dir, exist_ok=True)
    evaluation_main(args.input_data, args.input_response_data, args.output_dir)


if __name__ == "__main__":
    main()
