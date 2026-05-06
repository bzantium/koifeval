# koifeval

Korean adaptation of the IFEval instruction-following benchmark.

This package is a port and refactor of:
- [google-research/instruction_following_eval](https://github.com/google-research/google-research/tree/master/instruction_following_eval) (original IFEval, Apache-2.0)
- [allganize/IFEval-Ko](https://huggingface.co/datasets/allganize/IFEval-Ko) (Korean adaptation for `lm-evaluation-harness`)

It exposes the same `evaluation_main` CLI surface as the original IFEval so it
can be used as a drop-in evaluator for Korean LLM responses.

## Install

```bash
pip install koifeval
```

Or install directly from this repo:

```bash
pip install git+https://github.com/bzantium/koifeval.git
```

## Usage

Each line of the input jsonl must contain `key`, `prompt`, `instruction_id_list`,
and `kwargs` (matching the IFEval-Ko dataset schema). The response jsonl must
contain `prompt` and `response`.

```bash
python -m koifeval.evaluation_main \
  --input_data=prompts.jsonl \
  --input_response_data=responses.jsonl \
  --output_dir=./out
```

This writes `eval_results_strict.jsonl` and `eval_results_loose.jsonl` to
`--output_dir`.

The `koifeval` console script is equivalent:

```bash
koifeval --input_data=prompts.jsonl --input_response_data=responses.jsonl --output_dir=./out
```

## Library use

```python
from koifeval.evaluation_main import evaluation_main

evaluation_main(
    input_data="prompts.jsonl",
    input_response_data="responses.jsonl",
    output_dir="./out",
)
```

## License

Apache-2.0. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) for attribution.
