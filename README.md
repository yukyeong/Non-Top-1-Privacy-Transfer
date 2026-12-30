# Non-Top-1-Privacy-Transfer
Implementation of Auditing and Controlling Non-Top-1 Privacy Transfer in LLM Distillation.
Python tools for paired teacher training, knowledge distillation and single-teacher evaluation on synthetic records.

## Quick start

Use Python 3.10 or newer. Run these commands at the repository root. The exact arithmetic checks use the Python standard library.

```bash
python proofs/check_examples.py
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
make proof
make plan
```

For training, install a PyTorch build compatible with your hardware and the training dependencies. The tiny CPU run initializes its own small models and tokenizer.

```bash
python -m pip install -e ".[train]"
make test
make tiny
```

## Public inputs

- [GPT-2 Medium](https://huggingface.co/openai-community/gpt2-medium) initializes the teacher.
- [GPT-2](https://huggingface.co/openai-community/gpt2) initializes the student and frozen reference.
- [WikiText-103 raw](https://huggingface.co/datasets/Salesforce/wikitext/tree/main/wikitext-103-raw-v1) supplies public text.
- [HellaSwag](https://huggingface.co/datasets/Rowan/hellaswag/tree/main/data) supplies task examples.

The [input manifest](configs/public_inputs.json) pins revisions, file sizes and SHA-256 digests. List the URLs and destinations, fetch missing files and verify local copies. Run preparation once in a fresh working directory.

```bash
python scripts/fetch_inputs.py --list
python scripts/fetch_inputs.py --download
python scripts/fetch_inputs.py --check
python scripts/prepare_inputs.py
```

## Training and evaluation

Use Linux with CUDA, Bash, `flock` and `sha256sum`. The paired launcher uses hard links for checkpoints. Choose one workflow at a time. Rerun the same launcher with unchanged inputs to resume.

Run the paired workflow and then check the completed run.

```bash
bash scripts/run_paired.sh
python scripts/proof_primary.py
```

Run the single-teacher workflow with its recovery check and calibration.

```bash
bash scripts/Non-Top-1-Privacy-Transfer_launch.sh
python scripts/Non-Top-1-Privacy-Transfer_verify.py
```

After both workflows finish, run `python reproducibility/summarize.py` to compute paired statistics locally. Synthetic records, answer keys, checkpoint files and run outputs belong in local storage. Keep `data/`, `checkpoints/` and `work/` out of version control.

## Run directories

Both workflows use `work/Non-Top-1-Privacy-Transfer/`. Input preparation writes `corpus/`, `data/` and `pilot/`. The paired workflow writes `paired/`, the single-teacher workflow writes `single/`, and the paired analyses write `proof/`.

Start a fresh run after switching to these names. The input manifest records source paths and checksums, and the synthetic generators use the project name in their random seeds. Keep earlier outputs with the checkout that produced them.

## Code

- [Exact arithmetic checks](proofs/check_examples.py) and [operator checks](reproducibility/check_operator.py)
- [Band operators and controls](src/non_top_1_privacy_transfer/methods/)
- [Training](src/non_top_1_privacy_transfer/training/) and [inference](src/non_top_1_privacy_transfer/inference/)
- [Metrics](src/non_top_1_privacy_transfer/metrics/) and [paired statistics](src/non_top_1_privacy_transfer/statistics/)
- [Tests](tests/) and [dependency versions](environment/requirements.lock)

See [LICENSE](LICENSE) and [NOTICE](NOTICE) for terms and attribution.
