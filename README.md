# Six-language Anagram for multilingual authorship detection

[AIGCTrustDetect 2027 at COLING](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track1) · Shared Task 1 · [Technical report](technical_report.pdf) · [Training details](TRAINING.md) · [Trained weights](https://github.com/CoderBak/coling-2027-track1/releases/tag/v1.0)

This repository reproduces the Track 1 predictions from the released checkpoints. A Qwen3.5-35B-A3B-Base text model first learned to locate edits using the [Anagram recipe](https://anagram.cal-data-audit.org/#training-anagram). We then trained it to classify one document at a time. The only input to the classifier is the document text.

| Label | Writing process |
|---:|---|
| 0 | Human-written |
| 1 | LLM-generated |
| 2 | Human draft refined by an LLM |

## Set up the environment

The reference environment uses Linux x86-64, Python 3.12, PyTorch 2.14.0 with CUDA 13.0, and a BF16-capable NVIDIA H100 with 80 GB of memory. Use one GPU per process. Allow around 80 GB of free disk space for the base model and adapters, plus storage for Python dependencies. For longer texts, memory use depends on the number of tokens.

```bash
git clone https://github.com/CoderBak/coling-2027-track1.git
cd coling-2027-track1
git checkout v1.1
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
```

## Fetch and verify the model

```bash
python download.py
python predict.py --base base --verify-only
```

The downloader fetches the pinned [Qwen3.5-35B-A3B-Base text model](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base/tree/0f0813072d2358973511097385626f21fcb6d422) into `base/` and the two safetensors files from the GitHub release into `weights/`. The verification step checks the SHA-256 digests in [model.json](model.json), constructs the model on the meta device and checks the parameter shapes without allocating GPU memory. Reading all base shards may take several minutes.

If you already have the exact Qwen snapshot, run `python download.py --adapters-only` and replace `--base base` with the local snapshot path in both commands. The classifier runs offline once the files are in place.

## Reproduce predictions

Obtain `testp2.json` from the [organizers’ Phase 2 release](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/tag/task1-phase2-v1). Run this command from the repository root, with the input in the current directory or with its full path.

```bash
CUDA_VISIBLE_DEVICES=0 python predict.py --base base --input testp2.json --output prediction.json
```

The input is a UTF-8 JSON array. Each record needs a unique string or integer `id` and a nonempty string `text`. Only the text enters the classifier. Output records contain the original `id` and an integer `label`, in input order. Choose a new output path for each run. The first run may spend time compiling CUDA kernels.

## Model and inference

The [inference source](predict.py) loads the text tower in BF16. It merges the segment, Repeat2 and boundary-crop LoRA stages from `anagram.safetensors` in order at ranks 16, 16 and 8. It then attaches the rank-16 document adapter and the trained classifier from `paired.safetensors`. The weights include the results of training on the organizer’s Arabic, Chinese, English, French, German and Portuguese data and augmentations derived from those data.

Each text is normalized to Unicode NFC with whitespace collapsed. The tokenizer uses no truncation and the runner appends the end token. The classifier takes the normalized mean of the final content states and the normalized end-token state. It concatenates them and selects the largest of the three class logits. The technical report specifies the training stages and objectives. Reproduction starts from the published checkpoints.

## Training materials

The [training notes](TRAINING.md) describe the [official training set](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/tag/task1-training-v1), the augmentations, weak labels, optimizer and objectives. The [training directory](training/) contains the multilingual prompt builders, edit alignment, paired sampling, loss functions and aggregate counts. Run the following CPU checks after setup. They require no weights or competition data.

```bash
python -m training.check
```

These components document the training calculations. Rebuilding the original corpus and retraining the entire model would require additional generation records and infrastructure. The released model runs without any of those materials. Download task data from the organizers under the [competition rules](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track1#rules).

## Versions

The [v1.1 report](technical_report.pdf) and training materials describe the same inference implementation and checkpoints as [v1.0](https://github.com/CoderBak/coling-2027-track1/tree/v1.0). The [original report](https://github.com/CoderBak/coling-2027-track1/blob/v1.0/technical_report.pdf) remains available at that tag. Use the [v1.0 model files](https://github.com/CoderBak/coling-2027-track1/releases/tag/v1.0) for both versions.

## Acknowledgments

Parts of the inference and training implementations are adapted from [Anagram](https://github.com/cal-data-audit/anagram). See the [Anagram notice](notices/Anagram-MIT.txt) and [Qwen base model license](notices/Qwen-Apache-2.0.txt). The official datasets are available from the organizers under their competition terms.
