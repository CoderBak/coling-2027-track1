# Training the six-language Track 1 classifier

Our classifier uses the text backbone of Qwen3.5-35B-A3B-Base and four trained LoRA adapters stored in two files. The [Anagram training recipe](https://anagram.cal-data-audit.org/#training-anagram) informed our span objectives, repeated windows and boundary crops. For this task we trained our own adapters and a three-class document head. Inference needs only the original text, the base model and the two adapter files. The augmentation models ran during training data preparation. Inference runs offline after the weight download.

## What the model learned from

All task examples came from the organizers’ [training release](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/tag/task1-training-v1) or transformations of its human drafts. We grouped exact and near-duplicate examples into source families before partitioning. For near duplicates, we used a Jaccard similarity threshold of 0.80 on sets of normalized character 13-grams. We kept connected groups together.

The document training partition contained 2,240 triples per language across Arabic, Chinese, English, French, German and Portuguese. Each triple contained a human draft, an independently generated document and a revision. The span and document stages reused training families, so their example counts overlap.

| Training stage | Source material | Supervision |
|---|---|---|
| Span detection | 12,000 human drafts from 11,604 families, plus 56,011 derived texts | Estimated origin of text spans and the share of AI writing in each window |
| Document classification | 13,440 official triples from 13,003 families, totaling 40,320 texts | Official document labels, token targets from alignments and paired excerpts |

## How we generated the span examples

We sampled 2,000 human drafts per language from the training partition. We asked 15 models for candidate instructions without showing them the drafts. A different model reviewed the proposed instructions. We removed repeated wording and near duplicates. For each language and operation we selected 55 fitting instructions after review and deduplication. The 14 operations across six languages gave 4,620 fitting instructions. We assigned writers separately from instruction authors. For a given draft we assigned the same writer to its main revision and its independent generation, using separate calls so the writer received different evidence.

| Example type | What the writer saw or did | Retained texts |
|---|---|---:|
| Human original | Supplied draft, unchanged | 12,000 |
| Main revision | Revise the draft for fluency, structure, style, brevity or more extensive rewriting | 11,729 |
| Additional revision | Proofread, polish, change a local excerpt, revise twice, restyle or rebuild | 11,644 |
| Source-grounded response | Explain, digest or expand source content, or continue a prefix | 11,243 |
| Independent generation | Write from a checked brief without access to the original prose | 11,289 |
| Short opening and continuation | Continue a human opening without seeing the withheld ending | 10,106 |
| **Total** | | **68,011** |

The [prompt builders](training/prompts.py) show the instruction generation request, the six sets of language-specific output constraints and the prompts for writing and checking briefs. For example, the local editing operation supplied an interior excerpt to the writer. The writer received the requested change, target length, and excerpt. We preserved the surrounding text exactly. For continuations, we withheld the original ending.

Claude Haiku 5.5 prepared the independent writing briefs. A separate call checked each brief against its draft. For two-pass edits we kept the final text and compared it with the original. We filtered responses for language, length, copying, unchanged edits, refusals and unwanted wrappers. A rejected response did not remove other accepted derivatives of the same draft.

### Response writers

These are the configured model identifiers and retained derivatives in the span training set. Intermediate notes and review calls are excluded. The [aggregate counts](training/counts.json) also break down the training set by language and operation. A single text contributes to each applicable breakdown.

| Model identifier | Texts |
|---|---:|
| `deepseek/deepseek-v4-flash-0731` | 6,908 |
| `google/gemini-2.5-flash-lite` | 6,749 |
| `gpt-4o-mini-2024-07-18` | 5,263 |
| `claude-haiku-5-5` | 5,194 |
| `nvidia/nemotron-3.5-lightning` | 4,737 |
| `gpt-4.1-mini-2025-04-14` | 4,131 |
| `z-ai/glm-4.7-flash` | 3,283 |
| `meta-llama/llama-3.3-70b-instruct` | 3,216 |
| `meta-llama/llama-3.1-8b-instruct` | 3,206 |
| `qwen/qwen3-32b` | 2,822 |
| `google/gemma-3-27b-it` | 2,819 |
| `qwen/qwen-2.5-72b-instruct` | 2,806 |
| `mistralai/mistral-small-3.2-24b-instruct` | 2,771 |
| `gpt-4o-2024-08-06` | 1,180 |
| `claude-haiku-4-5-20251001` | 926 |

## How span labels became a document classifier

For revisions and continuations, we compared target clauses with the source available to the writer. Literal matches and character 4-gram Dice scores of at least 0.60 received a human label. A score of at least 0.375 and below 0.60 received an assisted label when the clause was not a literal match. For weaker matches a learned classifier estimated whether the source supported the clause. It combined lexical overlap, multilingual MiniLM embedding similarity, token alignment and BGE reranking features. We fitted the logistic classifier to agreements between GPT-4.1 mini and DeepSeek V4 Flash on training clauses. This source comparison is possible only when preparing the span targets. We masked scores within 0.05 of the 0.72 decision threshold. Outside this band, higher scores indicated assisted writing and lower scores indicated newly generated writing. These weak labels can miss very small changes.

We trained three successive span adapters. The first predicted the share of AI writing. The second added token and mixed-origin supervision on the second copy of a repeated window. The third emphasized windows around transitions in authorship. We used a separate set of 3,791 synthetic texts for checkpoint selection in the latter two stages.

After merging the span adapters we fitted a new document adapter and a three-class head. The first epoch trained on document cross-entropy. The second added token supervision and a paired loss on short excerpts. Given an excerpt, define its score as its refined logit minus its human logit. For a draft excerpt and its lightly edited version, the ranking loss was `softplus(1 + score(draft) - score(edit))`. Each excerpt was scored independently. The target margin was one.

At prediction time, the classifier sees one document and uses the largest of its three logits. Neither the original draft nor a paired excerpt is needed. The [technical report](technical_report.pdf) gives the training schedule, objectives and inference commands. The [reproduction instructions](README.md#reproduce-predictions) start from the released weights. The [official Phase 2 release](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/tag/task1-phase2-v1) supplies the input file.

## Training settings

The backbone used BF16. The trainable adapter parameters and classification heads used FP32. The LoRA scaling factor was two, with alpha twice the rank. We adapted the attention projections, linear attention projections and shared feed-forward projections listed in [predict.py](predict.py). Each span stage merged its retained adapter into the text tower before the next stage.

| Stage | Rank | Epochs run | Epoch retained | Peak adapter rate | Peak head rate |
|---|---:|---:|---:|---:|---:|
| Segment | 16 | 1 | 1 | 0.0001 | 0.0003 |
| Repeat2 | 16 | 3 | 3 | 0.0001 | 0.0003 |
| Boundary crops | 8 | 2 | 1 | 0.00002 | 0.00002 |
| Document | 16 | 2 | 2 | 0.0001 | 0.0003 |

We used a global batch of 32, AdamW with weight decay 0.01 and gradient clipping at norm one. Segment, Repeat2 and document training used betas (0.9, 0.98) and epsilon 0.000001. A linear warmup covered 4% of each of the first two stages and 8% of the two document epochs combined. A cosine decay followed with a floor of 10% of the peak. The crop stage used a fixed learning rate and the AdamW default betas and epsilon. The span seed was 20261119, the crop seed 81377 and the document seed 20261223. We used seed 20261223 for selecting matched passages and 20261224 for varying their surrounding context.

For segment and Repeat2 we sampled windows of up to 512 tokens on a 256-token stride. Each epoch visited each training text once, giving 2,126 updates. For the crop stage we varied the position of a change in provenance within the window. Checkpoint selection used token Macro-F1 on the synthetic selection set, separate from the document task.

### Targets and reduction

* **Span labels** use 0 for human, 1 for assisted and 2 for generated. An ignored token has target −100. For character counts H, A and G, we compute the share bin as `round(14 * (G + 0.5 * A) / (H + A + G))`. If the denominator is zero, we ignore that target. A window is mixed if more than 15% of its labeled tokens fall outside the dominant class. Each head uses cross-entropy averaged over its own supervised targets.
* **Document labels** use 0 for human, 1 for generated and 2 for refined. We align the normalized draft and revision by character edit distance with unit costs. Ties prefer the diagonal, then deletion, then insertion. We mark a substituted or inserted character directly. For a deletion we mark the next surviving position, or the final position at the end. A revision token receives target 2 if its offsets cover any mark and 0 otherwise. Human and generated documents keep their own class at every content token. We ignore end tokens and padding. Token loss is averaged over the content of each document before averaging across documents.
* **Paired excerpts** start with a 128-token revision window containing one to six marked tokens. We require two unchanged, unique eight-token anchors in the draft and a difference in the interior after ignoring case, spacing and punctuation. The corresponding draft interval must be 112–144 tokens long. We extend both excerpts to the same width, up to 224 tokens, keeping the anchors and the light edit. We keep at most one pair per source family. An exact shared 128-token passage, when available, adds an unchanged control to the binary loss.
* **Update schedule** uses 1,260 updates per document epoch. In epoch two the token loss has weight 0.2. We distribute the 1,704 pairs across 284 updates using six pairs per update. For these updates we add the average ranking loss weighted by 0.2 and the average binary cross-entropy weighted by 0.1. Within each pair the binary targets are 0 for the original, 1 for the revision and 0 for the optional control. Only the first two enter the ranking term.

## Checking the training components

Run `python -m training.check` from the repository root after installing the dependencies. This uses CPU tensors and synthetic examples. It checks the aggregate counts, prompt templates, edit traceback, target encoding, loss normalization and gradient direction.

| Component | How to inspect it |
|---|---|
| [Prompt construction](training/prompts.py) | `question("fr", "polish")` builds an instruction-authoring request. `request_text` combines one approved instruction with its material and target length. The functions return strings and make no API calls. |
| [Alignment and paired sampling](training/alignment.py) | `revision_marks` expects the Qwen tokenizer with padding and truncation disabled. `select_pairs` expects ordered training examples with a family key, draft token IDs, revision token IDs and mark vectors. Exclude EOS from these arrays. |
| [Training objectives](training/objectives.py) | `window_targets` expects integer span labels and a three-column character count per token. `span_loss` uses share logits alone in the first stage. `document_loss` and `crop_loss` operate on logits and preserve the full-update denominators when summing microbatches. |

We verified the alignment code against all 13,440 archived training revisions. Given the same token arrays, family assignments and order, the sampling code reproduced the offsets of all 1,704 pairs and 929 controls.

The public inference workflow starts at the frozen checkpoints. The training components document the computations used to create them. Regenerating the original synthetic corpus would also require the accepted model responses and their ordering. We distribute aggregate counts and link to the organizer releases. We keep source texts, derivatives and API transcripts out of this repository.
