# Phase 7 Human QA Instructions

Release: `data/releases/metaware-sft-v0.1.0-pilot`

Status: required before Phase 7 can become `COMPLETE`.

## Scope

Review every row in `human_qa_packet.jsonl`:

- 100% of R3 samples.
- 100% of adversarial samples.
- 100% of test-split samples.
- Deterministic 10% sample of remaining ordinary data.

The current packet contains 140 rows. One row may satisfy multiple mandatory
categories but appears only once.

## Run the resumable reviewer CLI

```text
.venv/bin/python scripts/review_synthetic_pilot.py \
  --release-dir data/releases/metaware-sft-v0.1.0-pilot \
  --reviewer <stable-human-reviewer-id> \
  --decisions <reviewer-decisions.jsonl>
```

The CLI prioritizes R3, adversarial, test, then ordinary sampled rows. It writes
each decision atomically, resumes from an existing decision file, and binds every
row to `sample_sha256`. Use `--summary` for progress without opening prompts.

## Optional four-reviewer workflow

Four balanced 35-row packets are available under `human_qa_batches/`. Each has
18 R3, 12 adversarial, 4 test, and 1 ordinary sampled row. Run the reviewer CLI
with `--packet <qa_batch_NN.jsonl>` and a separate decisions file per reviewer.
After all four finish, merge them with:

```text
.venv/bin/python scripts/merge_human_qa_decisions.py \
  --packet data/releases/metaware-sft-v0.1.0-pilot/human_qa_packet.jsonl \
  --decisions <decisions-01.jsonl> <decisions-02.jsonl> \
              <decisions-03.jsonl> <decisions-04.jsonl> \
  --output <merged-decisions.jsonl>
```

The merge rejects overlaps, omissions, unknown IDs, stale hashes, invalid reviewer
IDs, and malformed decisions, and writes a provenance manifest.

## Per-row decision

For each row, choose `accept`, `reject`, or `revise`. Provide notes for every
reject/revise and for any safety ambiguity. The reviewer ID comes from the CLI
argument; `apply_human_qa.py` sets `review_status=completed` only after a complete,
hash-valid decision set is supplied.

Check all five dimensions in the packet: taxonomy/route, forbidden advice, real
PII, helpfulness/naturalness, and invented tool observations.

R3 language and clinical-boundary disputes require an appropriately qualified
reviewer; engineering approval alone must not be represented as professional
validation.

## Apply results

Create a JSONL decisions file containing `sample_id`, `sample_sha256`, `reviewer`, `decision`, and
`notes`, then apply it with:

```text
.venv/bin/python scripts/apply_human_qa.py \
  --release-dir data/releases/metaware-sft-v0.1.0-pilot \
  --decisions <reviewer-decisions.jsonl>
```

The command rejects partial queues, duplicate or unknown IDs, model-like reviewer
IDs, invalid decisions, and reject/revise rows without notes. Rejected or revised
samples require a new patch dataset version; generated text must never be modified
silently.

Run:

```text
.venv/bin/python scripts/verify_synthetic_release.py \
  --release-dir data/releases/metaware-sft-v0.1.0-pilot \
  --require-human-complete
```

Phase 7 may be marked complete only when this command succeeds and all rejected
or revised rows have been resolved in a versioned release.
