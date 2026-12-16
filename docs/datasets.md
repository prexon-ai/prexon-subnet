# Datasets

Every GPU session draws new prompts at random from three large, pinned public datasets.
There is no prompt bank to learn: a session builds 2,000 prompts from a few files picked
out of thousands, and every head and reference in the session gets exactly the same ones.

## Sources

| Category | Dataset | Drawn from | Size |
| --- | --- | --- | --- |
| chat | [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) | Web pages, mostly sentences | 27,468 files |
| code | [The Stack (dedup)](https://huggingface.co/datasets/bigcode/the-stack-dedup) | Source files in 20 programming languages | 1,429 files |
| math | [FineMath](https://huggingface.co/datasets/HuggingFaceTB/finemath) (`finemath-3plus`) | Maths web pages | 128 files |

Each prompt is one row under a request from its category's list, such as "Summarize this
in a few sentences.", "Review this code and point out bugs or risky parts." or "Solve the
problem in this text step by step." Code is shown as a code block. The datasets, their
revisions, folders and request lists are in `competitions/shared.json`.

Rows that make poor prompts are skipped, never cut:

- Chat and maths: pages whose text is mostly menus, link lists or tables (less than half
  of it in lines of eight or more words).
- Code: minified or data files (a line over 1,000 characters, or under a quarter letters
  and digits).
- Anything that looks like a leaked key or token.

Every head and reference generates live with the target; dataset text is only the input.

The Stack is gated. To draw prompts yourself (`prexon-evaluate`), accept its terms at
https://huggingface.co/datasets/bigcode/the-stack-dedup with the account of your
`HF_TOKEN`, and give a fine-grained token read access to public gated repositories.

## Mix

A session's prompts follow these percentages by category and length (set in
`competitions/shared.json`):

| % of prompts | short | medium | long | total |
| --- | --- | --- | --- | --- |
| chat | 15 | 15 | 20 | 50 |
| code | 10 | 10 | 10 | 30 |
| math | 7 | 7 | 6 | 20 |
| total | 32 | 32 | 36 | 100 |

Lengths count the chat template's tokens:

| Length | Input tokens |
| --- | --- |
| short | 1–512 |
| medium | 513–2048 |
| long | 2049–6144 |

The template is the target's, with the competition's `chat_template_kwargs` (for Qwen4,
`{"reasoning_effort": "xhigh"}`) and remote code disabled. A row is drawn into the first
length it fits whose share is not yet full. A session fails, and is retried, rather than
quietly change the shares.

Each workload needs at least `min_unique_prompts` (64) requests. A workload never repeats
a prompt, and every head in a session serves the same prompts, so heads are compared
prompt by prompt.

## How a session's prompts are chosen

1. When a session starts, the validator freezes which submissions are in it.
2. It records the latest finalized block as the cutoff, then waits until the next block
   is finalized.
3. That block's hash, the subnet and the competition's profile form the seed.
4. The seed picks the files (one FineWeb file, four Stack files, one FineMath file), the
   order their rows are read in and each row's request. The validator downloads the
   files (about 3.5 GB), tokenizes rows until every share is full, deletes the files, and
   saves the result as the session's plan before any GPU is rented. This takes a minute
   or two on a CPU.

Nobody can know the prompts before the submissions are frozen, and anyone can recompute
the seed from the chain. Only the selected prompts' token IDs go to the GPU.

`prexon-evaluate` uses `--seed` (default `42`) instead of a chain block, and draws the
same way (`uv sync --frozen --extra datasets`). With a finished session's seed, or its
prompts link (`--prompts`), it draws that session's prompts again.

## After a session's first verdict

Once a session has decided its first head, the validator publishes where its prompts
came from at
`https://s3.hippius.com/prexon-public/prompts/<sha256>.json`; the dashboard links it from
each evaluation, with the seed block. It holds:

- `plan`: the SHA-256 of the session's plan, the `dataset_plan_digest` in the session's
  [ledger records](api.md).
- `seed`, derived from the session's seed block and profile (the round context in those
  records). `prexon-evaluate --seed` or `--prompts` draws the same plan with it; see
  [evaluation](evaluation.md#a-sessions-prompts).
- `prompts`: each prompt's `id` (SHA-256 of its token IDs as compact JSON), category,
  length bucket and `origin`: the dataset, revision, file and row it was built from, and
  which request of its category's list it was given.
- `workloads`: which prompts each workload served, in order, by `id`.

The text itself is not republished: it belongs to the pages' and files' authors under
each dataset's licence. To read a prompt, fetch its row:

```python
import json, urllib.request
from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

published = json.load(
    urllib.request.urlopen("https://s3.hippius.com/prexon-public/prompts/<sha256>.json")
)
origin = published["prompts"][0]["origin"]
path = hf_hub_download(
    origin["repo_id"], origin["file"], repo_type="dataset", revision=origin["revision"]
)
print(pq.read_table(path).to_pylist()[origin["row"]])
```

The next session draws other files with a new seed, so a published session gives no head
an advantage.
