# Datasets

Every GPU session draws new prompts at random from twelve pools of large, pinned public datasets:
real conversations people had with chatbots, documents under requests people really made,
instruction sets, maths questions and agent and tool-calling sessions. There is no prompt
bank to learn: a session builds 2,000 prompts from a few files picked out of hundreds, and
every head and reference in the session gets exactly the same ones.

Each dataset's prompts come from at least three files picked at random, and no file gives
more than its share (a third of the dataset's prompts with three files): when a file runs
short, a spare file fills in. One file's style cannot then decide a session.

## Sources

| Family | Category | Dataset | Prompts are |
| --- | --- | --- | --- |
| chat | wildchat | [WildChat-4.8M](https://huggingface.co/datasets/allenai/WildChat-4.8M) | Real chatbot conversations, cut after a user turn; toxic ones skipped |
| chat | arena | [Arena human preference 140k](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-140k) | Real chatbot conversations; those with images skipped |
| documents | web | [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) | Web pages under a text request |
| documents | multilingual | [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) (test split, 21 languages) | Web pages under a text request |
| documents | code | [The Stack (dedup)](https://huggingface.co/datasets/bigcode/the-stack-dedup) | Source files in 20 languages under a code request |
| documents | math | [FineMath](https://huggingface.co/datasets/HuggingFaceTB/finemath) (`finemath-3plus`) | Maths pages under a maths request |
| instructions | infinity | [Infinity-Instruct](https://huggingface.co/datasets/BAAI/Infinity-Instruct) (`7M`, FLAN rows skipped) | Instruction conversations |
| instructions | infinity-gen | Infinity-Instruct (`Gen`) | Instruction conversations |
| instructions | orca | [orca-agentinstruct-1M-v1-cleaned](https://huggingface.co/datasets/mlabonne/orca-agentinstruct-1M-v1-cleaned) | Instruction conversations |
| maths | webinstruct | [WebInstructSub](https://huggingface.co/datasets/TIGER-Lab/WebInstructSub) | One question each |
| agents | agenttrove | [AgentTrove](https://huggingface.co/datasets/open-thoughts/AgentTrove) | Terminal agent sessions, cut after a turn |
| agents | toolmind | [ToolMind](https://huggingface.co/datasets/Nanbeige/ToolMind) (`open_datasets`) | Tool-calling conversations with their tools, cut after a user or tool turn |

**Conversations** are cut after one of their user or tool turns, picked at random, so a
prompt can be the first question or the tenth. Earlier answers stay as they were written,
without any reasoning their model wrote before them. Tool definitions go to the chat
template as tools.

**Documents** are shown under a request: about 530 text requests and 310 code requests
people sent to chatbots with a pasted document ("summarize this text", "explain this code
line by line"), mined from WildChat and Arena and kept only where they fit any document,
and ten maths requests. A request that says "above" comes after the document. Code is
shown as a code block. Documents that make poor prompts are skipped, never cut:

- Text and maths: pages whose text is mostly menus, link lists or tables (less than half
  of it in lines of eight or more words).
- Code: minified or data files (a line over 1,000 characters, or under a quarter letters
  and digits).
- Anything that looks like a leaked key or token.

**Scripts are capped.** Many rows of these datasets were written by bots or tools from
one script. Rows whose first user message starts with the same 100 characters (for
AgentTrove, rows of the same task) share a template, and a template is drawn about as
often as five rows would be: a row of a template with `n` rows is drawn with probability
`5 / n`. The counts of every template with more than five rows are committed in
`competitions/templates/<category>.json`, pinned by their hash in
`competitions/shared.json`; `python -m evaluation.datasets.templates` recounts them.

**Reasoning varies.** Each prompt gets one of the target's reasoning efforts at random:
off, high or xhigh for chat, documents and instructions; high or xhigh for maths and
agents.

Every head and reference generates live with the target; dataset text is only the input.

The Stack and Infinity-Instruct are gated. To draw prompts yourself (`prexon-evaluate`),
accept their terms at https://huggingface.co/datasets/bigcode/the-stack-dedup and
https://huggingface.co/datasets/BAAI/Infinity-Instruct with the account of your
`HF_TOKEN`, and give a fine-grained token read access to public gated repositories.

## Mix

A session's prompts follow these percentages (set in `competitions/shared.json`):

| Family | % | Categories |
| --- | --- | --- |
| chat | 30 | wildchat 27, arena 3 |
| documents | 25 | web 8, multilingual 5, code 8, math 4 |
| instructions | 25 | infinity 15, infinity-gen 5, orca 5 |
| maths | 10 | webinstruct 10 |
| agents | 10 | agenttrove 8, toolmind 2 |

Conversations and questions keep the length they have, up to 6,144 input tokens.
Documents fill length shelves, counted in the chat template's tokens:

| Category | short (1–512) | medium (513–2048) | long (2049–6144) |
| --- | --- | --- | --- |
| web | 3 | 3 | 2 |
| multilingual | 2 | 2 | 1 |
| code | 3 | 3 | 2 |
| math | 2 | 1 | 1 |

The template is the target's, with remote code disabled. A document is drawn into the
first length it fits whose share is not yet full. A session fails, and is retried, rather
than quietly change the shares.

Each workload needs at least `min_unique_prompts` (64) requests. A workload never repeats
a prompt, and every head in a session serves the same prompts, so heads are compared
prompt by prompt, and family by family (see [scoring](scoring.md#score)).

## How a session's prompts are chosen

1. When a session starts, the validator freezes which submissions are in it.
2. It records the latest finalized block as the cutoff, then waits until the next block
   is finalized.
3. That block's hash, the subnet and the competition's profile form the seed.
4. The seed picks the files (three or four of each dataset, and up to four spares used
   only if those run short), the order their rows are read
   in, and each row's request, cut and reasoning effort. The validator downloads the
   files (about 8 GB), tokenizes rows until every share is full, deletes the files, and
   saves the result as the session's plan before any GPU is rented. This takes a few
   minutes on a CPU.

Nobody can know the prompts before the submissions are frozen, and anyone can recompute
the seed from the chain. Only the selected prompts' token IDs go to the GPU.

`prexon-evaluate` uses `--seed` (default `42`) instead of a chain block, and draws the
same way (`uv sync --frozen --extra miner --extra datasets`). With a finished session's
seed, or its prompts link (`--prompts`), it draws that session's prompts again, as long as
the competition's benchmark hasn't changed since.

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
  length bucket and `origin`: the dataset, revision, file and row it was built from,
  which request of its list it was given, the message a conversation was cut after
  (`turn`, from 0) and its reasoning effort.
- `workloads`: which prompts each workload served, in order, by `id`, each prompt's
  family, and the number of its source file (files sorted by dataset and path), which the
  [bound](scoring.md#score) counts once each.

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
rows = (
    [json.loads(line) for line in open(path)]
    if path.endswith(".jsonl")
    else pq.read_table(path).to_pylist()
)
print(rows[origin["row"]])
```

The next session draws other files with a new seed, so a published session gives no head
an advantage.
