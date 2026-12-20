---
audience: developer
---

# File-backed tool and process output

**Status:** contract, implemented in slices (see *Delivery status* below
for the step-to-PR map and what is deliberately left open): writer-safety
#4782, launch-time spool #4826, and bounded writes #4856 (bounded writer queue,
32 MiB per-stream / 128 MiB conversation quota, receipt sidecar, independent
byte cursors). Promotion convergence (step 3) has landed: a foreground command
promoted to a job adopts its existing capture into that same spool at the
promotion boundary — the job follows the shell's append-only chunk lists, so
output from before and after promotion is ingested once, in stream order, with
the same live files, quota, receipt (`capture_origin: foreground_promotion`)
and byte cursors as a direct job, and no second combined log at completion.
Without a conversation logdir the promoted job keeps the RAM-only path.

Non-TTY POSIX foreground calls with a conversation logdir now open that same
sanitized spool once their combined decoded output exceeds 64 Ki characters,
including when promotion is disabled or the command completes below its soft
timeout. This is a cheap capture trigger, not a token/byte accounting claim or
a change to the configured foreground head/tail preview budgets. Small calls
stay RAM-only. A UUID capture identity names both stream files and the receipt
before any background job exists. Promotion registers that capture in place;
normal foreground completion finalizes it without publishing a background
completion event. Both paths retain one representation and one receipt. The
existing shell RAM/output ceiling still applies; this slice does not replace
its chunk lists with a bounded tail. TTY/Windows and no-logdir calls keep the
existing post-hoc storage/preview path.

The current receipt's `byte_count_basis` is `sanitized_utf8_representation`:
committed, accepted, discarded and cursor counts describe transformed output,
not original pipe bytes. Direct-job receipts now also report
`raw_observed_bytes` / `raw_accepted_bytes` / `raw_pending_bytes` /
`raw_discarded_bytes` with `raw_byte_count_basis: pipe_bytes_read` (#5033);
adopted foreground-promotion chunks stay `null` because they were decoded
upstream. Representation counters still cannot reconstruct raw capture loss
after redaction or sanitation-window omissions.

Browser text results (page Markdown, ARIA snapshots, console logs, PDF
extracts) are bounded at `GPTME_BROWSER_MAX_OUTPUT_CHARS` (default 100k
characters, same order as MCP) on every call path: Python-registered
functions, direct-call, and native `from_function` conversion. Oversized
results keep head+tail inline and spill the full text to
`tool-outputs/browser/` when a conversation logdir exists. Short results,
screenshots, and PDF-to-image paths are unchanged. This is a presentation
bound plus post-materialization spill, not a streaming spool; Playwright
still materializes the page first.

The limit counts retained source characters (`limit // 2` head plus the rest as
tail), not total response length: the omission marker and saved-file path are
appended on top, so the returned text exceeds the limit by the marker length.
This is deliberate. A total-length cap would subtract the marker from the
content budget, and at a small configured limit the marker would crowd out the
content and the recovery path. The MCP bound below uses the same rule.

Model-facing converter failure diagnostics now use the same private whole-text
writer before shortening stderr to their existing 200/300-character head or tail. When a
conversation logdir exists, the marker names `tool-outputs/convert/`; without a
logdir or after a failed save, the preview still reports omitted characters but
makes no saved-file claim. Short diagnostics are unchanged. This retains the
supplied UTF-8-decoded stderr, not raw bytes, stdout, or successful-conversion
logs. Logger-only fallback diagnostics are unchanged. It does not bound
subprocess capture memory, add streaming, or redact
converter diagnostics; the private file and re-read contents remain untrusted.

**Request:** [gptme/gptme#4663](https://github.com/gptme/gptme/issues/4663).

**Source inventory:** `15f20e44c96acdd035da81213b9e9f5bb54ac98d` (2026-10-30).

## Decision

Extend `util/output_storage.py` and `tools/shell_background.py`, keeping
conversation-owned `tool-outputs/` as the storage namespace. Keep small results
inline; return bounded useful previews and explicit retrieval references for
large results. Capture completeness, process completion, and preview truncation
are independent facts. A saved tail is not a complete log.

Do **not** introduce another scratchpad tool, artifact database, index/retention
daemon, semantic-summary service, or implicit prompt attachment. Do not change
the attachment/restart batch to implement this design. A path in a receipt is
untrusted output metadata, not permission to read or attach its contents.

This complements [transcript persistence](transcript-persistence.md): transcripts
preserve received messages; process capture must preserve output *before* it is
omitted from those messages. [PTC](ptc-tool-interface.md) defines invocation, not
capture. TUI folding, call/result association, context compaction and generation
recovery are separate layers, not alternative output stores.

## Current-state inventory

References below are source paths and function names. The table was taken at
the inventory revision and rows have since been updated in place as slices landed
(each update names its PR); *Delivery status* below has the summary.
A file may preserve a selected/decoded/redacted representation without preserving
original process bytes. No generic guarantee applies across these rows.

| Entry point | Capture and presentation today | Retention/retrieval limitation |
| --- | --- | --- |
| `util/output_storage.py:save_large_output`, `open_private_output_file` | Writes an already-materialized string; second-resolution timestamp + eight-character content hash. Since #4782: `output_type` reduced to one safe component, private `0700` directories and `0600` files, descriptor-relative `O_NOFOLLOW` traversal where supported, private temp then hard-link publish (no clobber; exclusive-create fallback where hard links fail), numeric suffix on same-second collisions, per-character surrogateescape/replace encoding. `open_private_output_file` gives the live spools the same rules for exclusive append-owned files | Whole-text publication, not streaming; the caller has already materialized the text in RAM. No inherent redaction: callers (shell, tmux, python, gh) redact before saving; read, MCP, browser, convert and autocompact save what they were given. Exclusive-create fallback is no-clobber but not atomic. |
| `tools/shell.py:ShellSession.run`, `_format_shell_output`, `_shorten_stdout` | Foreground collects decoded strings, normally under a 32 MiB combined raw-read cap; ANSI removal and configured credential redaction precede formatted spills. Line/token shortening and query-aware pruning save their input first when logdir exists | Full *supplied text*, not original bytes: UTF-8 replacement, shell framing/blank trimming and sanitation already occurred. Strings/tokenization still use RAM; spill is not streaming. Missing logdir means no durable spill. |
| `tools/shell.py:execute_shell_impl` promotion | Existing foreground worker continues. Since #4880 the job adopts the foreground capture into the direct-job spool at the promotion boundary (`capture_origin: foreground_promotion`); output before and after promotion is ingested once, in order. Without a logdir, `complete_background_job` stores only a bounded RAM tail; no durable output file is written, so evicted prefixes cannot be recovered | Existing cap/termination path remains relevant. Adopted chunks were decoded upstream, so raw pipe-byte counters stay `null` for them. |
| `tools/shell_background.py:BackgroundJob._read_output`, `get_output`, `format_job_output` | Direct jobs incrementally decode into roughly 1 Mi-character RAM tails per stream (constant counts characters, not bytes); display tails 8k stdout / 2k stderr. With a logdir, private `.stdout.live` / `.stderr.live` spools open at launch (#4826) and receive sanitized output through a bounded writer queue before RAM eviction, under 32 MiB per-stream / 128 MiB conversation quotas, with a receipt sidecar published last and independent byte cursors for `output N --new` (#4856); raw pipe-byte counters on the receipt (#5033). The preview says when its prefix was evicted from RAM (#4947) | Spool is a sanitized representation, not original bytes. Queue saturation, quota, sanitation-window omissions and write failures mark capture partial while the reader keeps draining. Without a logdir, prefixes can still be lost to RAM eviction. Promoted final writes are protected against later snapshot replacement. |
| Background termination | Reader drains for about one second after direct-child exit, flushes decoder, then notifies; process-group cleanup handles descendants | Reader-finished does not prove pipe EOF or unlimited descendant capture. Registry/cursors are in memory; jobs do not survive restart. |
| `tools/python.py:TeeIO`, `_redact_cell_output`, `_cap_output`; `python_kernel.py:KernelBackend.execute` | In-process/kernel stream capture keeps bounded heads (10 MiB per stream); ordinary result/error text materializes before capping. Capped stdout/stderr/result strings pass the shell's credential-redaction policy (`GPTME_SHELL_REDACT_SECRETS`) before the inline preview and post-materialization spill. Kernel/direct-call error text is redacted at its insertion point. `TeeIO` streaming spills buffer complete LF-delimited lines before redaction, so credentials split across writes remain recognizable. With redaction enabled, a line exceeding the 1 Mi-character sanitation window is omitted in its entirety through its next LF (or EOF), with an explicit marker; the preview then says **partial output saved**. Disabling redaction retains raw streaming output without line omissions. Spill creation/write failures are best-effort and do not stop cell execution. Returned Message paths differ | Redaction is the shell's heuristic, not a general secret scanner, and it cannot unsee a value already written by a live tee. Overlong-line omission means the retained file is not always a full representation of the captured output. Capture-marker byte counts describe raw observed capture bytes, not the sanitized file's size. Streaming redaction uses the policy known at write time: a value that only later becomes a live secret-named environment value is already on disk, so the retained file can hold a value the end-of-execution preview redacts. A retained unterminated line is redacted at stream `finish`, not while it streams. Live tee can show more than transcript. Sandbox Docker communicate / Wasmtime file read can materialize output before clipping. |
| `tools/gh.py:execute_gh`, `util/gh.py` | Subprocess capture buffers before native parsing. Native run view extracts/clips failure sections; PR thread bodies also clipped; oversized passthrough stdout, and a failed call's truncated streams, spill to the conversation's `tool-outputs/gh/` (best-effort, no logdir means no spill). Passthrough stdout/stderr passes the shell's credential-redaction policy (`GPTME_SHELL_REDACT_SECRETS`) before both the inline preview and the saved file | No archival guarantee. Redaction is the shell's heuristic, not a general secret scanner. Re-fetch requires credentials/network and may return changed state; successful passthrough stderr is not yielded. |
| `tools/mcp_adapter.py:create_mcp_execute_function` (bounding in `tools/_mcp_results.py`), resource/prompt helpers | Loaded tool conversion joins every content item with newlines (text verbatim, other content as placeholders), as resources do. The joined result is bounded at `GPTME_MCP_MAX_OUTPUT_CHARS` (default 100k characters) to head and tail | Full joined text spills to `tool-outputs/` only when a conversation logdir exists; the bound applies either way. Transport limits are external. First text can enter debug logging. Advisory MCP roots are not sandboxing. |
| `tools/browser.py`, `_browser_playwright.py`, `_browser_lynx.py` | HTML/Markdown/ARIA and subprocess results materialize; console logs accumulate; PDF download materializes, default first 10 pages is not a byte bound. Since #5034, public string results are bounded at `GPTME_BROWSER_MAX_OUTPUT_CHARS` (default 100k) to head and tail on every call path, and spill to `tool-outputs/browser/` when a logdir exists | Post-materialization spill, not streaming; page content still materializes first. External content, not redacted. Screenshots/auth-state files are separate resources. |
| `tools/read.py:_read_one`, `_read_text_bounded`, `_read_line_range` | Whole-file text limited to 1 MiB; ranges have rendered-byte bounds/continuation. Conditional relevance pruning saves selected pre-prune text | Saved selection is not necessarily the whole input. Original file may change later. `GPTME_READ_ROOT` confines resolved paths; default absolute-path access is broader. |
| `tools/tmux.py:_capture_pane`, `_truncate_output` | Captures scrollback into RAM, then 50 head / 150 tail lines and a 40k-character bound on retained pane content (the truncation marker is extra). Every pane-reading command (new-session, send-keys, inspect-pane, wait) spills the full capture to the conversation's `tool-outputs/tmux/` when a logdir exists | Saved file is the scrollback tmux still held: history beyond `history-limit` was never captured, and the marker says "captured scrollback", not full output. No logdir means no spill (no user-cache fallback). Pane text passes the shell's credential-redaction policy (`GPTME_SHELL_REDACT_SECRETS`) before both the inline preview and the saved file. Capture joins terminal soft wraps but preserves real newlines; multiline credentials and arbitrary terminal formatting are not guaranteed to be recognized. This is the shell's heuristic, not a general secret scanner. |
| `tools/autocompact/engine.py`, `create_tool_result_summary` | Saves received message text when logdir exists, then replaces with pointer; master-log references are another mechanism | Cannot recover upstream omissions or prevent initial allocations. Without logdir, or when the save fails, the replacement says the text was removed and not saved (it never names a file that does not exist); compaction continues. |
| CLI/TUI and shared `ToolUse.execute` | Tool/call results can be collected before persistence. CLI transcript stores canonical message; TUI folding is display-only; TUI stdout/stderr also append to tui.log | No universal bounded capture or sanitation layer. A tool crash before step persistence can precede recording. TUI log is not output_storage. |
| Server | Tool results collected and emitted as tool_output/message events; conversation transcript remains canonical | Event-count bound is not a byte bound. Existing authenticated `GET /api/v2/conversations/<id>/files/<filepath>` can serve logdir-relative tool-outputs, subject to resolved containment; workspace fallback also exists. Endpoint serves bytes, not newly redacted text. |
| ACP / gptme MCP server | ACP forwards message text, not file-transfer handles; MCP server joins tool output | No verified artifact transfer bridge or universal cap. ACP adapter does not enforce Message.hide as an access boundary. |
| `tools/recall.py:_lookup_master_result` | Stable current-master-log message positions, paged character retrieval | Recovers what was recorded, not omitted process bytes or missing spill files. A recall result ID is not a filesystem resource ID. |

`tools/watch.py:_poll_run` now feeds the existing shell capture before RAM
eviction: merged stdout/stderr uses private `shell-jobs/watch-<uuid>` streams
and a receipt, the same sanitation, bounded queue, 32 MiB stream and 128 MiB
conversation quotas, and a 1,000-character sanitized completion tail. Recovery
markers distinguish complete, partial and unavailable capture. Cancellation,
deadline expiry and a bounded post-exit drain finalize partial receipts; a
cancelled watch still emits no wake. The worker inherits the initiating context
so sanitation uses that conversation's configuration. The spool is not registered
as a shell background job and does not generate a duplicate completion event.

Other process paths retain separate contracts: `_poll_until` drains bounded
500-character probe previews without full retention; `_poll_stream` bounds its
line window and event queue without a general spool. `tools/convert.py` still
uses subprocess capture before reporting diagnostics (oversized failure
diagnostics are saved since #5039). This adapter does not
change those paths or the shell/tmux/browser preview-size policy. Do not duplicate
the bounded watch-probe work in gptme/gptme#4639.

Credential guardrails before execution are useful but are not universal output
redaction. The generic writer is unsanitized. Shell job sanitation has explicit
handling for partial assignments and evicted line prefixes; preserve that policy
when moving persistence earlier. Do not advertise a general secret-scanning guarantee.

## Evidence: existing storage versus smaller presentation

Run from the repository with its Python environment:

```sh
.venv/bin/python scripts/measure_output_capture.py
```

The script uses synthetic fixtures, no provider or network calls, disables
network-capable tokenizer loading and sets explicit default shell budgets
(2k/8k stdout, 2k/2k stderr). It compares actual foreground formatting/storage
with a **presentation-only candidate** using 8k/2k character head/tail budgets.
The candidate is not a streaming implementation or validated user-experience win.
All token figures below are character/4 approximations, not billed tokens.

One local sample (temporary path lengths cause small byte-count differences):

| Fixture | Input bytes | Current inline bytes (~tokens) | Candidate inline bytes | Saved text bytes |
| --- | ---: | ---: | ---: | ---: |
| Compact success | 19 | 77 (~20) | 163 | 0 |
| Pytest-style 20k result lines | 900,022 | 40,198 (~10,050) | 8,150 | 900,022 |
| API JSON, 10k objects | 408,891 | 40,194 (~10,049) | 8,148 | 408,891 |
| Compiler failure, exit 2 | 358,928 | 56,392 (~14,098) | 10,167 | 358,928 |
| CSV, 30k rows | 318,905 | 40,208 (~10,052) | 8,155 | 318,905 |
| Huge single line | 2,097,176 | 40,212 (~10,053) | 8,157 | 2,097,176 |

Every nonempty stream was exact in its saved text or present inline; failure
code and final error remained visible in both presentations. No redaction/binary
fidelity conclusion follows from these ASCII fixtures. Smaller previews save
about 80% of existing inline bytes on these large cases, but a universal receipt
*increases* compact-success overhead: keep the existing cheap small-result path.

Formatting/storage took approximately 0.3–60 ms with warm imports and
tracemalloc enabled; measured formatter peak Python allocations were 3 KiB–3.8 MB,
**excluding prebuilt input strings**, not whole-process RSS. A local reread scan
found the compiler error in 0.5 ms; each spilled case used one simulated selective
local retrieval operation (one file open per saved stream), zero for compact
success; no external tool calls were measured. Completeness validation reads
are outside retrieval timing; timed retrieval starts before reopening the files.
Fixture checks also recovered a
specific API object, CSV row, pytest summary and huge-line boundary markers.
Reread/selection took 0.5–3.6 ms and currently materializes the text in the
evidence script. These are single-sample
mechanism observations, not latency benchmarks, model-success scores or measured
end-to-end time-to-useful-result. External/tool-call latency remains unmeasured.

At the original inventory revision (`15f20e44c96acdd035da81213b9e9f5bb54ac98d`),
a real subprocess emitted 2,340,024 ASCII characters through the direct background
reader and exited 2. It retained about 1.05M characters, evicting about 1.29M
(chunk-dependent); the saved snapshot lacked BEGIN-MARKER and explicitly reported
loss. There was no path before the first snapshot. Reader capture took about
32 ms / 1.07 MB peak traced Python allocations in this sample. In contrast,
feeding that complete text to the promoted final writer retained BEGIN/END and
a later live snapshot could not replace it. This proves the paths differ; it
does not prove promoted raw-byte fidelity or crash durability.

## Proposed contract

### Representation, identity and inline receipt

Use existing conversation ownership and tool-call/job identity; add a unique
capture identity only where no call identity exists. A content hash is an
integrity check, not identity or authorization. Separate stdout/stderr resources
preserve stream order individually; do not invent a total cross-stream order.

Each large-result receipt retains: call/job/capture ID, bounded command label,
process state, actual exit code or signal, cancellation/timeout reason, capture
state/reason, representation, per-stream observed/retained byte counts, preview
omissions, and conversation-relative reference plus resolved local path when
usable. Line counts are optional for text, with trailing partial-line semantics
specified. Unknown counts are unknown, never zero or an inferred total.

Use independent states:

- **Process:** running, exited, cancelled, timeout (observed code separate).
- **Capture:** pending, complete, partial, failed, disabled, unavailable.
- **Representation:** redacted UTF-8 text, replacement-decoded text, or explicit
  binary bytes. A complete redacted representation is not byte-identical raw output.
- **Preview:** complete or head/tail omitted, with its own returned-byte budget.

Keep nonzero exit/signal and capture errors outside clipped body text. Successful
small results need no extra file by default; jobs expose a receipt/live resource
from launch. Initial preview candidate: shared 8k/2k character ceilings with an
additional combined UTF-8 byte ceiling (e.g. 16 KiB); head plus larger tail,
prioritizing stderr on failure. The extra byte ceiling is not tested by the ASCII
candidate. Budget selection stays configurable; do not silently replace existing
user settings. Semantic summaries are optional derived views, never evidence.

### Capture before eviction

For process paths, spool **sanitized representation from the first read**, before
bounded preview buffers evict anything. Reuse output_storage placement and job
lifecycle; do not run a second pipe reader. Incremental decoder/redactor state
must span chunk boundaries. Bound the pending line/token buffer: if sanitation
cannot decide within a bounded window (huge line/partial assignment), omit it
with an explicit redaction/representation-loss marker. Never spill uncertain raw
bytes merely to claim losslessness. Original raw bytes need an explicit policy
and are not a default second copy of secrets.

The original proposal was a configurable combined 32 MiB retained-stream ceiling
for direct jobs. The shipped implementation (#4856) instead uses a fixed
32 MiB **per-stream** spool ceiling (`_SPOOL_STREAM_QUOTA`) and a shared
128 MiB conversation allowance (`_SPOOL_CONVERSATION_QUOTA`) in
`tools/shell_background.py`. A two-stream job can therefore retain up to 64 MiB,
subject to the conversation allowance; omission markers consume part of each
stream ceiling. The foreground combined raw-read ceiling is separate (32 MiB by
default, configurable through `GPTME_SHELL_MAX_OUTPUT_BYTES` /
`[shell] spool_quota_mb`).
These limits are not measured optimal defaults. On quota/storage failure,
stop persistence, retain bounded preview, and mark partial/failed with the known
retained boundary; continue draining/discarding so the child cannot deadlock.
Writer backpressure must also be bounded: a bounded writer queue may stop
accepting persistence on saturation, mark capture partial, and let the sole
pipe reader keep draining. No unbounded queue or synchronous slow-file write
in that reader. The pilot does not promise recovery from an indefinitely
blocked kernel filesystem write; isolate that writer and report the limitation.
Do not silently kill a build because its log disk filled. Existing explicit
process output/memory-kill policy remains separately reported. Concurrent jobs
must reserve against the shared allowance, with restart reconciliation from
conversation-local files; no database is necessary.

No unbounded readline, StringIO, frame join or tokenizer pass on the whole spool.
Binary/invalid UTF-8 gets bounded safe display and explicit encoding/transform
metadata; raw binary retention is opt-in. Preserve original exit code even if
preview/storage/summary fails. If a descendant holds pipes beyond the drain
window, finalize as partial with drain-timeout, not EOF-complete.

### Live reads and immutable completion

Use separate `.live` stream files and immutable final names/receipt. A live
resource advertises running state and committed readable length; its contents
can grow and must not be cited as fixed evidence. After readers finish, flush
and close, atomically publish final metadata *last*. Complete capture requires
actual EOF and successful persistence; cancellation can have complete capture
through EOF but is not successful execution. Crash leftovers remain partial
and discoverable, never silently promoted to complete on restart.

Keep byte offsets per capture/stream and explicit retained start/end, distinct
from existing decoded-character cursors. Live cursors denote committed retained
representation bytes, not raw pipe bytes. UTF-8 range rendering aligns/decodes
safely. Committed readable bytes must already satisfy the selected sanitation
policy: a later rewrite cannot retract a credential a reader already saw.
Hold undecidable fragments privately within a bounded window, then omit them;
no security-repair rewrites in the pilot. Non-security replacement invalidates
the cursor generation explicitly rather than duplicating/skipping bytes.
No rotation in the first
slice: cap explicitly. A poll advances only that consumer's cursor; one automatic
completion receipt has an independent delivery marker so reading output does not
consume notification ownership. Promotion must adopt the existing capture at a
known boundary, never copy/replay chunks into a second spool.

### Namespace, permissions and access

Create directories privately (`0700`) and files privately (`0600`, appropriate
Windows ACL equivalent), before writing content. Use exclusive unguessable
creation and safe descriptor-relative traversal/containment where supported;
reject symlink/non-directory parents and unsafe types. Atomically publish whole
text snapshots. Do not chmod or overwrite arbitrary existing targets. Hashes and
private modes alone do not make a symlink race safe. Command labels, paths and
metadata also need sanitation; arbitrary secret argv has no perfect automatic
redactor, so allow omission.

Extend existing storage helpers instead of introducing a second authoritative
manifest. A small per-capture final sidecar is sufficient for receipt recovery;
existing context-savings telemetry remains derived. Do not deduplicate by a
short hash: distinct calls keep distinct identity. Any later content dedup must
preserve access scope, metadata, lifetime and accounting.

Logs follow conversation lifetime, not ephemeral `/tmp` scratch. No automatic
git commit or cloud upload of raw output. Export is explicit: include permitted
resources and rewrite relative references, or mark them unavailable. Deletion
of a conversation may remove its logs under existing policy; a child handoff
must copy/share permitted resources before owner deletion if retention is needed.
Quota exhaustion refuses new retention, **not** deletion of historical evidence.

For local readers, ordinary bounded read/grep/tail/jq is enough. For server
clients, resolve conversation-relative refs through the existing authenticated
file route, verifying authorization/containment and transfer-size limits; do not
assume it supplies range/paging semantics. ACP/sandbox/remote children without
that route receive an explicit unavailable/needs-transfer state, not a fictitious
working host path. Any new transport bridge must reuse session authorization.
A parent/child receipt shares only permitted output, identity, exit/capture state
and locator; never copies full transcripts or auto-attaches incidental paths.
Re-read output stays untrusted data with original producer provenance and the
same injection-screening/access policy; local storage does not confer authority.
Security-sensitive subprocess paths that deliberately suppress output remain
non-spooling unless explicitly opted in under their policy.

## Delivery status

Checked against `origin/master`
[`39729c5a322c549aa00d80581fe24af12e03215d`](https://github.com/gptme/gptme/commit/39729c5a322c549aa00d80581fe24af12e03215d)
(2026-11-23). GitHub reports every PR below as merged, and each reported
merge commit is an ancestor of that revision. Each implementation step has
landed; this is not a claim that every proposed regression gate or deferred
policy/transport change has shipped:

| Step | Merged PRs |
| --- | --- |
| 0. Inventory, evidence script, contract | #4665 |
| 1. Safe writer + honest receipt | #4782 (writer); receipt metadata with #4856, #4947, #5033 |
| 2. Direct background spool | #4826 (launch-time spool), #4855 + #4856 (queue, quota, receipt, byte cursors), #5033 (raw pipe-byte counters) |
| 3. Foreground/promotion convergence | #4880 (promotion adopts capture), #5022 (foreground budget spool below the soft timeout) |
| 4. Entry-point adapters | Python/kernel overflow spill (#4967) and redaction (#5075); gh (#4966, #5013, #5086); browser (#5034); tmux (#5037, #5048); convert (#5039); watch-run (#5040); autocompact save-failure honesty (#5048); MCP bound and spill (#4925) |

`scripts/measure_output_capture.py` at that revision, same 2,340,024-character
child (exit 2): 1,294,336 characters still evicted from the direct reader's RAM
buffer, but `live_path_at_reader_start` is set, `direct_log_has_begin: true`,
`direct_preview_reports_loss: true`, `promoted_final_has_begin_and_end: true`,
`final_survives_later_snapshot: true`. The measured hole that motivated this
design (prefix lost, no path before the first read) is closed.

To independently check the merge map in a fetched checkout (requires GitHub
access), query the merge commit and check its ancestry against the pinned
revision, not a moving `origin/master`:

```sh
revision=39729c5a322c549aa00d80581fe24af12e03215d
for pr in 4665 4782 4826 4855 4856 4947 5033 4880 5022 4967 5075 4966 5013 5086 5034 5037 5048 5039 5040 4925; do
    sha=$(gh pr view "$pr" --repo gptme/gptme --json mergeCommit --jq '.mergeCommit.oid') || exit 1
    test -n "$sha" && test "$sha" != null && git merge-base --is-ancestor "$sha" "$revision" || exit 1
    printf '#%s %s merged before %s\n' "$pr" "$sha" "$revision"
done
```

The measurement is reproducible offline with the Python command in *Evidence*
above; it emits JSON with `revision`, `workflows` and `jobs`. The four booleans
quoted here and a non-null live path are assertions in the script, not manually
inferred results. Eviction counts can vary with reader chunk boundaries; they
are a sample, not a regression threshold. The old no-spool subprocess sample
in *Evidence* is explicitly historical, not the behavior at this revision.

Deliberately left open, tracked outside this contract:

- **watch-until probe retention:** gptme/gptme#4641 (do not duplicate #4639).
- **Preview-size default flip:** a separate policy change. The fixture table
  above shows byte savings, not improved agent task success.
- **ACP/sandbox artifact transfer:** stays unavailable until a bounded transfer
  is tested; a host path is not a remote handle.
- **Agent-level selective-retrieval benchmark:** ruled out as paid benchmarking
  in the request.
- **Redaction on read/MCP/browser/convert/autocompact spills:** these save what
  they were given. `read` returns a file the model asked for; MCP and browser
  return external content; autocompact saves text that was already in the
  conversation. Redaction applies where gptme runs a local command (shell,
  tmux, python, gh).

## Small implementation sequence and regression gates

The original sequence from #4665, kept as the record of each step's regression
gates. Delivery status is above.

1. **Safe existing writer + honest receipt.** Harden output_storage creation,
   containment/private permissions and atomic whole-text publication without
   changing tool schemas; retain backward-compatible path/text returns. Add
   representation/completeness metadata with explicit unknowns. Test same-second
   concurrent calls, symlink parents/destination, unsafe output_type, permissive
   umask, restrictive existing file, ENOSPC/short write and failure before publish.
   Existing writer-safety tests do not cover those cases. Review permission-
   preserving transcript/export writers for reusable primitives, not assumed safety.
2. **Direct background spool pilot.** Thread capture state through the existing
   reader/job registration and completion APIs; expose launch-time ref; spool
   sanitized chunks before tail eviction. Test BEGIN/END beyond 1 Mi-character
   buffer, both streams, >32 MiB quota, huge line, split UTF-8/credential chunks,
   actual EOF versus drain timeout, disk failure, kill/cancel and independent
   consumer cursors. Count raw observed, raw accepted for transformation, raw
   pending and raw discarded/unprocessed separately: observed = accepted +
   pending + discarded. Count committed representation bytes independently;
   they can expand/contract under decoding/redaction. EOF/cancel/quota/write
   failure must settle pending bytes explicitly and report uncommitted transformed
   output without equating retained-file size to accepted raw bytes.
3. **Foreground/promotion convergence.** Reuse that capture, retaining existing
   shell framing/output cap and irreversible execution semantics. Test promotion
   at chunk boundary, finish racing poll/kill, no duplicate completion or chunks,
   exact nonzero exit code, stderr-only failure, no lost buffered decoder tail,
   and immutable final evidence despite later output/wait calls. Smaller previews
   are a separate policy change with fixture before/after evidence.
4. **Entry-point adapters, only when verified.** Python/kernel, gh/MCP/browser
   conversion, tmux/read and autocompact each declare what they captured before
   adopting the receipt. Do not label upstream truncation complete. Test missing
   files, restart recovery, explicit export/child sharing, authorized remote
   retrieval/denial and range caps. ACP and sandbox retrieval remain unavailable
   until a real bounded transfer is tested.

Every pilot checks terminal failure visibility, private-mode/redaction controls,
producer memory/disk limits and no implicit attachment. Add end-to-end selective
retrieval tasks (find failing test/error, jq one API object, read CSV range),
recording useful-answer correctness, extra tool calls, context bytes/tokens and
time-to-useful-result separately from formatter time. Current offline evidence
justifies safe storage and a direct-job pilot; it does **not** justify universal
capture, a default-policy flip, or a claim of improved agent task success.

## Alternatives deliberately rejected

- **Only shrink previews:** easy context savings, does not repair lost job prefixes.
- **Persist everything raw:** captures secrets and increases disk/privacy exposure;
  preservation must be qualified by policy and representation.
- **Redirect every command manually:** useful workaround, but ad hoc ownership and
  pipeline exit-status mistakes remain; `tee`/`tail` do not preserve failure by magic.
- **New shell_capture/read_capture tools:** duplicate existing invocation/storage
  surfaces; no demonstrated need for another tool API.
- **Generic post-tool spill alone:** helpful for presentation, too late for RAM,
  MCP content conversion loss, bounded Python capture or evicted background data.
- **A central database, remote store or cleanup daemon:** unnecessary for the
  observed conversation-local gap and creates new lifecycle/security obligations.
