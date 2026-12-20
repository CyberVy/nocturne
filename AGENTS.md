## Project Structure

- `nocturne/`: Core Python package for MIDI tokenization, dataset pipelines, PyTorch models, training loops, sampling, and audio preview rendering.
- `scripts/`: Runnable entry scripts (remote environment checks, data preparation, training, generation, rendering).
- `e2e/`: Black-box end-to-end test suites guarding durable external behavioral contracts (runnable locally without a GPU).
- `cli/`: Local CLI helper utilities.
    - [plan/](cli/plan): heavy-task plan CLI (`npm run plan -- <cmd>`) managing `.agent/plans/<name>/plan.json` state machines, recursive task splitting, conflict detection, and verification gates.
- `data/`, `checkpoints/`, `outputs/`: Git-ignored runtime directories for datasets, model checkpoints, and generated MIDI/audio samples.

## Naming Conventions

- Classes, dataclasses, type aliases, and enums: `PascalCase` (e.g. `PianoTransformer`, `TokenizerConfig`).
- Modules, functions, methods, variables, parameters, and tensor/state bindings: `snake_case` (e.g. `encode_midi_file`, `token_ids`).
- Constants: `SCREAMING_SNAKE_CASE` for module-level semantic constants (e.g. `PAD_TOKEN_ID`, `PIANO_MIN_PITCH`); use `snake_case` for local values.
- Type Definitions: Follow the proximity principle (define dataclasses/types close to where they are used). Avoid creating catch-all `types.py` files unless declarations are complex and shared across many modules.
- Descriptive Naming: All variable, function, class, and file names must clearly reflect their purpose and responsibility. Prefer self-explanatory names (e.g. `sustain_pedal_on` over `flag` or `tmp`).
- External Naming: Preserve names required by external libraries, PyTorch conventions (e.g. `forward`), serialized payloads, and CLI flags.

## Base Rules

- **Source Code & Runtime as SSOT**: Source code and live runtime data are the Single Source of Truth (SSOT), never historical knowledge or outdated assumptions. Always verify facts against current code and runtime state.
- **Minimalist & Clean Code**: Keep edits minimal, direct, and targeted. Avoid sweeping reformatting, unnecessary fallback mechanisms, and defensive over-engineering. Prioritize human readability and simplicity.
- **Learning-First Transparency**: This repository is both a music generation project and a Deep Learning study vehicle. Implement core components (MIDI tokenization, Transformer architecture, training loop, sampling, DPO/RL losses) in clean, readable, direct PyTorch rather than hiding mechanics behind opaque high-level training frameworks.
- **Single Concern Ownership**: Every concern (MIDI parsing/tokenization, dataset batching, model forward pass, checkpointing, sampling, rendering) must have exactly ONE designated owner module. NEVER split, smear, or partially handle the same responsibility across multiple modules.
- **Direct Flow & Zero Re-wrapping**: When an upstream or downstream component already returns a complete, well-formed contract, pass it through directly. Avoid redundant unpacking/reconstructing or paranoid multi-layer defensive programming.
- **Standard Primitives Over Trivial Wrappers**: Prefer Python and PyTorch standard primitives directly over thin helper wrappers that add no domain logic. Maintain a high signal-to-noise ratio (SNR) across the codebase.
- **Refactor Before Feature**: Review whether existing mechanisms can support a new design before extending them. Stop and seek developer approval before changing a foundational abstraction, public cross-module interface, tokenization format, checkpoint schema, or architectural ownership boundary. Ordinary local refactoring does not require separate approval.
- **Root-Cause Refactor Over Patching**: When fixing an issue, after locating the problem, avoid immediately applying a patch-style workaround. First evaluate whether the root cause stems from a local architectural flaw; if so, resolve it through refactoring rather than patching, and inform the developer to seek approval before proceeding.
- **Style Consistency**: Match existing naming, formatting, type annotations, and import styles in every file. Follow PEP 8 (line length 100).
- **Dependencies**: Keep dependencies minimal and explicit. Do not add new third-party dependencies or design complex public interfaces without developer approval.
- **Local & Remote Verification**: After editing Python files, run relevant local `e2e/` checks (CPU-compatible) and syntax/lint checks. When modifying GPU training, data download, or remote rendering scripts, verify execution on the remote GPU environment via `rexec`.

## Remote GPU Workflow (`rexec`)

Early- and mid-stage compute (dataset download, preprocessing, GPU training, MIDI generation, and FluidSynth preview rendering) runs on ephemeral remote GPU instances (Colab / Kaggle) controlled via `rexec`:

- **Inspect & Run**: Use `rexec status` to verify connectivity and `rexec exec [options] [--] <cmd...>` (alias: `rexec run`) to execute foreground remote commands, placing `exec` flags (`--cwd`, `--timeout`, `-d`/`--detach`) after `exec` and before `<cmd...>`.
- **Long-Running Tasks (`exec -d` & `task`)**: Foreground `rexec exec` defaults to a 5-minute (`300000` ms) timeout (override with `--timeout <ms>`). For long tasks (training, large downloads, tokenization, batch rendering), prefer detached background tasks via `rexec exec -d <cmd...>` — they have no timeout by default, preserve logs on the agent, and survive client disconnects. Manage them with `rexec task list`, `rexec task status <id>`, `rexec task logs [-f] [--tail N] <id>`, `rexec task wait <id>`, and `rexec task kill <id>`.
- **Interactive Terminal (`tty` & `session`)**: Open a remote PTY with `rexec tty [--persistent] [cmd...]` (detach with `Ctrl-]`) and manage sessions via `rexec session list|attach|persist|kill`.
- **Sync Code & Small Artifacts**: Push code via `rexec push [-r] <local> [remote]` and pull back small outputs (generated `.mid` / `.wav`, logs, metrics) via `rexec pull [-r] [-f] <remote> [local]`.
- **Keep Large Artifacts Remote & Git-Ignored**: Never commit datasets (`data/`), checkpoints (`checkpoints/`), SoundFonts (`*.sf2`), or rendered audio (`outputs/`).
- **Checkpoint & Resume Discipline**: Ephemeral GPU sessions can disconnect at any time. Every training script must support deterministic checkpoint saving (model, optimizer, step/epoch, config, best val loss) and clean resumption.

## Heavy Task Workflow

Tasks too large to finish reliably in one pass must be tracked through the plan CLI ([cli/plan/](cli/plan)) before implementation starts. Plan state lives in `.agent/plans/<plan>/plan.json` (git-ignored) — always read and mutate plans exclusively through `npm run plan`, NEVER edit plan JSON files directly.

```bash
npm run plan -- -h
npm run plan -- <command> -h
npm run plan -- list
npm run plan -- next <plan>
```

- **Trigger**: Use this workflow when a task has multiple interdependent phases, spans several architectural layers needing separate verification, requires design decisions first, or is unlikely to finish in one session. Mechanical bulk edits and small, clear tasks skip it.
- **Confirm & Resume**: Resume an unfinished plan instead of re-planning (ask if multiple unfinished plans exist). For a new plan, run `init`, stop and present it to the developer, and only `approve` and execute after explicit approval.
- **Atomic Leaves & Splitting**: Only leaf tasks are executable (container statuses are derived). If a leaf is still too large for one session, break it down with `split` before executing; splits that expand beyond the parent `write_set` require `--reapprove` and developer re-approval.
- **Recovery & Blocking**: If a leaf is already `doing` from an interrupted run, inspect `git status` / `git diff` first before continuing or redoing. If the plan conflicts with reality, run `block` with a reason and stop rather than improvising a workaround.
- **Execution & Subagent Contract**: Every cold-start executor uses `get` -> `start` -> execute -> `handoff`.
    - **With subagents**: the main agent never executes leaves itself. It only talks to the developer, dispatches leaves, and runs `done` as the verification gate, so its context stays on intent and decisions. Dispatch one subagent per leaf via pointer prompts (e.g. `Run npm run plan -- get <plan> T1.2, execute it, and record handoff via npm run plan -- handoff <plan> T1.2.`): in parallel for non-overlapping ready leaves (`parallel_groups` from `next`), otherwise one at a time. Subagents return only a short summary (files changed, verification result, open issues) and must stop and report rather than decide anything that needs developer approval. If a leaf fails verification, leaves its `write_set`, or lacks a handoff, the main agent does not patch it: `block` with the reason and ask the developer.
    - **Without subagents**: finish 1-2 leaves, make sure `handoff` is recorded, then stop and report progress.

## AI Debugging & Autonomous Troubleshooting

### Verification & Debugging Model (Debug vs. Repro-Script vs. E2E)

Keep runtime debugging, temporary bug reproduction, and permanent tests strictly separated so verification stays high-signal without blocking refactoring or polluting context:

- **Debug Harness & Logs (`.debug/`, git-ignored)**: Live runtime observability and interactive inspection (structured JSONL logs, local dev/debug servers, debug bridges). Used to diagnose live behavior locally without relying on remote or manual deployments.
- **Repro-Script (`.debug/scripts/`, git-ignored)**: Disposable, incrementally grown reproduction and assertion scripts created for active bug fixes. Lives only for the duration of the debugging loop and is deleted once the fix is verified — never committed as permanent test code.
- **Permanent Tests (`e2e/`, tracked)**: The **sole** permanent test directory in the repository. Contains only black-box end-to-end suites guarding durable external behavioral contracts (CLI, HTTP/WS APIs, public SDKs, or user-visible flows). Do **not** add white-box unit tests or internal-module mocks: internal implementations evolve frequently through refactoring, and implementation-coupled tests drag down velocity and pollute agent context.
- **Promotion Rule**: Treat tests as a maintenance liability, not an unbounded asset. Only promote a check from `.debug/scripts/` into `e2e/` when it verifies a high-value external contract worth regressing permanently, and only after explicit developer confirmation.

### Local E2E Verification

- When the repository includes an `e2e/` harness, discover its scripts in `package.json` and run them with `-h` / `--help` for usage, suites, and log paths.
- Reproduce and verify features, refactors, and bug fixes locally against the self-contained E2E harness rather than relying on remote or manual deployments.
- When a suite fails, inspect the structured runtime logs and verdicts under `.debug/` to trace the root cause before editing source code.

### Iterative Repro-Script Debugging Loop

For non-trivial stateful, timing-sensitive, interactive, or multi-round bugs, do NOT repeatedly run disposable inline snippets. Instead, maintain a persistent, incrementally growing reproduction script under `.debug/scripts/` (git-ignored) and iterate in a tight red-green loop:

- **Persist & Reuse the Harness**: Save the reproduction and assertion script to `.debug/scripts/<topic>.ts` (runnable via `npx tsx .debug/scripts/<topic>.ts`, invoking local CLIs, APIs, or debug bridges as applicable) so every run produces concise pass/fail output without polluting context with repeated inline code.
- **Probe-Driven Capture**: When an edge case is not caught by the current script, inject temporary diagnostic probes to record exact state transitions, timing, or event sequences while reproducing it once.
- **Codify & Verify Red First**: Append the newly captured trigger conditions and assertions into the same `.debug/scripts/<topic>.ts` file (preserving all prior cases to prevent regressions), and run it to confirm it reproduces the failure before editing production code.
- **Autonomous Fix Loop**: Iterate on the root-cause fix against the accumulated repro script until every case passes reliably. Repeat the probe -> codify -> fix cycle for any remaining edge cases.
- **Cleanup & Promotion**: Before finishing, remove all temporary diagnostic probes from source files, re-run the full repro script and `npm run check`, and delete the temporary script in `.debug/scripts/` (or ask the developer before promoting durable external-contract checks into `e2e/`).
