## Project Structure

- `nocturne/`: Core Python package for MIDI tokenization, dataset pipelines, PyTorch models, training loops, sampling, and audio preview rendering.
- `scripts/`: Runnable entry scripts (remote environment checks, data preparation, training, generation, rendering).
- `tests/`: Automated unit and smoke tests (runnable locally without a GPU).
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
- **Local & Remote Verification**: After editing Python files, run relevant local unit/smoke tests (CPU-compatible) and syntax/lint checks. When modifying GPU training, data download, or remote rendering scripts, verify execution on the remote GPU environment via `rexec`.

## Remote GPU Workflow (`rexec`)

Early- and mid-stage compute (dataset download, preprocessing, GPU training, MIDI generation, and FluidSynth preview rendering) runs on ephemeral remote GPU instances (Colab / Kaggle) controlled via `rexec`:

- **Inspect & Run**: Use `rexec status` to verify connectivity and `rexec "<cmd>"` / `rexec run <cmd>` to execute remote commands.
- **Sync Code & Small Artifacts**: Push code via `rexec push -r ...` and pull back small outputs (generated `.mid` / `.wav`, logs, metrics) via `rexec pull ...`.
- **Keep Large Artifacts Remote & Git-Ignored**: Never commit datasets (`data/`), checkpoints (`checkpoints/`), SoundFonts (`*.sf2`), or rendered audio (`outputs/`).
- **Checkpoint & Resume Discipline**: Ephemeral GPU sessions can disconnect at any time. Every training script must support deterministic checkpoint saving (model, optimizer, step/epoch, config, best val loss) and clean resumption.

## Heavy Task Workflow

Tasks that are too large to finish reliably in one pass must be split and tracked via the plan CLI (`npm run plan -- <cmd>`, source in [cli/plan/](cli/plan)) before any implementation starts.

- **Trigger**: Treat a task as heavy if any of these applies: it has multiple interdependent phases where later steps depend on earlier results, it spans several architectural layers that each need separate verification, its requirements are ambiguous and need design decisions first, or it is unlikely to finish within one session. Touching roughly 10 or more files is a hint, not a trigger by itself; mechanical bulk edits (renames, formatting, uniform replacements) do not count. Small, clear tasks skip this workflow.
- **CLI as Single Interface**: Plan files live at `.agent/plans/<plan_name>/plan.json` (git-ignored). Always read and mutate plans exclusively through `npm run plan -- ...` — NEVER edit `.agent/plans/` JSON files directly.
    - Core commands: `list`, `init <plan>` (stdin JSON or `--file`), `approve <plan>`, `status <plan>`, `next <plan>`, `get <plan> <task_id>`, `split <plan> <task_id>` (stdin JSON or `--file`), `start <plan> <task_id>`, `handoff <plan> <task_id>`, `done <plan> <task_id>`, `block <plan> <task_id> --reason "..."`, `unblock <plan> <task_id>`.
    - Each task specifies `goal`, `write_set` (repo-relative paths/directories), `depends_on`, `constraints`, `acceptance`, and `verify` (shell commands executed as a gate by `done`; use `[]` when no command check applies).
- **Confirm First**: Run `init <plan>` to create the initial plan (`approved: false`), then stop and present the plan to the developer. Only call `approve <plan>` and begin execution after explicit developer approval.
- **Recursive Splitting**: Only leaf tasks are executable; container task statuses are derived from their leaves. If a `todo` or `doing` leaf task is still too large for one reliable session, break it down further with `split <plan> <task_id>` until every leaf is an atomic, verifiable unit.
    - Splits whose child `write_set` stays within the parent's `write_set` are accepted automatically without pausing for re-approval.
    - Splits that expand beyond the parent's `write_set` are rejected by default (pass `--reapprove` only when expanding scope intentionally, which resets `approved: false` for developer review).
- **Execution**: Every cold-start executor (sub agent or new session) uses `npm run plan`: check `list` / `next <plan>` to find ready leaves, inspect the assigned leaf with `get <plan> <task_id>` (which includes ancestor constraints and dependency handoffs), transition it with `start`, execute it, record decisions/pitfalls with `handoff`, and finish via `done`. Resume an unfinished plan instead of re-planning. Dispatch sub agents with a pointer prompt instead of copying plan content, e.g. `Run npm run plan -- get <plan> T1.2, execute it, and record handoff via npm run plan -- handoff <plan> T1.2.`
    - If several unfinished plans exist and the target is unclear, ask the developer which one; do not guess.
    - If a task is already `doing`, assume a previous executor was interrupted: inspect `git status` / `git diff` first, then continue or redo it.
    - If the plan conflicts with reality (an assumption does not hold, or the work requires changes beyond the task scope), do not improvise a workaround: run `block <plan> <task_id> --reason "..."` and stop so the developer can revise the plan.
    - If sub agents are supported, non-overlapping ready leaves (see `parallel_groups` from `next <plan>`) may run in parallel; `start` enforces `write_set` conflict prevention against active `doing` tasks.
    - If sub agents are not supported, execute at most one or two leaf tasks, then stop and report progress; the developer resumes by starting a new session.
- **Sub Agent Contract**: A sub agent returns only a short summary (what was done, files changed, verification result, open issues) and records details via `handoff <plan> <task_id>`. The main agent acts as scheduler and calls `done <plan> <task_id>`, which executes the task's `verify` commands as a hard gate before marking the leaf `done`.
