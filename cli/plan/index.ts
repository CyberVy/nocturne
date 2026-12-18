import { spawnSync } from "node:child_process"
import fs from "node:fs"
import { CLI, type CommandContext } from "../lib/cli_builder.ts"
import {
    append_handoff,
    approve_plan,
    assert_can_complete_task,
    block_task,
    build_plan_status,
    build_task_context,
    compute_next_tasks,
    create_plan,
    mark_task_done,
    split_task,
    start_task,
    unblock_task
} from "./engine.ts"
import { parse_plan_init_input, parse_split_input, validate_task_id } from "./schema.ts"
import {
    get_plan_file_path,
    list_plan_names,
    plan_exists,
    read_plan,
    with_plan_lock,
    write_plan_atomic
} from "./storage.ts"

const MAX_VERIFY_OUTPUT_CHARS = 4000

interface VerifyCommandResult {
    command: string
    exit_code: number
    passed: boolean
    output_tail: string
}

function print_json(payload: unknown): void {
    console.log(JSON.stringify(payload, null, 2))
}

function assert_no_unknown_options(ctx: CommandContext): void {
    if (ctx.unknown.length > 0) {
        throw new Error(`Unknown option(s): ${ctx.unknown.join(", ")}`)
    }
}

function require_arg(args: string[], index: number, label: string): string {
    const value = args[index]
    if (!value) {
        throw new Error(`Missing required argument <${label}>.`)
    }
    return value
}

function read_text_input(file_option: unknown): string {
    if (typeof file_option === "string") {
        return fs.readFileSync(file_option, "utf8")
    }
    if (process.stdin.isTTY) {
        throw new Error("Expected JSON payload via stdin or --file <path>.")
    }
    return fs.readFileSync(0, "utf8")
}

function parse_json_input(file_option: unknown): unknown {
    const raw = read_text_input(file_option).trim()
    if (!raw) {
        throw new Error("Input payload is empty.")
    }
    try {
        return JSON.parse(raw)
    } catch (error) {
        throw new Error(`Invalid JSON input: ${(error as Error).message}`)
    }
}

function tail_text(text: string, max_chars: number): string {
    if (text.length <= max_chars) return text
    return `...[truncated]\n${text.slice(text.length - max_chars)}`
}

function run_verify_commands(commands: string[]): VerifyCommandResult[] {
    const results: VerifyCommandResult[] = []

    for (const command of commands) {
        const proc = spawnSync(command, {
            shell: true,
            encoding: "utf8"
        })

        const combined = [proc.stdout, proc.stderr]
            .filter((part): part is string => Boolean(part))
            .join("\n")
            .trim()
        const exit_code = proc.status ?? 1
        const result: VerifyCommandResult = {
            command,
            exit_code,
            passed: exit_code === 0 && !proc.error,
            output_tail: proc.error ? proc.error.message : tail_text(combined, MAX_VERIFY_OUTPUT_CHARS)
        }
        results.push(result)

        if (!result.passed) {
            break
        }
    }

    return results
}

function parse_handoff_notes(ctx: CommandContext): string[] {
    const note_opt = ctx.options.note
    if (Array.isArray(note_opt) && note_opt.length > 0) {
        return note_opt
    }

    const raw = read_text_input(ctx.options.file).trim()
    if (!raw) return []

    if (raw.startsWith("[") || raw.startsWith("{")) {
        try {
            const parsed = JSON.parse(raw) as unknown
            if (Array.isArray(parsed) && parsed.every((item) => typeof item === "string")) {
                return parsed
            }
            if (
                typeof parsed === "object" &&
                parsed !== null &&
                "notes" in parsed &&
                Array.isArray((parsed as { notes: unknown }).notes)
            ) {
                const notes = (parsed as { notes: unknown[] }).notes
                if (notes.every((item) => typeof item === "string")) {
                    return notes
                }
            }
        } catch {
            // Treat as plain text note if not valid JSON
        }
    }

    return [raw]
}

async function main(): Promise<void> {
    const cli = new CLI("npm run plan --")

    cli.command("list", "List all plans in .agent/plans/").action((ctx) => {
        assert_no_unknown_options(ctx)
        const plans = list_plan_names().map((name) => {
            const summary = build_plan_status(read_plan(name))
            return {
                name: summary.name,
                goal: summary.goal,
                approved: summary.approved,
                status: summary.status,
                counts: summary.counts
            }
        })
        print_json({ plans })
    })

    cli.command("init", "Create a new plan from stdin JSON or --file")
        .usage("<plan>")
        .option("-f, --file <path>", { description: "Read init JSON payload from file instead of stdin" })
        .option("--overwrite", { description: "Overwrite an existing plan with the same name" })
        .details(
            [
                "Input JSON schema:",
                "  {",
                '    "goal": "<overall plan goal>",',
                '    "tasks": [',
                "      {",
                '        "id": "T1",                   // optional; auto-assigned if omitted',
                '        "goal": "<task goal>",',
                '        "write_set": ["path/or/dir"], // repo-relative paths owned by this task',
                '        "depends_on": [],             // prerequisite task IDs',
                '        "constraints": [],            // inherited by subtasks',
                '        "acceptance": [],             // expected completion criteria',
                '        "verify": ["npm run check"],  // shell commands gated by "done" ([] if none)',
                '        "subtasks": []                // optional nested tasks',
                "      }",
                "    ]",
                "  }"
            ].join("\n")
        )
        .action((ctx) => {
            assert_no_unknown_options(ctx)
            const plan_name = require_arg(ctx.args, 0, "plan")
            const overwrite = ctx.options.overwrite === true
            const payload = parse_plan_init_input(parse_json_input(ctx.options.file))

            const summary = with_plan_lock(plan_name, () => {
                if (plan_exists(plan_name) && !overwrite) {
                    throw new Error(`Plan "${plan_name}" already exists. Resume it or pass --overwrite to replace it.`)
                }
                const plan = create_plan(plan_name, payload)
                write_plan_atomic(plan)
                return build_plan_status(plan)
            })

            print_json({
                created: true,
                path: get_plan_file_path(plan_name),
                summary
            })
        })

    cli.command("approve", "Approve a plan so its leaf tasks can be started")
        .usage("<plan>")
        .action((ctx) => {
            assert_no_unknown_options(ctx)
            const plan_name = require_arg(ctx.args, 0, "plan")

            const summary = with_plan_lock(plan_name, () => {
                const plan = read_plan(plan_name)
                approve_plan(plan)
                write_plan_atomic(plan)
                return build_plan_status(plan)
            })

            print_json({ approved: true, summary })
        })

    cli.command("status", "Show full status tree and leaf progress counts for a plan")
        .usage("<plan>")
        .action((ctx) => {
            assert_no_unknown_options(ctx)
            const plan_name = require_arg(ctx.args, 0, "plan")
            const plan = read_plan(plan_name)
            print_json(build_plan_status(plan))
        })

    cli.command("next", "Compute ready leaf tasks and conflict-free parallel groups")
        .usage("<plan>")
        .action((ctx) => {
            assert_no_unknown_options(ctx)
            const plan_name = require_arg(ctx.args, 0, "plan")
            const plan = read_plan(plan_name)
            print_json(compute_next_tasks(plan))
        })

    cli.command("get", "Fetch cold-start context for one task (including ancestors and dependency handoffs)")
        .usage("<plan> <task_id>")
        .action((ctx) => {
            assert_no_unknown_options(ctx)
            const plan_name = require_arg(ctx.args, 0, "plan")
            const task_id = validate_task_id(require_arg(ctx.args, 1, "task_id"))
            const plan = read_plan(plan_name)
            print_json(build_task_context(plan, task_id))
        })

    cli.command("split", "Split a todo/doing leaf task into subtasks from stdin JSON or --file")
        .usage("<plan> <task_id>")
        .option("-f, --file <path>", { description: "Read split JSON payload from file instead of stdin" })
        .option("--reapprove", { description: "Allow expanding parent write_set and reset plan approval" })
        .details(
            [
                "Input JSON schema:",
                '  { "subtasks": [ { "goal", "write_set", "depends_on", "constraints", "acceptance", "verify", "subtasks"? } ] }',
                "",
                "Scope rule:",
                "  Splits whose child write_set stays within the parent's write_set keep approval.",
                "  Expanding beyond the parent's write_set is rejected unless --reapprove is passed (resets approved=false)."
            ].join("\n")
        )
        .action((ctx) => {
            assert_no_unknown_options(ctx)
            const plan_name = require_arg(ctx.args, 0, "plan")
            const task_id = validate_task_id(require_arg(ctx.args, 1, "task_id"))
            const allow_reapprove = ctx.options.reapprove === true
            const payload = parse_split_input(parse_json_input(ctx.options.file))

            const result = with_plan_lock(plan_name, () => {
                const plan = read_plan(plan_name)
                const split_result = split_task(plan, task_id, payload, { allow_reapprove })
                write_plan_atomic(plan)
                return {
                    ...split_result,
                    summary: build_plan_status(plan)
                }
            })

            print_json({
                split: true,
                parent_id: task_id,
                created_ids: result.created_ids,
                requires_reapprove: result.requires_reapprove,
                summary: result.summary
            })
        })

    cli.command("start", "Transition a ready leaf task to doing")
        .usage("<plan> <task_id>")
        .action((ctx) => {
            assert_no_unknown_options(ctx)
            const plan_name = require_arg(ctx.args, 0, "plan")
            const task_id = validate_task_id(require_arg(ctx.args, 1, "task_id"))

            const task = with_plan_lock(plan_name, () => {
                const plan = read_plan(plan_name)
                const started = start_task(plan, task_id)
                write_plan_atomic(plan)
                return started
            })

            print_json({ started: true, task })
        })

    cli.command("handoff", "Append handoff notes to a task via --note, --file, or stdin")
        .usage("<plan> <task_id>")
        .option("-n, --note <text>", { repeatable: true, description: "Handoff note to append" })
        .option("-f, --file <path>", { description: "Read handoff text or JSON from file" })
        .details(
            'Input accepts repeatable --note, plain text, JSON string[], or { "notes": string[] } via --file/stdin.'
        )
        .action((ctx) => {
            assert_no_unknown_options(ctx)
            const plan_name = require_arg(ctx.args, 0, "plan")
            const task_id = validate_task_id(require_arg(ctx.args, 1, "task_id"))
            const notes = parse_handoff_notes(ctx)

            const added = with_plan_lock(plan_name, () => {
                const plan = read_plan(plan_name)
                const entries = append_handoff(plan, task_id, notes)
                write_plan_atomic(plan)
                return entries
            })

            print_json({ updated: true, task_id, added })
        })

    cli.command("done", "Run verify commands for a doing leaf task and mark it done on pass")
        .usage("<plan> <task_id>")
        .action((ctx) => {
            assert_no_unknown_options(ctx)
            const plan_name = require_arg(ctx.args, 0, "plan")
            const task_id = validate_task_id(require_arg(ctx.args, 1, "task_id"))

            // Pre-validate without holding the lock across potentially slow verify commands.
            const snapshot = read_plan(plan_name)
            const precheck_task = assert_can_complete_task(snapshot, task_id)
            const verification = run_verify_commands(precheck_task.verify)

            const failed = verification.find((entry) => !entry.passed)
            if (failed) {
                print_json({
                    done: false,
                    task_id,
                    error: `Verification command failed: ${failed.command}`,
                    verification
                })
                process.exitCode = 1
                return
            }

            const result = with_plan_lock(plan_name, () => {
                const latest = read_plan(plan_name)
                const latest_task = assert_can_complete_task(latest, task_id)
                if (JSON.stringify(latest_task.verify) !== JSON.stringify(precheck_task.verify)) {
                    throw new Error(`Task "${task_id}" verify commands changed during verification. Retry "done".`)
                }
                const completed = mark_task_done(latest, task_id)
                write_plan_atomic(latest)
                return {
                    task: completed,
                    plan_status: build_plan_status(latest).status
                }
            })

            print_json({
                done: true,
                task: result.task,
                plan_status: result.plan_status,
                verification
            })
        })

    cli.command("block", "Mark a todo/doing leaf task as blocked with a reason")
        .usage("<plan> <task_id>")
        .option("-r, --reason <text>", { description: "Reason why the task is blocked" })
        .action((ctx) => {
            assert_no_unknown_options(ctx)
            const plan_name = require_arg(ctx.args, 0, "plan")
            const task_id = validate_task_id(require_arg(ctx.args, 1, "task_id"))
            const reason = typeof ctx.options.reason === "string" ? ctx.options.reason : ""

            const task = with_plan_lock(plan_name, () => {
                const plan = read_plan(plan_name)
                const blocked = block_task(plan, task_id, reason)
                write_plan_atomic(plan)
                return blocked
            })

            print_json({ blocked: true, task })
        })

    cli.command("unblock", "Reset a blocked leaf task back to todo")
        .usage("<plan> <task_id>")
        .action((ctx) => {
            assert_no_unknown_options(ctx)
            const plan_name = require_arg(ctx.args, 0, "plan")
            const task_id = validate_task_id(require_arg(ctx.args, 1, "task_id"))

            const task = with_plan_lock(plan_name, () => {
                const plan = read_plan(plan_name)
                const unblocked = unblock_task(plan, task_id)
                write_plan_atomic(plan)
                return unblocked
            })

            print_json({ unblocked: true, task })
        })

    await cli.run(process.argv.slice(2))
}

main().catch((error) => {
    const message = error instanceof Error ? error.message : String(error)
    console.error(`Error: ${message}`)
    process.exitCode = 1
})
