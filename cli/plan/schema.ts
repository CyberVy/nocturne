export type TaskStatus = "todo" | "doing" | "done" | "blocked"

export interface HandoffEntry {
    at: string
    note: string
}

export interface TaskNode {
    id: string
    parent_id: string | null
    children: string[]
    goal: string
    write_set: string[]
    depends_on: string[]
    constraints: string[]
    acceptance: string[]
    verify: string[]
    handoff: HandoffEntry[]
    /** Stored only on leaf nodes; container node status is always derived. */
    status?: TaskStatus
    blocked_reason?: string
    verified_at?: string
}

export interface PlanFile {
    version: 1
    name: string
    goal: string
    approved: boolean
    created_at: string
    updated_at: string
    root_ids: string[]
    tasks: Record<string, TaskNode>
}

export interface TaskSpecInput {
    id?: string
    goal: string
    write_set: string[]
    depends_on: string[]
    constraints: string[]
    acceptance: string[]
    verify: string[]
    subtasks?: TaskSpecInput[]
}

export interface PlanInitInput {
    goal: string
    tasks: TaskSpecInput[]
}

export interface SplitInput {
    subtasks: TaskSpecInput[]
}

const PLAN_NAME_PATTERN = /^[a-z0-9][a-z0-9._-]*$/
const TASK_ID_PATTERN = /^T[1-9]\d*(\.[1-9]\d*)*$/

export function validate_plan_name(name: string): string {
    const trimmed = name.trim()
    if (!trimmed || !PLAN_NAME_PATTERN.test(trimmed)) {
        throw new Error(
            `Invalid plan name "${name}". Use lowercase letters, digits, ".", "_", or "-" starting with a letter or digit.`
        )
    }
    return trimmed
}

export function validate_task_id(task_id: string): string {
    const trimmed = task_id.trim()
    if (!TASK_ID_PATTERN.test(trimmed)) {
        throw new Error(`Invalid task ID "${task_id}". Expected format like "T1", "T1.1", "T2.1.3".`)
    }
    return trimmed
}

export function normalize_scope_path(raw_path: string): string {
    const cleaned = raw_path.trim().replace(/\\/g, "/").replace(/\/+/g, "/")
    if (!cleaned) {
        throw new Error("write_set entries must be non-empty relative paths.")
    }
    if (cleaned.startsWith("/") || /^[a-zA-Z]:\//.test(cleaned)) {
        throw new Error(`write_set path must be repository-relative, got "${raw_path}".`)
    }

    const stripped = cleaned.replace(/^(\.\/)+/, "").replace(/\/+$/, "")
    const normalized = stripped === "" ? "." : stripped
    const segments = normalized.split("/")
    if (segments.some((segment) => segment === "..")) {
        throw new Error(`write_set path cannot contain "..", got "${raw_path}".`)
    }

    return normalized
}

export function is_path_within(child_path: string, parent_path: string): boolean {
    if (parent_path === ".") return true
    if (child_path === ".") return false
    return child_path === parent_path || child_path.startsWith(`${parent_path}/`)
}

export function paths_overlap(path_a: string, path_b: string): boolean {
    return is_path_within(path_a, path_b) || is_path_within(path_b, path_a)
}

function is_record(value: unknown): value is Record<string, unknown> {
    return typeof value === "object" && value !== null && !Array.isArray(value)
}

function parse_required_string(obj: Record<string, unknown>, field: string, context: string): string {
    const value = obj[field]
    if (typeof value !== "string" || value.trim().length === 0) {
        throw new Error(`${context}: "${field}" must be a non-empty string.`)
    }
    return value.trim()
}

function parse_string_list(obj: Record<string, unknown>, field: string, context: string): string[] {
    const value = obj[field]
    if (value === undefined) return []
    if (!Array.isArray(value)) {
        throw new Error(`${context}: "${field}" must be an array of strings.`)
    }
    const result: string[] = []
    for (let i = 0; i < value.length; i += 1) {
        const item = value[i]
        if (typeof item !== "string" || item.trim().length === 0) {
            throw new Error(`${context}: "${field}[${i}]" must be a non-empty string.`)
        }
        result.push(item.trim())
    }
    return result
}

function parse_task_spec(raw: unknown, context: string): TaskSpecInput {
    if (!is_record(raw)) {
        throw new Error(`${context}: task specification must be an object.`)
    }

    let id: string | undefined
    if (raw.id !== undefined) {
        if (typeof raw.id !== "string") {
            throw new Error(`${context}: "id" must be a string when provided.`)
        }
        id = validate_task_id(raw.id)
    }

    const goal = parse_required_string(raw, "goal", context)
    const write_set = Array.from(new Set(parse_string_list(raw, "write_set", context).map(normalize_scope_path)))
    const depends_on = Array.from(new Set(parse_string_list(raw, "depends_on", context).map(validate_task_id)))
    const constraints = parse_string_list(raw, "constraints", context)
    const acceptance = parse_string_list(raw, "acceptance", context)
    const verify = parse_string_list(raw, "verify", context)

    let subtasks: TaskSpecInput[] | undefined
    if (raw.subtasks !== undefined) {
        if (!Array.isArray(raw.subtasks)) {
            throw new Error(`${context}: "subtasks" must be an array.`)
        }
        if (raw.subtasks.length > 0 && raw.subtasks.length < 2) {
            throw new Error(`${context}: "subtasks" must contain at least 2 items when splitting a task.`)
        }
        subtasks = raw.subtasks.map((child, idx) => parse_task_spec(child, `${context}.subtasks[${idx}]`))
    }

    return {
        ...(id ? { id } : {}),
        goal,
        write_set,
        depends_on,
        constraints,
        acceptance,
        verify,
        ...(subtasks && subtasks.length > 0 ? { subtasks } : {})
    }
}

export function parse_plan_init_input(raw: unknown): PlanInitInput {
    if (!is_record(raw)) {
        throw new Error("Plan init payload must be a JSON object.")
    }

    const goal = parse_required_string(raw, "goal", "init")
    if (!Array.isArray(raw.tasks) || raw.tasks.length === 0) {
        throw new Error('init: "tasks" must be a non-empty array.')
    }

    const tasks = raw.tasks.map((task, idx) => parse_task_spec(task, `tasks[${idx}]`))
    return { goal, tasks }
}

export function parse_split_input(raw: unknown): SplitInput {
    if (Array.isArray(raw)) {
        if (raw.length < 2) {
            throw new Error("split: provide at least 2 subtasks.")
        }
        return {
            subtasks: raw.map((task, idx) => parse_task_spec(task, `subtasks[${idx}]`))
        }
    }

    if (!is_record(raw)) {
        throw new Error('split: payload must be a JSON object with "subtasks" or an array of subtasks.')
    }

    const list = raw.subtasks
    if (!Array.isArray(list) || list.length < 2) {
        throw new Error('split: "subtasks" must be an array with at least 2 subtasks.')
    }

    return {
        subtasks: list.map((task, idx) => parse_task_spec(task, `subtasks[${idx}]`))
    }
}
