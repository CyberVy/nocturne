import {
    is_path_within,
    paths_overlap,
    type HandoffEntry,
    type PlanFile,
    type PlanInitInput,
    type SplitInput,
    type TaskNode,
    type TaskSpecInput,
    type TaskStatus
} from "./schema.ts"

export interface TaskSummaryNode {
    id: string
    goal: string
    status: TaskStatus
    is_leaf: boolean
    depends_on: string[]
    write_set: string[]
    blocked_reason?: string
    children: TaskSummaryNode[]
}

export interface PlanStatusSummary {
    name: string
    goal: string
    approved: boolean
    status: TaskStatus
    counts: {
        total_leaves: number
        todo: number
        doing: number
        done: number
        blocked: number
    }
    tree: TaskSummaryNode[]
}

export interface ReadyTaskCandidate {
    id: string
    goal: string
    write_set: string[]
    verify: string[]
    conflicts_with: string[]
}

export interface NextTasksResult {
    approved: boolean
    plan_status: TaskStatus
    doing: Array<{ id: string; goal: string; write_set: string[] }>
    blocked: Array<{ id: string; goal: string; reason?: string }>
    ready: ReadyTaskCandidate[]
    parallel_groups: string[][]
}

export interface TaskColdStartContext {
    plan: {
        name: string
        goal: string
        approved: boolean
    }
    task: TaskNode & {
        is_leaf: boolean
        derived_status: TaskStatus
        effective_depends_on: string[]
    }
    ancestors: Array<{
        id: string
        goal: string
        constraints: string[]
        write_set: string[]
        handoff: HandoffEntry[]
    }>
    dependency_handoffs: Array<{
        id: string
        goal: string
        handoff: HandoffEntry[]
    }>
}

export function is_leaf_task(task: TaskNode): boolean {
    return task.children.length === 0
}

export function get_task_or_throw(plan: PlanFile, task_id: string): TaskNode {
    const task = plan.tasks[task_id]
    if (!task) {
        throw new Error(`Task "${task_id}" not found in plan "${plan.name}".`)
    }
    return task
}

export function collect_leaf_ids(plan: PlanFile, task_id: string): string[] {
    const task = get_task_or_throw(plan, task_id)
    if (is_leaf_task(task)) {
        return [task.id]
    }
    const leaves: string[] = []
    for (const child_id of task.children) {
        leaves.push(...collect_leaf_ids(plan, child_id))
    }
    return leaves
}

export function collect_all_leaf_ids(plan: PlanFile): string[] {
    const leaves: string[] = []
    for (const root_id of plan.root_ids) {
        leaves.push(...collect_leaf_ids(plan, root_id))
    }
    return leaves
}

export function get_ancestor_ids(plan: PlanFile, task_id: string): string[] {
    const ancestors: string[] = []
    let current = get_task_or_throw(plan, task_id)
    while (current.parent_id !== null) {
        ancestors.unshift(current.parent_id)
        current = get_task_or_throw(plan, current.parent_id)
    }
    return ancestors
}

function require_leaf_status(task: TaskNode): TaskStatus {
    if (!task.status) {
        throw new Error(`Leaf task "${task.id}" is missing status.`)
    }
    return task.status
}

function aggregate_leaf_statuses(plan: PlanFile, leaf_ids: string[]): TaskStatus {
    let has_blocked = false
    let has_doing = false
    let done_count = 0

    for (const leaf_id of leaf_ids) {
        const leaf_status = require_leaf_status(plan.tasks[leaf_id])
        if (leaf_status === "blocked") has_blocked = true
        else if (leaf_status === "doing") has_doing = true
        else if (leaf_status === "done") done_count += 1
    }

    if (has_blocked) return "blocked"
    if (done_count === leaf_ids.length && leaf_ids.length > 0) return "done"
    if (has_doing || done_count > 0) return "doing"
    return "todo"
}

export function derive_task_status(plan: PlanFile, task_id: string): TaskStatus {
    const task = get_task_or_throw(plan, task_id)
    if (is_leaf_task(task)) {
        return require_leaf_status(task)
    }
    return aggregate_leaf_statuses(plan, collect_leaf_ids(plan, task_id))
}

export function derive_plan_status(plan: PlanFile): TaskStatus {
    return aggregate_leaf_statuses(plan, collect_all_leaf_ids(plan))
}

export function get_effective_dependency_targets(plan: PlanFile, task_id: string): string[] {
    const seen = new Set<string>()
    const targets: string[] = []

    for (const ancestor_id of get_ancestor_ids(plan, task_id)) {
        for (const dep of plan.tasks[ancestor_id].depends_on) {
            if (!seen.has(dep)) {
                seen.add(dep)
                targets.push(dep)
            }
        }
    }

    const task = get_task_or_throw(plan, task_id)
    for (const dep of task.depends_on) {
        if (!seen.has(dep)) {
            seen.add(dep)
            targets.push(dep)
        }
    }

    return targets
}

export function get_effective_leaf_dependencies(plan: PlanFile, task_id: string): string[] {
    const seen = new Set<string>()
    const leaf_deps: string[] = []

    for (const target_id of get_effective_dependency_targets(plan, task_id)) {
        for (const leaf_id of collect_leaf_ids(plan, target_id)) {
            if (!seen.has(leaf_id)) {
                seen.add(leaf_id)
                leaf_deps.push(leaf_id)
            }
        }
    }

    return leaf_deps
}

function is_ancestor_of(plan: PlanFile, possible_ancestor_id: string, task_id: string): boolean {
    return get_ancestor_ids(plan, task_id).includes(possible_ancestor_id)
}

export function validate_plan_graph(plan: PlanFile): void {
    for (const task of Object.values(plan.tasks)) {
        for (const dep_id of task.depends_on) {
            if (!plan.tasks[dep_id]) {
                throw new Error(`Task "${task.id}" depends on unknown task "${dep_id}".`)
            }
            if (dep_id === task.id) {
                throw new Error(`Task "${task.id}" cannot depend on itself.`)
            }
            if (is_ancestor_of(plan, dep_id, task.id)) {
                throw new Error(`Task "${task.id}" cannot depend on its ancestor "${dep_id}".`)
            }
            if (is_ancestor_of(plan, task.id, dep_id)) {
                throw new Error(`Task "${task.id}" cannot depend on its descendant "${dep_id}".`)
            }
        }
    }

    const leaf_ids = collect_all_leaf_ids(plan)
    const leaf_graph = new Map<string, string[]>()
    for (const leaf_id of leaf_ids) {
        leaf_graph.set(leaf_id, get_effective_leaf_dependencies(plan, leaf_id))
    }

    const visit_state = new Map<string, "visiting" | "visited">()
    const path_stack: string[] = []

    const visit = (node_id: string): void => {
        const state = visit_state.get(node_id)
        if (state === "visited") return
        if (state === "visiting") {
            const cycle_start = path_stack.indexOf(node_id)
            const cycle = [...path_stack.slice(cycle_start), node_id].join(" -> ")
            throw new Error(`Circular dependency detected: ${cycle}`)
        }

        visit_state.set(node_id, "visiting")
        path_stack.push(node_id)

        for (const dep_leaf of leaf_graph.get(node_id)!) {
            visit(dep_leaf)
        }

        path_stack.pop()
        visit_state.set(node_id, "visited")
    }

    for (const leaf_id of leaf_ids) {
        visit(leaf_id)
    }
}

export function find_unmet_dependencies(plan: PlanFile, task_id: string): string[] {
    const dep_leaves = get_effective_leaf_dependencies(plan, task_id)
    return dep_leaves.filter((dep_leaf_id) => derive_task_status(plan, dep_leaf_id) !== "done")
}

export function write_sets_overlap(write_set_a: string[], write_set_b: string[]): string[] {
    const overlapping: string[] = []
    for (const path_a of write_set_a) {
        for (const path_b of write_set_b) {
            if (paths_overlap(path_a, path_b)) {
                overlapping.push(`${path_a} <-> ${path_b}`)
            }
        }
    }
    return overlapping
}

export function find_out_of_scope_paths(child_write_set: string[], parent_write_set: string[]): string[] {
    if (child_write_set.length === 0) return []
    if (parent_write_set.length === 0) return child_write_set
    return child_write_set.filter(
        (child_path) => !parent_write_set.some((parent_path) => is_path_within(child_path, parent_path))
    )
}

interface ScopeViolation {
    child_id: string
    parent_id: string
    out_of_scope: string[]
    parent_scope: string[]
}

function collect_scope_violations(
    specs: TaskSpecInput[],
    parent_scope: string[] | null,
    parent_label: string | null
): ScopeViolation[] {
    const violations: ScopeViolation[] = []
    for (let i = 0; i < specs.length; i += 1) {
        const spec = specs[i]
        const id = spec.id ?? (parent_label ? `${parent_label}.${i + 1}` : `T${i + 1}`)
        if (parent_scope !== null && parent_label !== null) {
            const out_of_scope = find_out_of_scope_paths(spec.write_set, parent_scope)
            if (out_of_scope.length > 0) {
                violations.push({
                    child_id: id,
                    parent_id: parent_label,
                    out_of_scope,
                    parent_scope
                })
            }
        }
        if (spec.subtasks && spec.subtasks.length > 0) {
            violations.push(...collect_scope_violations(spec.subtasks, spec.write_set, id))
        }
    }
    return violations
}

function insert_task_specs(
    tasks: Record<string, TaskNode>,
    specs: TaskSpecInput[],
    parent_id: string | null
): string[] {
    const inserted_ids: string[] = []

    for (let i = 0; i < specs.length; i += 1) {
        const spec = specs[i]
        const id = spec.id ?? (parent_id ? `${parent_id}.${i + 1}` : `T${i + 1}`)

        if (tasks[id]) {
            throw new Error(`Duplicate task ID "${id}".`)
        }
        if (parent_id && !id.startsWith(`${parent_id}.`)) {
            throw new Error(`Child task ID "${id}" must start with "${parent_id}.".`)
        }
        if (!parent_id && id.includes(".")) {
            throw new Error(`Root task ID "${id}" cannot contain "." (expected format like "T1").`)
        }

        const has_subtasks = Boolean(spec.subtasks && spec.subtasks.length > 0)
        const node: TaskNode = {
            id,
            parent_id,
            children: [],
            goal: spec.goal,
            write_set: spec.write_set,
            depends_on: spec.depends_on,
            constraints: spec.constraints,
            acceptance: spec.acceptance,
            verify: spec.verify,
            handoff: [],
            ...(has_subtasks ? {} : { status: "todo" as const })
        }

        tasks[id] = node
        inserted_ids.push(id)

        if (spec.subtasks && spec.subtasks.length > 0) {
            node.children = insert_task_specs(tasks, spec.subtasks, id)
        }
    }

    return inserted_ids
}

export function create_plan(name: string, input: PlanInitInput): PlanFile {
    const timestamp = new Date().toISOString()
    const tasks: Record<string, TaskNode> = {}
    const root_ids = insert_task_specs(tasks, input.tasks, null)

    const scope_violations = collect_scope_violations(input.tasks, null, null)
    if (scope_violations.length > 0) {
        const first = scope_violations[0]
        throw new Error(
            `Subtask "${first.child_id}" write_set [${first.out_of_scope.join(", ")}] exceeds parent "${first.parent_id}" write_set [${first.parent_scope.join(", ")}].`
        )
    }

    const plan: PlanFile = {
        version: 1,
        name: name.trim(),
        goal: input.goal,
        approved: false,
        created_at: timestamp,
        updated_at: timestamp,
        root_ids,
        tasks
    }

    validate_plan_graph(plan)
    return plan
}

export function approve_plan(plan: PlanFile): void {
    plan.approved = true
    plan.updated_at = new Date().toISOString()
}

export function split_task(
    plan: PlanFile,
    task_id: string,
    input: SplitInput,
    options: { allow_reapprove?: boolean } = {}
): { created_ids: string[]; requires_reapprove: boolean } {
    const parent = get_task_or_throw(plan, task_id)
    if (!is_leaf_task(parent)) {
        throw new Error(`Task "${task_id}" is already split into [${parent.children.join(", ")}].`)
    }

    const current_status = require_leaf_status(parent)
    if (current_status !== "todo" && current_status !== "doing") {
        throw new Error(`Only "todo" or "doing" leaf tasks can be split; "${task_id}" is "${current_status}".`)
    }

    const scope_violations = collect_scope_violations(input.subtasks, parent.write_set, parent.id)
    const exceeds_scope = scope_violations.length > 0

    if (exceeds_scope && !options.allow_reapprove) {
        const formatted_violations = scope_violations
            .map((violation) => `${violation.child_id}: [${violation.out_of_scope.join(", ")}]`)
            .join("; ")
        throw new Error(
            `Split exceeds parent "${task_id}" write_set [${parent.write_set.join(", ")}]: ${formatted_violations}. Pass --reapprove to apply and reset plan approval.`
        )
    }

    const cloned_tasks: Record<string, TaskNode> = {}
    for (const [id, task] of Object.entries(plan.tasks)) {
        cloned_tasks[id] = {
            ...task,
            children: [...task.children],
            write_set: [...task.write_set],
            depends_on: [...task.depends_on],
            constraints: [...task.constraints],
            acceptance: [...task.acceptance],
            verify: [...task.verify],
            handoff: [...task.handoff]
        }
    }

    const created_ids = insert_task_specs(cloned_tasks, input.subtasks, task_id)
    cloned_tasks[task_id].children = created_ids
    delete cloned_tasks[task_id].status
    delete cloned_tasks[task_id].blocked_reason
    delete cloned_tasks[task_id].verified_at

    if (exceeds_scope) {
        const merged_write_set = new Set(cloned_tasks[task_id].write_set)
        const collect_descendant_write_sets = (ids: string[]): void => {
            for (const id of ids) {
                const node = cloned_tasks[id]
                for (const p of node.write_set) {
                    merged_write_set.add(p)
                }
                if (node.children.length > 0) {
                    collect_descendant_write_sets(node.children)
                }
            }
        }
        collect_descendant_write_sets(created_ids)
        cloned_tasks[task_id].write_set = Array.from(merged_write_set)
    }

    const candidate_plan: PlanFile = {
        ...plan,
        tasks: cloned_tasks
    }
    validate_plan_graph(candidate_plan)

    plan.tasks = cloned_tasks
    let requires_reapprove = false
    if (exceeds_scope && plan.approved) {
        plan.approved = false
        requires_reapprove = true
    }
    plan.updated_at = new Date().toISOString()

    return { created_ids, requires_reapprove }
}

export function start_task(plan: PlanFile, task_id: string): TaskNode {
    if (!plan.approved) {
        throw new Error(`Plan "${plan.name}" is not approved yet. Run "approve ${plan.name}" after developer review.`)
    }

    const task = get_task_or_throw(plan, task_id)
    if (!is_leaf_task(task)) {
        throw new Error(
            `Task "${task_id}" is a container node (children: ${task.children.join(", ")}). Only leaf tasks can be started.`
        )
    }

    const current_status = require_leaf_status(task)
    if (current_status === "doing") {
        throw new Error(
            `Task "${task_id}" is already "doing" (possibly interrupted). Inspect git status/diff before continuing or resetting.`
        )
    }
    if (current_status !== "todo") {
        throw new Error(`Task "${task_id}" cannot be started from status "${current_status}".`)
    }

    const unmet = find_unmet_dependencies(plan, task_id)
    if (unmet.length > 0) {
        throw new Error(`Task "${task_id}" has unmet dependencies: ${unmet.join(", ")}.`)
    }

    const conflicts: string[] = []
    for (const leaf_id of collect_all_leaf_ids(plan)) {
        if (leaf_id === task_id) continue
        const other = plan.tasks[leaf_id]
        if (other.status !== "doing") continue
        const overlaps = write_sets_overlap(task.write_set, other.write_set)
        if (overlaps.length > 0) {
            conflicts.push(`${other.id} (${overlaps.join(", ")})`)
        }
    }
    if (conflicts.length > 0) {
        throw new Error(`Task "${task_id}" write_set conflicts with active doing tasks: ${conflicts.join("; ")}.`)
    }

    task.status = "doing"
    plan.updated_at = new Date().toISOString()
    return task
}

export function append_handoff(plan: PlanFile, task_id: string, notes: string[]): HandoffEntry[] {
    const task = get_task_or_throw(plan, task_id)
    const cleaned = notes.map((note) => note.trim()).filter(Boolean)
    if (cleaned.length === 0) {
        throw new Error("At least one non-empty handoff note is required.")
    }

    const timestamp = new Date().toISOString()
    const added: HandoffEntry[] = cleaned.map((note) => ({ at: timestamp, note }))
    task.handoff.push(...added)
    plan.updated_at = timestamp
    return added
}

export function assert_can_complete_task(plan: PlanFile, task_id: string): TaskNode {
    const task = get_task_or_throw(plan, task_id)
    if (!is_leaf_task(task)) {
        throw new Error(`Task "${task_id}" is a container node. Its status is derived from its subtasks.`)
    }
    const current_status = require_leaf_status(task)
    if (current_status !== "doing") {
        throw new Error(`Task "${task_id}" must be "doing" before marking done (current status: "${current_status}").`)
    }
    return task
}

export function mark_task_done(plan: PlanFile, task_id: string): TaskNode {
    const task = get_task_or_throw(plan, task_id)
    const timestamp = new Date().toISOString()
    task.status = "done"
    delete task.blocked_reason
    task.verified_at = timestamp
    plan.updated_at = timestamp
    return task
}

export function block_task(plan: PlanFile, task_id: string, reason: string): TaskNode {
    const trimmed_reason = reason.trim()
    if (!trimmed_reason) {
        throw new Error("A non-empty --reason is required to block a task.")
    }

    const task = get_task_or_throw(plan, task_id)
    if (!is_leaf_task(task)) {
        throw new Error(`Task "${task_id}" is a container node. Block a specific leaf task instead.`)
    }

    const current_status = require_leaf_status(task)
    if (current_status !== "todo" && current_status !== "doing") {
        throw new Error(`Task "${task_id}" cannot be blocked from status "${current_status}".`)
    }

    const timestamp = new Date().toISOString()
    task.status = "blocked"
    task.blocked_reason = trimmed_reason
    task.handoff.push({ at: timestamp, note: `[BLOCKED] ${trimmed_reason}` })
    plan.updated_at = timestamp
    return task
}

export function unblock_task(plan: PlanFile, task_id: string): TaskNode {
    const task = get_task_or_throw(plan, task_id)
    if (!is_leaf_task(task)) {
        throw new Error(`Task "${task_id}" is a container node. Unblock a specific leaf task instead.`)
    }
    const current_status = require_leaf_status(task)
    if (current_status !== "blocked") {
        throw new Error(`Task "${task_id}" is not blocked (current status: "${current_status}").`)
    }

    task.status = "todo"
    delete task.blocked_reason
    plan.updated_at = new Date().toISOString()
    return task
}

function build_summary_node(plan: PlanFile, task_id: string): TaskSummaryNode {
    const task = get_task_or_throw(plan, task_id)
    const is_leaf = is_leaf_task(task)
    return {
        id: task.id,
        goal: task.goal,
        status: derive_task_status(plan, task.id),
        is_leaf,
        depends_on: task.depends_on,
        write_set: task.write_set,
        ...(task.blocked_reason ? { blocked_reason: task.blocked_reason } : {}),
        children: task.children.map((child_id) => build_summary_node(plan, child_id))
    }
}

export function build_plan_status(plan: PlanFile): PlanStatusSummary {
    const leaves = collect_all_leaf_ids(plan)
    const counts = {
        total_leaves: leaves.length,
        todo: 0,
        doing: 0,
        done: 0,
        blocked: 0
    }

    for (const leaf_id of leaves) {
        const status = require_leaf_status(plan.tasks[leaf_id])
        counts[status] += 1
    }

    return {
        name: plan.name,
        goal: plan.goal,
        approved: plan.approved,
        status: derive_plan_status(plan),
        counts,
        tree: plan.root_ids.map((root_id) => build_summary_node(plan, root_id))
    }
}

export function compute_next_tasks(plan: PlanFile): NextTasksResult {
    const all_leaves = collect_all_leaf_ids(plan)
    const doing: Array<{ id: string; goal: string; write_set: string[] }> = []
    const blocked: NextTasksResult["blocked"] = []

    for (const leaf_id of all_leaves) {
        const task = plan.tasks[leaf_id]
        const status = require_leaf_status(task)
        if (status === "doing") {
            doing.push({ id: task.id, goal: task.goal, write_set: task.write_set })
        } else if (status === "blocked") {
            blocked.push({ id: task.id, goal: task.goal, reason: task.blocked_reason })
        }
    }

    const ready_tasks: TaskNode[] = []
    for (const leaf_id of all_leaves) {
        const task = plan.tasks[leaf_id]
        if (require_leaf_status(task) !== "todo") continue
        if (find_unmet_dependencies(plan, leaf_id).length > 0) continue

        const conflicts_with_doing = doing.some(
            (active) => write_sets_overlap(task.write_set, active.write_set).length > 0
        )
        if (conflicts_with_doing) continue

        ready_tasks.push(task)
    }

    const ready: ReadyTaskCandidate[] = ready_tasks.map((task) => {
        const conflicts_with = ready_tasks
            .filter((other) => other.id !== task.id && write_sets_overlap(task.write_set, other.write_set).length > 0)
            .map((other) => other.id)

        return {
            id: task.id,
            goal: task.goal,
            write_set: task.write_set,
            verify: task.verify,
            conflicts_with
        }
    })

    const parallel_groups: string[][] = []
    for (const candidate of ready_tasks) {
        let placed = false
        for (const group of parallel_groups) {
            const has_conflict = group.some(
                (member_id) => write_sets_overlap(candidate.write_set, plan.tasks[member_id].write_set).length > 0
            )
            if (!has_conflict) {
                group.push(candidate.id)
                placed = true
                break
            }
        }
        if (!placed) {
            parallel_groups.push([candidate.id])
        }
    }

    return {
        approved: plan.approved,
        plan_status: derive_plan_status(plan),
        doing,
        blocked,
        ready,
        parallel_groups
    }
}

export function build_task_context(plan: PlanFile, task_id: string): TaskColdStartContext {
    const task = get_task_or_throw(plan, task_id)
    const ancestor_ids = get_ancestor_ids(plan, task_id)
    const effective_depends_on = get_effective_dependency_targets(plan, task_id)

    const dep_node_ids = new Set<string>(effective_depends_on)
    for (const leaf_id of get_effective_leaf_dependencies(plan, task_id)) {
        dep_node_ids.add(leaf_id)
    }

    const dependency_handoffs = Array.from(dep_node_ids)
        .map((id) => plan.tasks[id])
        .filter((node) => node.handoff.length > 0)
        .map((node) => ({
            id: node.id,
            goal: node.goal,
            handoff: node.handoff
        }))

    return {
        plan: {
            name: plan.name,
            goal: plan.goal,
            approved: plan.approved
        },
        task: {
            ...task,
            is_leaf: is_leaf_task(task),
            derived_status: derive_task_status(plan, task_id),
            effective_depends_on
        },
        ancestors: ancestor_ids.map((ancestor_id) => {
            const ancestor = plan.tasks[ancestor_id]
            return {
                id: ancestor.id,
                goal: ancestor.goal,
                constraints: ancestor.constraints,
                write_set: ancestor.write_set,
                handoff: ancestor.handoff
            }
        }),
        dependency_handoffs
    }
}
