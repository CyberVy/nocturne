import fs from "node:fs"
import path from "node:path"
import { validate_plan_name, type PlanFile } from "./schema.ts"

export const PLANS_ROOT_DIR = path.resolve(process.cwd(), ".agent/plans")

const LOCK_RETRY_MS = 25
const LOCK_TIMEOUT_MS = 5000
const STALE_LOCK_MS = 30000

export function get_plan_dir(plan_name: string): string {
    const valid_name = validate_plan_name(plan_name)
    return path.join(PLANS_ROOT_DIR, valid_name)
}

export function get_plan_file_path(plan_name: string): string {
    return path.join(get_plan_dir(plan_name), "plan.json")
}

export function plan_exists(plan_name: string): boolean {
    return fs.existsSync(get_plan_file_path(plan_name))
}

export function list_plan_names(): string[] {
    if (!fs.existsSync(PLANS_ROOT_DIR)) return []
    const entries = fs.readdirSync(PLANS_ROOT_DIR, { withFileTypes: true })
    return entries
        .filter((entry) => entry.isDirectory() && fs.existsSync(path.join(PLANS_ROOT_DIR, entry.name, "plan.json")))
        .map((entry) => entry.name)
        .sort()
}

export function read_plan(plan_name: string): PlanFile {
    const file_path = get_plan_file_path(plan_name)
    if (!fs.existsSync(file_path)) {
        throw new Error(`Plan "${plan_name}" does not exist at ${file_path}.`)
    }
    const raw = fs.readFileSync(file_path, "utf8")
    const parsed = JSON.parse(raw) as PlanFile
    if (!parsed || parsed.version !== 1 || typeof parsed.tasks !== "object") {
        throw new Error(`Corrupted plan file: ${file_path}`)
    }
    return parsed
}

export function write_plan_atomic(plan: PlanFile): void {
    const dir = get_plan_dir(plan.name)
    fs.mkdirSync(dir, { recursive: true })
    const file_path = path.join(dir, "plan.json")
    const temp_path = path.join(dir, `.plan.${process.pid}.${Date.now()}.tmp`)
    fs.writeFileSync(temp_path, `${JSON.stringify(plan, null, 2)}\n`, "utf8")
    fs.renameSync(temp_path, file_path)
}

function sleep_sync(ms: number): void {
    Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, ms)
}

export function with_plan_lock<T>(plan_name: string, fn: () => T): T {
    const dir = get_plan_dir(plan_name)
    fs.mkdirSync(dir, { recursive: true })
    const lock_path = path.join(dir, ".plan.lock")
    const deadline = Date.now() + LOCK_TIMEOUT_MS
    let lock_fd: number | null = null

    while (lock_fd === null) {
        try {
            lock_fd = fs.openSync(lock_path, "wx")
            fs.writeFileSync(lock_fd, `${process.pid}\n`, "utf8")
        } catch (error) {
            const code = (error as NodeJS.ErrnoException).code
            if (code !== "EEXIST") throw error

            try {
                const stat = fs.statSync(lock_path)
                if (Date.now() - stat.mtimeMs > STALE_LOCK_MS) {
                    fs.unlinkSync(lock_path)
                    continue
                }
            } catch {
                continue
            }

            if (Date.now() >= deadline) {
                throw new Error(`Timed out waiting for lock on plan "${plan_name}" (${lock_path}).`)
            }
            sleep_sync(LOCK_RETRY_MS)
        }
    }

    try {
        return fn()
    } finally {
        try {
            fs.closeSync(lock_fd)
        } catch {
            // ignore close error
        }
        try {
            fs.unlinkSync(lock_path)
        } catch {
            // ignore unlink error
        }
    }
}
