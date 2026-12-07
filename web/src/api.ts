import type {
  AgentReply, Condition, ExportResult, Job, PanelPatch, ProjectState, ProjectSummary, TakePatch,
} from './types'

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

function detailText(detail: unknown): string {
  if (typeof detail === 'string') return detail
  if (Array.isArray(detail)) {
    // FastAPI validation errors: [{loc, msg, ...}]
    return detail
      .map((d) => (d && typeof d === 'object' && 'msg' in d ? `${(d as { loc?: unknown[] }).loc?.slice(-1)[0] ?? ''}: ${(d as { msg: string }).msg}` : String(d)))
      .join('; ')
  }
  return JSON.stringify(detail)
}

async function req<T>(method: string, path: string, body?: unknown): Promise<T> {
  const init: RequestInit = { method }
  if (body instanceof FormData) init.body = body
  else if (body !== undefined) {
    init.body = JSON.stringify(body)
    init.headers = { 'content-type': 'application/json' }
  }
  let res: Response
  try {
    res = await fetch(path, init)
  } catch {
    throw new ApiError(0, 'Can’t reach the Mac. Check that the server is running and you’re on the same Wi‑Fi.')
  }
  const text = await res.text()
  let data: unknown = null
  try {
    data = text ? JSON.parse(text) : null
  } catch {
    data = text
  }
  if (!res.ok) {
    const detail = data && typeof data === 'object' && 'detail' in data ? (data as { detail: unknown }).detail : data
    throw new ApiError(res.status, `${res.status}: ${detailText(detail) || res.statusText}`)
  }
  return data as T
}

const P = (slug: string) => `/api/projects/${encodeURIComponent(slug)}`

/** Built with VITE_DEMO=1: a read-only snapshot served as static files (see scripts/export_static_demo.py). */
export const DEMO = import.meta.env.VITE_DEMO === '1'

const demoCache = new Map<string, ProjectState>()

async function demoJson<T>(path: string): Promise<T> {
  const res = await fetch(path)
  if (!res.ok) throw new ApiError(res.status, `${res.status}: demo data missing (${path})`)
  return (await res.json()) as T
}

async function demoProject(slug: string): Promise<ProjectState> {
  const hit = demoCache.get(slug)
  if (hit) return hit
  const s = await demoJson<ProjectState>(`/demo/${encodeURIComponent(slug)}.json`)
  demoCache.set(slug, s)
  return s
}

const readOnly = (what: string) => (): Promise<never> =>
  Promise.reject(new ApiError(0, `Read-only demo: ${what} needs the local app and its models. See the README to run it.`))

const demoApi: typeof liveApi = {
  health: async () => ({ ok: true, ollama: false, web_built: true }),
  projects: () => demoJson<ProjectSummary[]>('/demo/projects.json'),
  createProject: readOnly('creating a project'),
  project: demoProject,
  // The study switch works offline: every take carries its view under each condition.
  settings: async (slug, s) => {
    if (s.tau !== undefined) return readOnly('re-scoring with a new threshold')()
    const cur = await demoProject(slug)
    const condition = (s.condition as Condition | undefined) ?? cur.condition
    const next: ProjectState = {
      ...cur,
      condition,
      takes: cur.takes.map((t) => ({ ...t, view: t.views?.[condition] ?? t.view })),
    }
    demoCache.set(slug, next)
    return next
  },
  uploadPanels: readOnly('reading storyboard panels'),
  addTypedPanel: readOnly('adding a panel'),
  editPanel: readOnly('editing a panel'),
  deletePanel: readOnly('deleting a panel'),
  rereadPanel: readOnly('reading a panel'),
  importFolder: readOnly('importing takes'),
  uploadTakes: readOnly('importing takes'),
  patchTake: readOnly('changing a take'),
  deleteTake: readOnly('deleting a take'),
  exportOtio: async (slug) => {
    const e = (await demoProject(slug)).exports.at(-1)
    if (!e) return readOnly('exporting a timeline')()
    return { path: e.name, url: e.url }
  },
  agent: readOnly('the editing agent'),
  logEvent: async () => ({ ok: true }),
  job: readOnly('background jobs'),
}

const liveApi = {
  health: () => req<{ ok: boolean; ollama: boolean; web_built: boolean }>('GET', '/api/health'),
  projects: () => req<ProjectSummary[]>('GET', '/api/projects'),
  createProject: (name: string) => req<ProjectState>('POST', '/api/projects', { name }),
  project: (slug: string) => req<ProjectState>('GET', P(slug)),
  settings: (slug: string, s: { condition?: string; tau?: number }) => req<ProjectState>('PUT', `${P(slug)}/settings`, s),

  uploadPanels: (slug: string, files: File[], read: boolean) => {
    const fd = new FormData()
    files.forEach((f) => fd.append('files', f))
    fd.append('read', String(read))
    return req<Job>('POST', `${P(slug)}/panels`, fd)
  },
  addTypedPanel: (slug: string) => req<ProjectState>('POST', `${P(slug)}/panels/typed`, {}),
  editPanel: (slug: string, n: number, patch: PanelPatch) => req<ProjectState>('PUT', `${P(slug)}/panels/${n}`, patch),
  deletePanel: (slug: string, n: number) => req<ProjectState>('DELETE', `${P(slug)}/panels/${n}`),
  rereadPanel: (slug: string, n: number) => req<Job>('POST', `${P(slug)}/panels/${n}/read`),

  importFolder: (slug: string, folder: string) => req<Job>('POST', `${P(slug)}/import`, { folder }),
  uploadTakes: (slug: string, files: File[]) => {
    const fd = new FormData()
    files.forEach((f) => fd.append('files', f))
    return req<Job>('POST', `${P(slug)}/takes`, fd)
  },
  patchTake: (slug: string, id: string, patch: TakePatch) => req<ProjectState>('PUT', `${P(slug)}/takes/${encodeURIComponent(id)}`, patch),
  deleteTake: (slug: string, id: string) => req<ProjectState>('DELETE', `${P(slug)}/takes/${encodeURIComponent(id)}`),

  exportOtio: (slug: string) => req<ExportResult>('POST', `${P(slug)}/export`),
  agent: (slug: string, message: string) => req<AgentReply>('POST', `${P(slug)}/agent`, { message }),
  logEvent: (slug: string, kind: string, data: Record<string, unknown> = {}) => req<{ ok: boolean }>('POST', `${P(slug)}/events`, { kind, data }),

  job: (id: string) => req<Job>('GET', `/api/jobs/${id}`),
}

export const api: typeof liveApi = DEMO ? demoApi : liveApi
