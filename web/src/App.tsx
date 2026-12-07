import { useCallback, useEffect, useRef, useState } from 'react'
import { api, DEMO } from './api'
import type { Job, ProjectState, ProjectSummary } from './types'
import { ProjectBar } from './components/ProjectBar'
import { JobStrip } from './components/JobStrip'
import { Toasts, type Toast } from './components/Toasts'
import { TakesSection } from './components/Takes'
import { CoverageBoard } from './components/Coverage'
import { PanelsSection } from './components/Panels'
import { RoughCut } from './components/RoughCut'
import { AgentBox } from './components/AgentBox'
import { PilotPanel } from './components/PilotPanel'

type Tab = 'takes' | 'board' | 'plan' | 'cut'

const LS_SLUG = 'dv.slug'
const LS_ADMIN = 'dv.admin'

function initialAdmin(): boolean {
  const q = new URLSearchParams(window.location.search).get('admin')
  if (q === '1') localStorage.setItem(LS_ADMIN, '1')
  if (q === '0') localStorage.removeItem(LS_ADMIN)
  return localStorage.getItem(LS_ADMIN) === '1'
}

export interface Ctx {
  state: ProjectState
  admin: boolean
  /** Run a call that returns the new project state; errors become toasts. */
  apply: (p: Promise<ProjectState>) => Promise<boolean>
  /** Start a background job and poll it to completion, then refetch state. */
  runJob: (p: Promise<Job>, label: string) => Promise<void>
  toast: (msg: string) => void
  jobRunning: boolean
}

export default function App() {
  const [projects, setProjects] = useState<ProjectSummary[] | null>(null)
  const [slug, setSlug] = useState<string | null>(() => localStorage.getItem(LS_SLUG))
  const [state, setState] = useState<ProjectState | null>(null)
  const [job, setJob] = useState<{ job: Job; label: string } | null>(null)
  const [toasts, setToasts] = useState<Toast[]>([])
  const [admin, setAdmin] = useState(initialAdmin)
  const [tab, setTab] = useState<Tab>('takes')
  const [takeFilter, setTakeFilter] = useState<string>('all')
  const toastId = useRef(0)

  const toast = useCallback((msg: string) => {
    const id = ++toastId.current
    setToasts((t) => [...t, { id, msg }])
    window.setTimeout(() => setToasts((t) => t.filter((x) => x.id !== id)), 10000)
  }, [])

  const errToast = useCallback((e: unknown) => toast(e instanceof Error ? e.message : String(e)), [toast])

  const loadProjects = useCallback(async () => {
    try {
      const list = await api.projects()
      setProjects(list)
      // The static demo has nothing to create: open its project straight away.
      if (DEMO && list.length) setSlug((cur) => (cur && list.some((p) => p.slug === cur) ? cur : list[0].slug))
    } catch (e) {
      errToast(e)
      setProjects([])
    }
  }, [errToast])

  const refresh = useCallback(async () => {
    if (!slug) return
    try {
      setState(await api.project(slug))
    } catch (e) {
      errToast(e)
      // A stale slug (project deleted) shouldn't trap the user.
      setSlug(null)
      setState(null)
      localStorage.removeItem(LS_SLUG)
    }
  }, [slug, errToast])

  useEffect(() => {
    loadProjects()
  }, [loadProjects])

  useEffect(() => {
    setState(null)
    setTakeFilter('all')
    if (slug) localStorage.setItem(LS_SLUG, slug)
    refresh()
  }, [slug]) // eslint-disable-line react-hooks/exhaustive-deps

  // Another device (phone vs. Mac) may have changed things while this tab was in the background.
  useEffect(() => {
    const onFocus = () => {
      if (document.visibilityState === 'visible') refresh()
    }
    document.addEventListener('visibilitychange', onFocus)
    return () => document.removeEventListener('visibilitychange', onFocus)
  }, [refresh])

  const apply = useCallback(
    async (p: Promise<ProjectState>) => {
      try {
        setState(await p)
        return true
      } catch (e) {
        errToast(e)
        return false
      }
    },
    [errToast],
  )

  const runJob = useCallback(
    async (p: Promise<Job>, label: string) => {
      let j: Job
      try {
        j = await p
      } catch (e) {
        errToast(e)
        return
      }
      setJob({ job: j, label })
      while (j.status === 'running') {
        await new Promise((r) => setTimeout(r, 700))
        try {
          j = await api.job(j.id)
        } catch (e) {
          errToast(e)
          break
        }
        setJob({ job: j, label })
      }
      if (j.status === 'error') toast(`${label} failed: ${j.message}`)
      await refresh()
      loadProjects()
      window.setTimeout(() => setJob((cur) => (cur?.job.id === j.id ? null : cur)), j.status === 'error' ? 0 : 2500)
    },
    [errToast, toast, refresh, loadProjects],
  )

  const createProject = async (name: string) => {
    try {
      const s = await api.createProject(name)
      setSlug(s.slug)
      setState(s)
      loadProjects()
    } catch (e) {
      errToast(e)
    }
  }

  const exitAdmin = () => {
    localStorage.removeItem(LS_ADMIN)
    setAdmin(false)
    const u = new URL(window.location.href)
    u.searchParams.delete('admin')
    window.history.replaceState(null, '', u)
  }

  const ctx: Ctx | null = state && { state, admin, apply, runJob, toast, jobRunning: !!job && job.job.status === 'running' }
  const boardVisible = !!state && (state.condition === 'dejaview' || admin)
  const activeTab: Tab = tab === 'board' && !boardVisible ? 'takes' : tab

  const showPanelTakes = (panel: number) => {
    setTakeFilter(String(panel))
    setTab('takes')
    document.getElementById('takes')?.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }

  const tabs: { id: Tab; label: string; show: boolean }[] = [
    { id: 'takes', label: 'Takes', show: true },
    { id: 'board', label: 'Board', show: boardVisible },
    { id: 'plan', label: 'Storyboard', show: true },
    { id: 'cut', label: 'Cut', show: true },
  ]

  return (
    <div className="app" data-tab={activeTab}>
      {DEMO && (
        <div className="admin-banner demo-banner" role="status">
          <span>
            Read-only demo: synthetic takes, already checked. Importing, re-scoring and the editing agent need the{' '}
            <a href="https://github.com/revantht-pixel/DejaView">local app</a>.
          </span>
        </div>
      )}
      {admin && (
        <div className="admin-banner" role="status">
          <span>Experimenter view: you see every detail, whatever the condition.</span>
          <button className="link" onClick={exitAdmin}>Exit</button>
        </div>
      )}
      <ProjectBar
        projects={projects}
        slug={slug}
        state={state}
        admin={admin}
        onSelect={setSlug}
        onCreate={createProject}
        apply={apply}
      />
      {job && <JobStrip job={job.job} label={job.label} />}

      {!slug && projects && (
        <main className="empty-app">
          <h1 className="wordmark">Déjà View</h1>
          <p>Create a project for this shoot to start. Add your storyboard panels, then import takes after each scene.</p>
        </main>
      )}
      {slug && !ctx && <main className="empty-app"><p className="dim">Loading project…</p></main>}

      {ctx && (
        <main className="layout">
          <section className="col-main" data-section="takes" id="takes">
            <TakesSection ctx={ctx} filter={takeFilter} setFilter={setTakeFilter} />
          </section>
          <aside className="col-side">
            {boardVisible && (
              <section data-section="board" id="board">
                <CoverageBoard ctx={ctx} onOpenPanel={showPanelTakes} />
              </section>
            )}
            <section data-section="plan" id="plan">
              <PanelsSection ctx={ctx} />
            </section>
            <section data-section="cut" id="cut">
              <RoughCut ctx={ctx} />
              <AgentBox ctx={ctx} onDone={refresh} />
              {admin && <PilotPanel ctx={ctx} />}
            </section>
          </aside>
        </main>
      )}

      {ctx && (
        <nav className="tabbar" aria-label="Sections">
          {tabs
            .filter((t) => t.show)
            .map((t) => (
              <button key={t.id} aria-current={activeTab === t.id ? 'page' : undefined} onClick={() => { setTab(t.id); window.scrollTo({ top: 0 }) }}>
                {t.label}
              </button>
            ))}
        </nav>
      )}
      <Toasts toasts={toasts} dismiss={(id) => setToasts((t) => t.filter((x) => x.id !== id))} />
    </div>
  )
}
