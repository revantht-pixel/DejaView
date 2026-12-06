import { useEffect, useState } from 'react'
import { api } from '../api'
import { CONDITIONS, type Condition, type ProjectState, type ProjectSummary } from '../types'

const CONDITION_LABEL: Record<Condition, string> = {
  none: 'No feedback',
  generic: 'Generic tips',
  dejaview: 'Déjà View',
}

interface Props {
  projects: ProjectSummary[] | null
  slug: string | null
  state: ProjectState | null
  admin: boolean
  onSelect: (slug: string) => void
  onCreate: (name: string) => void
  apply: (p: Promise<ProjectState>) => Promise<boolean>
}

export function ProjectBar({ projects, slug, state, admin, onSelect, onCreate, apply }: Props) {
  const [creating, setCreating] = useState(false)
  const [name, setName] = useState('')
  const [tau, setTau] = useState(state?.tau ?? 0.8)

  useEffect(() => setTau(state?.tau ?? 0.8), [state?.tau])
  const noProjects = projects !== null && projects.length === 0
  const showCreate = creating || noProjects

  const submit = (e: React.FormEvent) => {
    e.preventDefault()
    if (!name.trim()) return
    onCreate(name.trim())
    setName('')
    setCreating(false)
  }

  const commitTau = () => {
    if (state && Math.abs(tau - state.tau) > 1e-6) apply(api.settings(state.slug, { tau }))
  }

  return (
    <header className="projectbar">
      <div className="projectbar-row">
        <span className="wordmark small" aria-hidden="true">DV</span>
        {!showCreate && (
          <label className="project-pick">
            <span className="sr-only">Project</span>
            <select
              value={slug ?? ''}
              onChange={(e) => (e.target.value === '__new' ? setCreating(true) : onSelect(e.target.value))}
            >
              {!slug && <option value="">Choose a project…</option>}
              {projects?.map((p) => (
                <option key={p.slug} value={p.slug}>
                  {p.name} ({p.n_panels} panels, {p.n_takes} takes)
                </option>
              ))}
              <option value="__new">+ New project…</option>
            </select>
          </label>
        )}
        {showCreate && (
          <form className="project-new" onSubmit={submit}>
            <input autoFocus placeholder="Project name, e.g. Kitchen scene" value={name} onChange={(e) => setName(e.target.value)} />
            <button className="btn primary" type="submit" disabled={!name.trim()}>Create</button>
            {!noProjects && <button className="btn ghost" type="button" onClick={() => setCreating(false)}>Cancel</button>}
          </form>
        )}
      </div>
      {state && admin && (
        <div className="projectbar-row settings-row">
          <div className="segmented" role="radiogroup" aria-label="Feedback condition">
            {CONDITIONS.map((c) => (
              <button
                key={c}
                role="radio"
                aria-checked={state.condition === c}
                onClick={() => state.condition !== c && apply(api.settings(state.slug, { condition: c }))}
              >
                {CONDITION_LABEL[c]}
              </button>
            ))}
          </div>
          <label className="tau">
            <span title="Match threshold: a take at or above this score counts as matching its panel">Pass at</span>
            <input
              type="range" min={0.5} max={0.95} step={0.05} value={tau}
              onChange={(e) => setTau(Number(e.target.value))}
              onPointerUp={commitTau} onKeyUp={commitTau} onBlur={commitTau}
            />
            <output>{Math.round(tau * 100)}%</output>
          </label>
        </div>
      )}
    </header>
  )
}
