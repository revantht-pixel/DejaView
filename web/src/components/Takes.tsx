import { useMemo, useRef, useState } from 'react'
import { api, DEMO } from '../api'
import type { Ctx } from '../App'
import { FIELD_LABEL, pct } from '../labels'
import type { Panel, Take } from '../types'
import { Keyframe } from './Keyframe'
import { StatusTape } from './StatusTape'

const LS_FOLDER = 'dv.folder'

export function TakesSection({ ctx, filter, setFilter }: { ctx: Ctx; filter: string; setFilter: (f: string) => void }) {
  const { state } = ctx
  const [folder, setFolder] = useState(() => localStorage.getItem(LS_FOLDER) ?? '')
  const fileRef = useRef<HTMLInputElement>(null)

  const panelOf = (t: Take) => t.result?.panel ?? null
  const takes = useMemo(() => {
    const sorted = [...state.takes].sort(
      (a, b) => (b.imported_at ?? 0) - (a.imported_at ?? 0) || b.take_id.localeCompare(a.take_id),
    )
    if (filter === 'all' || !(ctx.admin || state.condition === 'dejaview')) return sorted
    if (filter === 'none') return sorted.filter((t) => panelOf(t) == null)
    return sorted.filter((t) => String(panelOf(t)) === filter)
  }, [state.takes, state.condition, ctx.admin, filter])

  const importFolder = (e: React.FormEvent) => {
    e.preventDefault()
    const f = folder.trim()
    if (!f) return
    localStorage.setItem(LS_FOLDER, f)
    ctx.runJob(api.importFolder(state.slug, f), 'Importing takes')
  }

  const upload = (files: FileList | null) => {
    if (!files?.length) return
    ctx.runJob(api.uploadTakes(state.slug, Array.from(files)), `Uploading ${files.length} take${files.length > 1 ? 's' : ''}`)
    if (fileRef.current) fileRef.current.value = ''
  }

  const unassigned = state.takes.filter((t) => panelOf(t) == null).length
  // Filtering by matched panel would reveal the matcher's output in the no-feedback conditions.
  const canFilter = ctx.admin || state.condition === 'dejaview'

  return (
    <>
      <div className="section-head">
        <h2>Takes</h2>
        <span className="count">{state.takes.length}</span>
      </div>

      {!DEMO && <div className="import-bar">
        <form className="import-folder" onSubmit={importFolder}>
          <label htmlFor="folder" className="field-label">Folder on the Mac</label>
          <div className="inline">
            <input
              id="folder" className="mono" placeholder="/Users/me/footage/scene1"
              value={folder} onChange={(e) => setFolder(e.target.value)}
              autoCapitalize="off" autoCorrect="off" spellCheck={false}
            />
            <button className="btn primary" disabled={!folder.trim() || ctx.jobRunning}>Import</button>
          </div>
        </form>
        <div className="import-upload">
          <span className="field-label">Or from this device</span>
          <label className={`btn file-btn ${ctx.jobRunning ? 'disabled' : ''}`}>
            Upload takes
            <input ref={fileRef} type="file" accept="video/*" multiple disabled={ctx.jobRunning} onChange={(e) => upload(e.target.files)} />
          </label>
        </div>
      </div>}

      {state.takes.length > 0 && canFilter && (
        <div className="filter-row" role="group" aria-label="Filter takes by panel">
          <FilterChip id="all" cur={filter} set={setFilter}>All</FilterChip>
          {state.panels.map((p) => (
            <FilterChip key={p.panel} id={String(p.panel)} cur={filter} set={setFilter}>P{p.panel}</FilterChip>
          ))}
          {unassigned > 0 && <FilterChip id="none" cur={filter} set={setFilter}>Unmatched</FilterChip>}
        </div>
      )}

      {state.takes.length === 0 ? (
        <div className="empty">
          <p>No takes yet. After each scene, import the card’s folder on the Mac or upload clips from your phone. Each take is checked against its storyboard panel.</p>
          {state.panels.length === 0 && <p className="dim">Add your storyboard panels first so takes have something to match.</p>}
        </div>
      ) : takes.length === 0 ? (
        <div className="empty"><p>No takes for this panel yet.</p></div>
      ) : (
        <div className="take-list">
          {takes.map((t) => (
            <TakeCard key={t.take_id} take={t} ctx={ctx} />
          ))}
        </div>
      )}
    </>
  )
}

function FilterChip({ id, cur, set, children }: { id: string; cur: string; set: (s: string) => void; children: React.ReactNode }) {
  return (
    <button className="chip" aria-pressed={cur === id} onClick={() => set(id)}>
      {children}
    </button>
  )
}

function TakeCard({ take, ctx }: { take: Take; ctx: Ctx }) {
  const { state, admin } = ctx
  const r = take.result
  const details = take.view.show_details || admin
  const panel: Panel | undefined = state.panels.find((p) => p.panel === r?.panel)
  const [busy, setBusy] = useState(false)

  const patch = async (p: Parameters<typeof api.patchTake>[2]) => {
    setBusy(true)
    await ctx.apply(api.patchTake(state.slug, take.take_id, p))
    setBusy(false)
  }

  const remove = async () => {
    if (!confirm(`Remove take ${take.take_id} from this project? The video file stays on disk.`)) return
    setBusy(true)
    await ctx.apply(api.deleteTake(state.slug, take.take_id))
  }

  if (!details) {
    return (
      <article className="take gated">
        <header className="take-head">
          <h3 className="take-id">{take.take_id}</h3>
        </header>
        <Keyframe take={take} plain />
        <p className="view-msg">{take.view.message}</p>
      </article>
    )
  }

  const status = r?.status
  const fix =
    !r ? take.view.message
    : r.status === 'pass' ? r.fix_phrased || r.fix || 'Matches the panel.'
    : r.status === 'kept' ? 'Kept as an intentional change.'
    : r.fix_phrased || r.fix || take.view.message

  const unsure = r ? r.fields.filter((f) => f.uncertain) : []
  const extraUnsure = Object.entries(take.measurement.uncertain).filter(([k]) => !unsure.some((f) => f.field === k))

  return (
    <article className={`take ${busy ? 'busy' : ''}`} data-status={status ?? 'none'}>
      <header className="take-head">
        <h3 className="take-id">{take.take_id}</h3>
        {r?.panel != null ? <span className="take-panel">Panel {r.panel}</span> : <span className="take-panel dim">No panel</span>}
        <span className="spacer" />
        {status && <StatusTape status={status} />}
        {r && <span className="match mono">{pct(r.match)}</span>}
      </header>

      <Keyframe take={take} panel={panel} marks />

      <p className={`fix fix-${status ?? 'none'}`}>{fix}</p>

      {(unsure.length > 0 || extraUnsure.length > 0) && (
        <ul className="unsure">
          {unsure.map((f) => (
            <li key={f.field}><strong>{FIELD_LABEL[f.field] ?? f.field}</strong> couldn’t be measured reliably{f.reason ? `: ${f.reason}` : '.'}</li>
          ))}
          {extraUnsure.map(([k, why]) => (
            <li key={k}><strong>{FIELD_LABEL[k] ?? k}</strong> couldn’t be measured reliably: {why}</li>
          ))}
        </ul>
      )}

      {r && r.diff.length > 0 && <Diff lines={r.diff} />}

      {admin && !take.view.show_details && (
        <p className="participant-sees"><span className="dim">Participant sees:</span> {take.view.message}</p>
      )}

      <footer className="take-foot">
        <button
          className={`btn keep ${take.kept ? 'on' : ''}`} aria-pressed={take.kept}
          disabled={busy || !r} onClick={() => patch({ kept: !take.kept })}
          title="Mark this take as an intentional change from the storyboard"
        >
          {take.kept ? 'Kept' : 'Keep it'}
        </button>
        <label className="assign">
          <span className="sr-only">Panel</span>
          <select
            value={take.panel_override != null ? String(take.panel_override) : 'auto'}
            disabled={busy}
            onChange={(e) => patch(e.target.value === 'auto' ? { clear_override: true } : { panel_override: Number(e.target.value) })}
          >
            <option value="auto">Auto-match{take.panel_override == null && r?.panel != null ? ` (P${r.panel})` : ''}</option>
            {state.panels.map((p) => (
              <option key={p.panel} value={p.panel}>This is panel {p.panel}</option>
            ))}
          </select>
        </label>
      </footer>
      <p className="assign-meta">
        {r && <span>{take.panel_override != null ? 'Panel set by hand' : `Matched by ${r.assign_method || 'auto'}, ${pct(r.assign_confidence)} sure`}</span>}
        <span>{take.measurement.duration_s.toFixed(1)} s</span>
        <span>{take.measurement.width}×{take.measurement.height}</span>
        <button className="link" disabled={busy} onClick={remove}>Remove take</button>
      </p>
    </article>
  )
}

function Diff({ lines }: { lines: string[] }) {
  return (
    <pre className="diff" aria-label="Plan versus take">
      {lines.map((l, i) => {
        const k = l.startsWith('@@') ? 'hdr' : l.startsWith('- ') ? 'del' : l.startsWith('+ ') ? 'add' : l.startsWith('? ') ? 'unk' : 'ctx'
        return (
          <span key={i} className={`dl dl-${k}`}>
            {l}
            {'\n'}
          </span>
        )
      })}
    </pre>
  )
}
