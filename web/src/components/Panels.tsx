import { useEffect, useRef, useState } from 'react'
import { api, DEMO } from '../api'
import type { Ctx } from '../App'
import { MOVE_LABEL, SHOT_HINT, SUBJECT_LABEL } from '../labels'
import { MOVES, SHOT_SIZES, SUBJECTS, type Cell, type Panel, type PanelPatch, type ShotSpec } from '../types'

export function PanelsSection({ ctx }: { ctx: Ctx }) {
  const { state } = ctx
  const [readAI, setReadAI] = useState(true)
  const fileRef = useRef<HTMLInputElement>(null)
  const panels = [...state.panels].sort((a, b) => a.panel - b.panel)

  const upload = (files: FileList | null) => {
    if (!files?.length) return
    const list = Array.from(files).sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }))
    ctx.runJob(api.uploadPanels(state.slug, list, readAI), readAI ? 'Reading panels' : 'Adding panels')
    if (fileRef.current) fileRef.current.value = ''
  }

  return (
    <>
      <div className="section-head">
        <h2>Storyboard</h2>
        <span className="count">{panels.length}</span>
      </div>
      {!DEMO && <div className="add-panels">
        <label className={`btn file-btn ${ctx.jobRunning ? 'disabled' : ''}`}>
          Add panel images
          <input ref={fileRef} type="file" accept="image/*" multiple disabled={ctx.jobRunning} onChange={(e) => upload(e.target.files)} />
        </label>
        <label className="check">
          <input type="checkbox" checked={readAI} onChange={(e) => setReadAI(e.target.checked)} />
          Read the shot from each sketch with AI
        </label>
        <button className="btn ghost" onClick={() => ctx.apply(api.addTypedPanel(state.slug))}>Add typed panel</button>
      </div>}
      {panels.length === 0 ? (
        <div className="empty">
          <p>Upload your storyboard sketches in shot order, or type each shot in. Every field you leave blank is ignored when takes are checked.</p>
        </div>
      ) : (
        <ol className="panel-list">
          {panels.map((p) => (
            <li key={p.panel}>
              <PanelCard panel={p} ctx={ctx} />
            </li>
          ))}
        </ol>
      )}
    </>
  )
}

const SOURCE_LABEL = { vlm: 'Read by AI', typed: 'Typed', edited: 'Edited' } as const

function PanelCard({ panel, ctx }: { panel: Panel; ctx: Ctx }) {
  const { state } = ctx
  const [busy, setBusy] = useState<string | null>(null)
  const [duration, setDuration] = useState(panel.duration_s?.toString() ?? '')
  const [notes, setNotes] = useState(panel.notes)

  useEffect(() => setDuration(panel.duration_s?.toString() ?? ''), [panel.duration_s])
  useEffect(() => setNotes(panel.notes), [panel.notes])

  const save = async (patch: PanelPatch, what = 'Saving') => {
    setBusy(what)
    await ctx.apply(api.editPanel(state.slug, panel.panel, patch))
    setBusy(null)
  }
  const setOrClear = <K extends keyof PanelPatch & keyof ShotSpec>(k: K, v: PanelPatch[K] | null) =>
    save(v == null || v === '' ? { clear: [k] } : ({ [k]: v } as PanelPatch))

  const commitDuration = () => {
    const t = duration.trim()
    if (t === (panel.duration_s?.toString() ?? '')) return
    if (t === '') return setOrClear('duration_s', null)
    const n = Number(t)
    if (!Number.isFinite(n) || n <= 0) {
      ctx.toast('Duration must be a number of seconds above 0.')
      setDuration(panel.duration_s?.toString() ?? '')
      return
    }
    save({ duration_s: n })
  }

  const reread = async () => {
    setBusy('Reading sketch')
    await ctx.runJob(api.rereadPanel(state.slug, panel.panel), `Reading panel ${panel.panel}`)
    setBusy(null)
  }
  const remove = async () => {
    if (!confirm(`Delete panel ${panel.panel}? Takes matched to it will be re-matched.`)) return
    setBusy('Deleting')
    await ctx.apply(api.deletePanel(state.slug, panel.panel))
    setBusy(null)
  }

  return (
    <article className={`panel ${busy ? 'busy' : ''}`}>
      <header className="panel-head">
        <span className="panel-num">{panel.panel}</span>
        <span className={`source source-${panel.source}`}>{SOURCE_LABEL[panel.source]}</span>
        <span className="spacer" />
        {busy && <span className="dim small">{busy}…</span>}
      </header>
      <div className="panel-body">
        {panel.image_url ? (
          <a className="sketch" href={panel.image_url} target="_blank" rel="noreferrer">
            <img src={panel.image_url} alt={`Storyboard sketch for panel ${panel.panel}`} loading="lazy" />
          </a>
        ) : (
          <div className="sketch none">No sketch</div>
        )}
        <div className="spec">
          <label>
            <span className="field-label">Shot size</span>
            <select value={panel.shot_size ?? ''} disabled={!!busy} onChange={(e) => setOrClear('shot_size', e.target.value as PanelPatch['shot_size'])}>
              <option value="">—</option>
              {SHOT_SIZES.map((s) => <option key={s} value={s}>{s} ({SHOT_HINT[s]})</option>)}
            </select>
          </label>
          <label>
            <span className="field-label">Subject</span>
            <select value={panel.subject ?? ''} disabled={!!busy} onChange={(e) => setOrClear('subject', e.target.value as PanelPatch['subject'])}>
              <option value="">—</option>
              {SUBJECTS.map((s) => <option key={s} value={s}>{SUBJECT_LABEL[s]}</option>)}
            </select>
          </label>
          <label>
            <span className="field-label">Move</span>
            <select value={panel.move ?? ''} disabled={!!busy} onChange={(e) => setOrClear('move', e.target.value as PanelPatch['move'])}>
              <option value="">—</option>
              {MOVES.map((m) => <option key={m} value={m}>{MOVE_LABEL[m]}</option>)}
            </select>
          </label>
          <label>
            <span className="field-label">Duration (s)</span>
            <input
              type="number" inputMode="decimal" min={0.1} step={0.5} placeholder="—"
              value={duration} disabled={!!busy}
              onChange={(e) => setDuration(e.target.value)}
              onBlur={commitDuration}
              onKeyDown={(e) => e.key === 'Enter' && (e.target as HTMLInputElement).blur()}
            />
          </label>
          <div className="focal">
            <span className="field-label">Focal point</span>
            <FocalGrid value={panel.focal_cell} disabled={!!busy} onChange={(c) => setOrClear('focal_cell', c)} />
          </div>
        </div>
      </div>
      <label className="notes">
        <span className="field-label">Notes</span>
        <textarea
          rows={2} value={notes} placeholder="Anything the take should get right"
          onChange={(e) => setNotes(e.target.value)}
          onBlur={() => notes !== panel.notes && save({ notes })}
        />
      </label>
      <footer className="panel-foot">
        {panel.image_url && <button className="btn ghost small" disabled={!!busy} onClick={reread}>Re-read with AI</button>}
        <span className="spacer" />
        <button className="btn ghost small danger" disabled={!!busy} onClick={remove}>Delete panel</button>
      </footer>
    </article>
  )
}

const ROW = ['top', 'middle', 'bottom']
const COL = ['left', 'center', 'right']

function FocalGrid({ value, onChange, disabled }: { value: Cell | null; onChange: (c: Cell | null) => void; disabled: boolean }) {
  return (
    <div className="focal-grid" role="radiogroup" aria-label="Focal point on a 3 by 3 grid">
      {[0, 1, 2].map((row) =>
        [0, 1, 2].map((col) => {
          const on = value?.[0] === col && value?.[1] === row
          return (
            <button
              key={`${col}${row}`} type="button" role="radio" aria-checked={on} disabled={disabled}
              aria-label={`${ROW[row]} ${COL[col]}`}
              onClick={() => onChange(on ? null : [col, row])}
            />
          )
        }),
      )}
      <span className="focal-val">{value ? `${ROW[value[1]]} ${COL[value[0]]}` : 'any (tap a cell)'}</span>
    </div>
  )
}
