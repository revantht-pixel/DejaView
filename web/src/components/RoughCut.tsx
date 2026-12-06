import { useState } from 'react'
import { api } from '../api'
import type { Ctx } from '../App'
import type { ExportResult } from '../types'

export function RoughCut({ ctx }: { ctx: Ctx }) {
  const { state } = ctx
  const [busy, setBusy] = useState(false)
  const [last, setLast] = useState<ExportResult | null>(null)

  const doExport = async () => {
    setBusy(true)
    try {
      const r = await api.exportOtio(state.slug)
      setLast(r)
      ctx.apply(api.project(state.slug))
    } catch (e) {
      ctx.toast(e instanceof Error ? e.message : String(e))
    }
    setBusy(false)
  }

  const exports = [...state.exports].reverse()
  return (
    <div className="block">
      <div className="section-head">
        <h2>Rough cut</h2>
      </div>
      <p className="dim">Lays the best take for each panel on a timeline, in storyboard order.</p>
      <button className="btn primary" disabled={busy || state.takes.length === 0} onClick={doExport}>
        {busy ? 'Exporting…' : 'Export timeline (.otio)'}
      </button>
      {last && (
        <div className="export-done">
          {last.url ? <a href={last.url} download>Download {last.url.split('/').pop()}</a> : <span className="mono">{last.path}</span>}
          <p className="dim">In DaVinci Resolve: File → Import → Timeline, then pick this file.</p>
        </div>
      )}
      {exports.length > 0 && (
        <details className="exports">
          <summary>Earlier exports ({exports.length})</summary>
          <ul>
            {exports.map((e) => (
              <li key={e.name}>{e.url ? <a className="mono" href={e.url} download>{e.name}</a> : <span className="mono">{e.name}</span>}</li>
            ))}
          </ul>
        </details>
      )}
    </div>
  )
}
