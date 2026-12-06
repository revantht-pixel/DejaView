import { useState } from 'react'
import { api, ApiError } from '../api'
import type { Ctx } from '../App'

interface Step {
  tool?: string
  arguments?: unknown
  observation?: string
}

interface Msg {
  who: 'you' | 'agent'
  text: string
  steps?: unknown[]
  seconds?: number
}

function StepItem({ s }: { s: unknown }) {
  if (s && typeof s === 'object' && 'tool' in s) {
    const st = s as Step
    const args = st.arguments == null ? '' : typeof st.arguments === 'string' ? st.arguments : JSON.stringify(st.arguments)
    return (
      <li>
        <code className="step-call">{st.tool}({args})</code>
        {st.observation && <span className="step-obs">{st.observation}</span>}
      </li>
    )
  }
  return <li className="mono">{typeof s === 'string' ? s : JSON.stringify(s)}</li>
}

export function AgentBox({ ctx, onDone }: { ctx: Ctx; onDone: () => void }) {
  const [msg, setMsg] = useState('')
  const [log, setLog] = useState<Msg[]>([])
  const [busy, setBusy] = useState(false)

  const send = async (e: React.FormEvent) => {
    e.preventDefault()
    const text = msg.trim()
    if (!text) return
    setLog((l) => [...l, { who: 'you', text }])
    setMsg('')
    setBusy(true)
    try {
      const r = await api.agent(ctx.state.slug, text)
      setLog((l) => [...l, {
        who: 'agent',
        text: r.reply ?? JSON.stringify(r),
        steps: Array.isArray(r.steps) ? r.steps : undefined,
        seconds: typeof r.seconds === 'number' ? r.seconds : undefined,
      }])
      onDone()
    } catch (err) {
      if (err instanceof ApiError && err.status === 501) {
        setLog((l) => [...l, { who: 'agent', text: 'The editing assistant isn’t available on this build yet.' }])
      } else ctx.toast(err instanceof Error ? err.message : String(err))
    }
    setBusy(false)
  }

  return (
    <div className="block agent">
      <div className="section-head">
        <h2>Ask the editor</h2>
      </div>
      <p className="dim">Tell it which take to use or what to change in the cut, in plain words.</p>
      {log.length > 0 && (
        <ul className="agent-log">
          {log.map((m, i) => (
            <li key={i} className={m.who}>
              <p>{m.text}</p>
              {m.steps && m.steps.length > 0 && (
                <details>
                  <summary>
                    {m.steps.length} step{m.steps.length > 1 ? 's' : ''}
                    {m.seconds != null ? ` in ${m.seconds.toFixed(0)} s` : ''}
                  </summary>
                  <ol>{m.steps.map((s, j) => <StepItem key={j} s={s} />)}</ol>
                </details>
              )}
            </li>
          ))}
          {busy && <li className="agent dim">Working on it. This can take a minute.</li>}
        </ul>
      )}
      <form className="inline" onSubmit={send}>
        <input placeholder="e.g. Use take 05 for panel 2" value={msg} onChange={(e) => setMsg(e.target.value)} disabled={busy} />
        <button className="btn" disabled={busy || !msg.trim()}>{busy ? 'Working…' : 'Send'}</button>
      </form>
    </div>
  )
}
