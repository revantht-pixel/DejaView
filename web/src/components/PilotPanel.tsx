import { useState } from 'react'
import { api } from '../api'
import type { Ctx } from '../App'

const QUESTIONS = [
  'The feedback helped me match my storyboard',
  'The feedback was easy to act on',
  'I would use this on my own shoots',
] as const

const LS_SCENE = 'dv.scene'

export function PilotPanel({ ctx }: { ctx: Ctx }) {
  const { state } = ctx
  const [scene, setScene] = useState(() => localStorage.getItem(LS_SCENE) ?? '1')
  const [panel, setPanel] = useState<string>(() => String(state.panels[0]?.panel ?? ''))
  const [ratings, setRatings] = useState<(number | null)[]>([null, null, null])
  const [last, setLast] = useState<string | null>(null)

  const sceneNum = Number(scene) || scene

  const updateScene = (v: string) => {
    setScene(v)
    localStorage.setItem(LS_SCENE, v)
  }

  const log = async (kind: string, data: Record<string, unknown>, label: string) => {
    try {
      await api.logEvent(state.slug, kind, data)
      setLast(`${label} logged at ${new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })}`)
      return true
    } catch (e) {
      ctx.toast(e instanceof Error ? e.message : String(e))
      return false
    }
  }

  const submitRating = async (e: React.FormEvent) => {
    e.preventDefault()
    if (ratings.some((r) => r == null)) return
    const ok = await log('rating', { scene: sceneNum, condition: state.condition, q1: ratings[0], q2: ratings[1], q3: ratings[2] }, `Scene ${scene} rating`)
    if (ok) setRatings([null, null, null])
  }

  return (
    <div className="block pilot">
      <div className="section-head">
        <h2>Pilot log</h2>
        <span className="count">{state.condition}</span>
      </div>
      <div className="pilot-row">
        <label>
          <span className="field-label">Scene</span>
          <input type="number" inputMode="numeric" min={1} value={scene} onChange={(e) => updateScene(e.target.value)} />
        </label>
        <button className="btn" onClick={() => log('scene_start', { scene: sceneNum }, `Scene ${scene} start`)}>Scene start</button>
        <button className="btn" onClick={() => log('scene_end', { scene: sceneNum }, `Scene ${scene} end`)}>Scene end</button>
      </div>
      <div className="pilot-row">
        <label>
          <span className="field-label">Panel</span>
          <select value={panel} onChange={(e) => setPanel(e.target.value)}>
            {state.panels.map((p) => <option key={p.panel} value={p.panel}>{p.panel}</option>)}
          </select>
        </label>
        <button className="btn" disabled={!panel} onClick={() => log('reshoot', { panel: Number(panel), scene: sceneNum }, `Reshoot of panel ${panel}`)}>Reshoot</button>
      </div>
      <form className="likert" onSubmit={submitRating}>
        <p className="dim">After scene {scene}: hand the phone over. 1 = strongly disagree, 7 = strongly agree.</p>
        {QUESTIONS.map((q, qi) => (
          <fieldset key={q}>
            <legend>{q}</legend>
            <div className="likert-scale">
              {[1, 2, 3, 4, 5, 6, 7].map((v) => (
                <label key={v}>
                  <input
                    type="radio" name={`q${qi}`} value={v} checked={ratings[qi] === v}
                    onChange={() => setRatings((r) => r.map((x, i) => (i === qi ? v : x)))}
                  />
                  <span>{v}</span>
                </label>
              ))}
            </div>
          </fieldset>
        ))}
        <button className="btn primary" disabled={ratings.some((r) => r == null)}>Save rating</button>
      </form>
      {last && <p className="dim small" role="status">{last}</p>}
    </div>
  )
}
