import { useState } from 'react'
import { SUBJECT_X } from '../labels'
import type { Panel, Take } from '../types'

interface Props {
  take: Take
  /** Planned panel, to draw the target mark. */
  panel?: Panel
  /** Draw measurement marks (subject dot, focal cell, plan target). Off in gated conditions. */
  marks?: boolean
  /** No overlays at all (conditions where the participant gets no composition aid). */
  plain?: boolean
}

/**
 * The take's keyframe as seen through a viewfinder: rule-of-thirds frame lines,
 * the measured subject (dot) and, when the panel specifies one, the planned
 * subject line with a bar showing how far the subject has to travel. Tap to play.
 */
export function Keyframe({ take, panel, marks = false, plain = false }: Props) {
  const [playing, setPlaying] = useState(false)
  const m = take.measurement
  const ratio = m.width && m.height ? `${m.width} / ${m.height}` : '16 / 9'

  const sx = m.subject_x
  const sy = m.subject_y
  const targetX = panel?.subject ? SUBJECT_X[panel.subject] : null
  const cell = m.focal_cell
  const planCell = panel?.focal_cell ?? null

  if (playing) {
    return (
      <div className="frame playing" style={{ aspectRatio: ratio }}>
        <video src={take.video_url} controls autoPlay playsInline poster={take.keyframe_url ?? undefined} />
        <button className="frame-close" onClick={() => setPlaying(false)} aria-label="Back to keyframe">×</button>
      </div>
    )
  }

  return (
    <button className={`frame ${plain ? 'plain' : ''}`} style={{ aspectRatio: ratio }} onClick={() => setPlaying(true)} aria-label={`Play take ${take.take_id}`}>
      {take.keyframe_url ? <img src={take.keyframe_url} alt="" loading="lazy" /> : <span className="frame-missing">No keyframe</span>}
      {!plain && <span className="thirds" aria-hidden="true" />}
      {marks && (
        <span className="marks" aria-hidden="true">
          {planCell && <span className="cell plan" style={{ left: `${(planCell[0] * 100) / 3}%`, top: `${(planCell[1] * 100) / 3}%` }} />}
          {cell && <span className="cell meas" style={{ left: `${(cell[0] * 100) / 3}%`, top: `${(cell[1] * 100) / 3}%` }} />}
          {targetX != null && <span className="target" style={{ left: `${targetX * 100}%` }} />}
          {targetX != null && sx != null && sy != null && Math.abs(sx - targetX) > 0.02 && (
            <span
              className="travel"
              style={{ left: `${Math.min(sx, targetX) * 100}%`, width: `${Math.abs(sx - targetX) * 100}%`, top: `${sy * 100}%` }}
            />
          )}
          {sx != null && sy != null && <span className="dot" style={{ left: `${sx * 100}%`, top: `${sy * 100}%` }} />}
        </span>
      )}
      <span className="play" aria-hidden="true">▶</span>
    </button>
  )
}
