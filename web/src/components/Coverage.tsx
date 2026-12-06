import type { Ctx } from '../App'
import { pct } from '../labels'
import { StatusTape } from './StatusTape'

export function CoverageBoard({ ctx, onOpenPanel }: { ctx: Ctx; onOpenPanel: (panel: number) => void }) {
  const { state } = ctx
  const covered = state.coverage.filter((c) => c.covered).length
  const missing = state.coverage.filter((c) => c.best_status === 'missing').length
  return (
    <>
      <div className="section-head">
        <h2>Coverage</h2>
        <span className="count">{covered}/{state.coverage.length} covered</span>
        {missing > 0 && <span className="count warn">{missing} missing</span>}
      </div>
      {state.coverage.length === 0 ? (
        <div className="empty"><p>The board fills in once you have panels and takes.</p></div>
      ) : (
        <ol className="board">
          {state.coverage.map((c) => {
            const panel = state.panels.find((p) => p.panel === c.panel)
            const best = state.takes.find((t) => t.take_id === c.best_take)
            return (
              <li key={c.panel}>
                <button className="tile" data-status={c.best_status} onClick={() => onOpenPanel(c.panel)} aria-label={`Panel ${c.panel}: show takes`}>
                  <span className="tile-head">
                    <span className="panel-num">{c.panel}</span>
                    <StatusTape status={c.best_status} />
                  </span>
                  <span className="tile-pics">
                    {panel?.image_url ? <img src={panel.image_url} alt="" loading="lazy" /> : <span className="pic-empty">no sketch</span>}
                    {best?.keyframe_url ? <img src={best.keyframe_url} alt="" loading="lazy" /> : <span className="pic-empty">no take yet</span>}
                  </span>
                  <span className="tile-foot">
                    {c.n_takes === 0 ? 'Not shot' : `${c.n_takes} take${c.n_takes > 1 ? 's' : ''}, best ${pct(c.best_match)}`}
                  </span>
                </button>
              </li>
            )
          })}
        </ol>
      )}
    </>
  )
}
