import type { Job } from '../types'

export function JobStrip({ job, label }: { job: Job; label: string }) {
  const frac = job.total ? job.done / job.total : job.status === 'done' ? 1 : 0
  return (
    <div className={`jobstrip ${job.status}`} role="status" aria-live="polite">
      <div className="jobstrip-text">
        <strong>{label}</strong>
        <span className="mono">{job.done}/{job.total}</span>
        <span className="dim">{job.status === 'done' ? (job.total === 0 ? 'Nothing new to import.' : job.message || 'Done') : job.message || 'Starting…'}</span>
      </div>
      <div className="jobstrip-bar" style={{ ['--p' as string]: String(frac) }} />
    </div>
  )
}
