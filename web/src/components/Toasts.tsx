export interface Toast {
  id: number
  msg: string
}

export function Toasts({ toasts, dismiss }: { toasts: Toast[]; dismiss: (id: number) => void }) {
  if (!toasts.length) return null
  return (
    <div className="toasts" role="alert">
      {toasts.map((t) => (
        <div key={t.id} className="toast">
          <span>{t.msg}</span>
          <button aria-label="Dismiss" onClick={() => dismiss(t.id)}>×</button>
        </div>
      ))}
    </div>
  )
}
