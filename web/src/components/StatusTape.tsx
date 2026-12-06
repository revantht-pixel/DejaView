import { STATUS_LABEL } from '../labels'
import type { CoverageStatus } from '../types'

/** Status shown as a strip of spike tape, the coloured tape used to mark positions on set. */
export function StatusTape({ status }: { status: CoverageStatus }) {
  return <span className={`tape tape-${status}`}>{STATUS_LABEL[status]}</span>
}
