// Mirrors src/dejaview/spec.py and the shapes returned by src/dejaview/api/app.py.

export const SHOT_SIZES = ['ECU', 'CU', 'MCU', 'MS', 'MLS', 'LS', 'ELS'] as const
export type ShotSize = (typeof SHOT_SIZES)[number]

export const SUBJECTS = ['left_third', 'center', 'right_third'] as const
export type SubjectPos = (typeof SUBJECTS)[number]

export const MOVES = ['static', 'pan_left', 'pan_right', 'tilt_up', 'tilt_down', 'push_in', 'pull_out'] as const
export type Move = (typeof MOVES)[number]

export type SpecSource = 'vlm' | 'typed' | 'edited'
export type FieldName = 'shot_size' | 'subject' | 'focal_cell' | 'move' | 'duration_s'
/** (col,row) on a 3x3 grid, each 0..2; (0,0) is top-left. */
export type Cell = [number, number]

export const CONDITIONS = ['none', 'generic', 'dejaview'] as const
export type Condition = (typeof CONDITIONS)[number]

export type TakeStatus = 'pass' | 'fail' | 'uncertain' | 'kept'
export type CoverageStatus = TakeStatus | 'missing'

export interface ShotSpec {
  panel: number
  shot_size: ShotSize | null
  subject: SubjectPos | null
  focal_cell: Cell | null
  move: Move | null
  duration_s: number | null
  notes: string
  source: SpecSource
  image_path: string | null
}

export interface Panel extends ShotSpec {
  image_url: string | null
}

export interface MoveStats {
  tx: number
  ty: number
  scale: number
  jitter: number
}

export interface TakeMeasurement {
  take_id: string
  path: string
  duration_s: number
  fps: number
  width: number
  height: number
  created_at: number | null
  shot_size: ShotSize | null
  subject_x: number | null
  subject_y: number | null
  subject: SubjectPos | null
  head_frac: number | null
  person_frames: number
  focal_cell: Cell | null
  move: Move | null
  move_stats: MoveStats | null
  sharpness: number | null
  brightness: number | null
  uncertain: Partial<Record<FieldName, string>>
  keyframe_path: string | null
  timings: Record<string, number>
}

export interface FieldScore {
  field: FieldName
  planned: string | null
  measured: string | null
  score: number
  weight: number
  uncertain: boolean
  reason: string
  critical: boolean
}

export interface TakeResult {
  take_id: string
  panel: number | null
  match: number
  status: TakeStatus
  fields: FieldScore[]
  diff: string[]
  fix: string
  fix_phrased: string
  assign_confidence: number
  assign_method: string
  kept: boolean
}

export interface TakeView {
  condition: Condition
  show_details: boolean
  message: string
}

export interface Take {
  take_id: string
  keyframe_url: string | null
  video_url: string
  duration_s: number
  panel_override: number | null
  kept: boolean
  imported_at: number | null
  condition: Condition | null
  measurement: TakeMeasurement
  result: TakeResult | null
  view: TakeView
  /** Static demo only: the view under each pilot condition, so the switch works offline. */
  views?: Partial<Record<Condition, TakeView>>
}

export interface CoverageRow {
  panel: number
  n_takes: number
  best_take: string | null
  best_status: CoverageStatus
  best_match: number | null
  covered: boolean
}

export interface ExportFile {
  name: string
  url: string | null
}

export interface ProjectState {
  slug: string
  name: string
  condition: Condition
  tau: number
  panels: Panel[]
  takes: Take[]
  coverage: CoverageRow[]
  exports: ExportFile[]
}

export interface ProjectSummary {
  slug: string
  name: string
  created: number | null
  condition: Condition | null
  n_panels: number
  n_takes: number
}

export interface Job {
  id: string
  kind: 'panels' | 'import' | 'upload' | string
  status: 'running' | 'done' | 'error'
  done: number
  total: number
  message: string
  started: number
  finished?: number
}

export interface PanelPatch {
  shot_size?: ShotSize
  subject?: SubjectPos
  focal_cell?: Cell
  move?: Move
  duration_s?: number
  notes?: string
  clear?: (keyof ShotSpec)[]
}

export interface TakePatch {
  panel_override?: number
  clear_override?: boolean
  kept?: boolean
}

export interface AgentReply {
  reply: string
  steps?: unknown[]
  [k: string]: unknown
}

export interface ExportResult {
  path: string
  url: string | null
}
