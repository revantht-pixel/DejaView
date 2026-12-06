import type { CoverageStatus, Move, ShotSize, SubjectPos } from './types'

export const SHOT_HINT: Record<ShotSize, string> = {
  ECU: 'part of the face',
  CU: 'head',
  MCU: 'chest up',
  MS: 'waist up',
  MLS: 'knees up',
  LS: 'whole body',
  ELS: 'body small in frame',
}

export const SUBJECT_LABEL: Record<SubjectPos, string> = {
  left_third: 'Left third',
  center: 'Center',
  right_third: 'Right third',
}

export const SUBJECT_X: Record<SubjectPos, number> = { left_third: 1 / 3, center: 0.5, right_third: 2 / 3 }

export const MOVE_LABEL: Record<Move, string> = {
  static: 'Static',
  pan_left: 'Pan left',
  pan_right: 'Pan right',
  tilt_up: 'Tilt up',
  tilt_down: 'Tilt down',
  push_in: 'Push in',
  pull_out: 'Pull out',
}

export const STATUS_LABEL: Record<CoverageStatus, string> = {
  pass: 'Match',
  fail: 'Off plan',
  uncertain: 'Unsure',
  kept: 'Kept',
  missing: 'Missing',
}

export const FIELD_LABEL: Record<string, string> = {
  shot_size: 'Shot size',
  subject: 'Subject',
  focal_cell: 'Focal point',
  move: 'Move',
  duration_s: 'Duration',
}

export const pct = (x: number | null | undefined) => (x == null ? '–' : `${Math.round(x * 100)}%`)
