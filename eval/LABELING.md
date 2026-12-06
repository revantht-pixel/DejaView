# How to label takes (about 1 page)

You get a spreadsheet (`labels_<project>_<you>.csv`) with one row per video take, and a list of
the storyboard panels (`labels_<project>_panels.md`). Open each take's `video` (the `keyframe` is a
still from the middle, for quick reference). Fill in the columns below. **Work alone**: don't look
at the app's verdicts or at the other labeler's sheet. If you can't tell, leave the cell blank;
blank is better than a guess.

| column | what to write | allowed values |
|---|---|---|
| `panel` | Which storyboard panel was this take trying to film? | the panel number, e.g. `2` |
| `shot_size` | How much of the main person is in frame (use the middle of the take). Look at where the **bottom edge of the frame cuts the body**. | `ECU` part of the face only · `CU` whole head, cut at chin/neck · `MCU` cut across the chest · `MS` cut at the waist/hips · `MLS` cut at the knees · `LS` whole body, head to feet · `ELS` whole body but small, lots of surroundings |
| `subject` | Where the person's head/body sits left-to-right. Imagine the frame split into three equal columns. | `left_third` · `center` · `right_third` |
| `focal_cell` | Split the frame into a 3×3 grid (like a noughts-and-crosses board). Which square does your eye go to first? Write column then row, counting from 0 at the top-left. | `0,0` top-left … `2,2` bottom-right (e.g. `1,0` = top middle) |
| `move` | What the **camera** did (not the person). | `static` · `pan_left` / `pan_right` (camera turns) · `tilt_up` / `tilt_down` (camera tips) · `push_in` (camera gets closer, framing gets tighter) · `pull_out` (camera backs away, framing gets wider) |
| `duration_ok` | Is the take at least as long as the panel asks for (give or take a fraction of a second)? Write `yes` if the panel gives no duration. | `yes` · `no` |
| `verdict` | Would you accept this take for that panel, i.e. does it do what the panel asks? Small differences you'd happily use in the edit are a pass. | `pass` · `fail` |
| `notes` | Anything odd (out of focus, two people, you weren't sure). Optional. | free text |

Tips

* Pan vs. push-in: in a pan the whole picture slides sideways; in a push-in things grow from the
  centre outward. Camera movement direction is the opposite of how the picture slides: if the
  scenery slides **left**, the camera panned **right**.
* For a take with a camera move, judge `shot_size`, `subject` and `focal_cell` where the take
  settles (the middle-to-end of the take).
* For a person standing exactly on a grid line in `focal_cell`, pick the square that holds most of
  their face.
* Don't edit `take_id`, `video` or `keyframe`. Save as CSV (UTF-8).

Example row (spreadsheet view):

| take_id | labeler | panel | shot_size | subject | focal_cell | move | duration_ok | verdict | notes |
|---|---|---|---|---|---|---|---|---|---|
| 03_P2_no_push | A | 2 | MS | right_third | 2,0 | static | yes | fail | push-in missing |
