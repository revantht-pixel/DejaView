# Déjà View: final presentation script

About 11–12 minutes. Cues in [brackets]; timings are targets. Slide notes in the deck hold the same text.

## Slide 1: Déjà View (title)

[~30s] Last time I pitched an experiment: can AI act like a script supervisor for people who film alone, at least for framing and timing? [point to frame] Dashed is what I planned. Solid is what I shot.

This is take two: what I actually built, what I measured, and what I'd still have to prove. Short version: the system works end to end and it's fast. The human study isn't done yet, and I'll be upfront about that.

## Slide 2: You planned it. You shot it. It's still wrong

[~40s] A quick reminder of the problem. [point left to right] I plan a shot: left third, slow push-in, five seconds. I shoot it alone, fast, phone on a gimbal. And at midnight in the edit I find it's centered, three seconds long, and there's no push-in. By then the light and the location are gone.

On a film set, a script supervisor catches that during the shoot. Solo creators who plan their shots have nobody in that role. That's the gap Déjà View goes after.

## Slide 3: Storyboards as specs, takes as tests

[~40s] The proposal's core idea is borrowed from software testing: a storyboard panel is a spec, a take is a test, and a mismatch is a diff.

[point left] A sketch like this one, with the note 'MS, push in, five seconds', becomes five fields. [point middle, then right] A take is measured into the same fields, and the difference comes back as a diff plus one plain-language fix.

[point to tiles] I asked three questions. Can AI read the intent in a rough sketch? Does feedback tied to your own plan beat generic tips? And should the reading be done by hand-written rules, a vision-language model, or both?

## Slide 4: What changed between proposal and build, and why

[~60s] Here's what changed between the proposal and the build, and why. [walk down the rows]

For the subject I use one pose model instead of two: YOLO11-pose already gives the person box and 17 body keypoints.

Camera movement uses classic Farneback optical flow with a fitted motion model. RAFT didn't fit the time, so it's future work. Saliency is a cheap spectral-residual map instead of DeepGaze, for the same reason.

Matching got a third signal, spec distance, because CLIP turned out to be weak at comparing a sketch to a photo.

The fix is now decided by rules, and the language model only rewords it, so it can't invent advice or flip left and right.

I added one rule to scoring: no single field may score below 0.5. I'll show why that matters in the results.

And I built one agent, the editing agent, plus an OTIO timeline export that works even in the free version of Resolve.

## Slide 5: Under the hood, as built

[~60s] The final architecture, top to bottom.

[row 1] On top is what the user touches: a web app served from the laptop, so you can also open it on your phone on set. Upload panels, import a folder of takes, fix misread specs, and see a coverage board per panel. There's also a switch for the three study conditions.

[row 2] Measurement runs on every take at two frames a second. The vision-language model reads the panels. YOLO pose finds the subject and the shot size. Optical flow gives the camera move, saliency gives the focal point, and a quality check marks dark or blurry clips as uncertain.

[row 3] Then matching each take to a panel, scoring, and writing the fix.

[row 4] Output is a rough-cut timeline, with an editing agent on top.

Four AI models, one agent, and everything runs locally. Footage never leaves the laptop.

## Slide 6: One take, start to finish

[~50s] Let's follow one real take through the system. [point along the steps] Sample frames, measure, match the take to a panel, score it, explain it, and add it to the coverage board and the rough cut.

[point to the frame] This take was meant for panel 2: medium shot, subject on the right third, push in, four seconds. Size, position and duration all match. But the camera never moved, and the move is critical when it's planned, so the take fails at 0.75 with one fix: 'Add the push-in.'

[point right] The whole thing takes about 0.7 seconds per take on my laptop. The target in the proposal was 30.

## Slide 7: How each field is measured and scored

[~60s] A bit more detail on how each field is measured.

Shot size comes from the lowest body keypoint still in frame: ankles mean long shot, hips mean medium shot, and it's cross-checked against head size. Position is where the head sits across the frame, averaged over the sampled frames.

For the camera move, I fit a similarity transform to the optical flow, which gives pan, tilt and scale, and then filter out handheld jitter. Moves are named from the camera's point of view.

Duration only penalizes takes that are too short. The focal point is the saliency peak on a three-by-three grid. And if the footage is too dark or blurry, a field is marked uncertain, not wrong.

[point to the bar] A take passes if the weighted score is at least 0.8, no critical field is zero, and no field is below 0.5.

## Slide 8: Checking a scene, on the laptop and the phone

[~60s; live if the room allows] Here's the app.

LIVE DEMO STEPS (screenshots on this slide are the backup):
1. On the laptop: `uv run dejaview serve`, then open http://localhost:8000.
2. Open the demo project, filter to panel 2, show the take cards.
3. On a phone on the same Wi-Fi, open http://<mac-ip>:8000 and show the same take.
4. Cut tab → Export timeline (.otio). In Resolve: File → Import → Timeline.

WHAT TO SAY: [point left] On the Mac, each take gets a card: its keyframe with the thirds grid, the planned position in blue, the measured subject as a dot, the fix in one sentence, and the diff underneath. On the right is the coverage board: green when a panel has a passing take.

[point to phone] The same page on a phone, so between takes you can glance down and see 'Add the push-in.' When you're done, the Cut tab exports the best take of each panel as a timeline that Resolve imports. And if you meant to break the plan, 'Keep it' records that instead of nagging.

Note: these test takes are synthetic. The person sprite comes from the Ultralytics sample image.

## Slide 9: What I promised, and what I got

[~45s] Back to the four targets from the proposal, honestly.

Speed: met by a lot. 0.69 seconds per take against a 30-second target.

RQ3: answered, but only on synthetic clips. The hybrid ties the rules, and the model alone is far behind.

RQ1, agreement with human labelers: pending. The labelling sheets and the kappa script are ready, but I don't have labelled real takes yet.

RQ2, the user study: not run. The conditions, logging and analysis are built, but there are no participants yet.

[point to the card] One caveat for everything that follows: synthetic means generated clips with known answers. They show the pipeline is correct, not that it works on real footage.

## Slide 10: Let the model read and match, not measure

[~45s] RQ3 in one chart. Rules and the hybrid are perfect on the measured fields for these synthetic takes. The model alone, asked to judge the same keyframes, gets shot size right 4% of the time and picks the right panel a third of the time.

On the final pass-or-fail verdict, agreement with ground truth is a kappa of 0.91 for rules and hybrid, and 0.10 for the model alone. It's also about sixty times slower per take.

So the proposal's hunch holds: let the model read panels and match takes, and let narrow vision do the measuring.

## Slide 11: Reading sketches: notes work, arrows don't

[~45s] Now the part of RQ1 I could test without people: can the model read a sketch?

[point left] With a written note like 'MS, push in, five seconds', it got every field right on six sketches. [point to the second sketch] On ten held-out sketches with arrows only and no notes, it fell apart on camera moves. It missed every push-in and pull-out arrow, and read both tilts as pans. Shot size slipped by one level three times out of ten.

So notes work and arrows don't, which is exactly why the spec stays editable. One caveat: these sketches are generated, not drawn by hand yet. Reading takes about 11 seconds per panel, once per storyboard.

## Slide 12: What the evaluation caught

[~60s] The evaluation also caught real problems, which is what it's for.

[top left] One I fixed: the proposal's pass rule was too lenient. With equal weights, a badly missed field could still pass. Adding a 0.5 floor took verdict kappa from 0.40 to 0.91.

Three I haven't fixed yet. [top right] A subject on the wrong third can still squeak past the floor at 0.55, so the diff shows a miss but the verdict says pass. [bottom left] The model tie-break decided one panel assignment out of 24, and got it wrong. [bottom right] And the editing agent answered a coverage question correctly, but stalled on assembling the cut because there's no request timeout. The plain Export button works without it.

## Slide 13: What comes next

[~40s] Next steps, in order.

First, the work that makes the claims count: run the pilot, get two people to label the takes, compute kappa on real footage, tune the thresholds on real clips, and fix those three bugs.

Then, better sketch reading: show the model examples of drawn arrows, or let people tap to set the move. And bring back DeepGaze and RAFT behind flags.

Later: a voice assistant on set, an AR framing guide on the phone, weights learned from labels, and maybe continuity across shots.

[point to the strip] Some things stay out of scope on purpose: acting, lighting, focus, and judging whether breaking the plan was a good idea. That's the creator's call.

## Slide 14: Three things I learned

[~30s] Three things I learned.

One: a storyboard really can work as a test spec. It runs end to end, locally, in under a second per take.

Two: narrow vision should measure and language models should read. The hybrid beats the model alone by a wide margin.

Three: the hard part moved to the edges, meaning rough sketches and real footage. Letting the person fix the spec isn't a fallback. It's the design.

## Slide 15: That's a wrap

[~10s] That's a wrap. Scene fifteen, take two, and hopefully no reshoot.

Happy to take questions. And if anyone wants to be in the pilot, or has storyboards and footage to lend, I'd love that.
