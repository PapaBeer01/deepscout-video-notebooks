# Deep Scout scoring tool

Scores a Deep Scout run against short clips that a person has checked by hand. It changes nothing in the
pipeline: it only reads the run's own files (`tracks.csv`, `frames.csv`, `ball.csv`, `pitch.csv`, `events.csv`)
from `results.zip`. Use it to get a baseline today, and to show whether each later fix really helps.

## What you get

`score_sheet.md`, with the agreed pass marks next to each number:

| Number | What it means |
| --- | --- |
| Detection precision / recall | Of the boxes the run drew, how many were real players; of the real players, how many it found |
| HOTA | One overall tracking score: finding players (DetA) times keeping them the same over time (AssA) |
| IDF1 | Share of the time each player keeps the one track that belongs to them |
| MOTA, identity switches | Classic tracking score, and how often a player's track number changes |
| Track breaks per player per minute | How often the tracker loses a player and starts a new number |
| Crossings | Every time two team-mates' feet came within half a body height, and whether their tracks came out of it changed or swapped |
| Names | Share of player time with a name, and how often the name is wrong (once tracks are named) |
| Ball | Of frames where the ball is visible, how often the run put it within about 1 m |
| Pitch | Error of the pixel-to-metres mapping, in metres, at hand-marked pitch landmarks |
| Events | Per event type: precision, recall, timing error, team right, player right |

It also writes `switches.csv` and `crossings.csv`: each switch and crossing with its time, so you can watch them.

Broadcast clips also show the scores on wide-view frames only, because the run skips close-ups and replays.

## Making the test clips (about 1 to 2 hours per 2-minute clip)

Use two matches that have never been used to build or tune Deep Scout. Check `training_matches.txt`; Brazil v
France and Inter Lagos v Sporting Lagos are already in it. Pick three tactical and three broadcast clips of
2 minutes, with a mix of open play, a corner and some players crossing.

1. Cut each clip from the match video, frame-exact:

       cd engine
       python -m eval.make_clip MATCH.mp4 --start 600 --seconds 120 --clip-id tac1 --match-id my_match --camera tactical

   It writes `eval_data/tac1/tac1.mp4` and prints the row to add to `eval_data/clips.csv`. If it warns that the frame
   rate varies (common on YouTube downloads), convert the match to a fixed rate first, as it says, and analyse the
   fixed file.
2. In CVAT (free at app.cvat.ai), make a task with the clip and these labels, in this order:
   `home`, `away`, `referee`, `ball`. Goalkeepers take their team's label.
3. Draw a box around every player, keeper and referee, and the ball, as a track: one track per person for the whole
   clip. Put keyframes every 10 to 20 frames and let CVAT fill in between, correcting where it drifts. When a
   person leaves the picture, mark the track "outside"; when they come back, carry on the *same* track.
4. Export the task as **MOT 1.1** and unzip it into `eval_data/tac1/` (you get `gt/gt.txt` and `gt/labels.txt`).
5. Optional, for names: `eval_data/tac1/players.csv` with `track_id,name`, using CVAT's track numbers.
6. Optional, for the pitch: `eval_data/tac1/landmarks.csv` with `frame,point,x,y` for 4 or more pitch landmarks on
   about 50 frames. `point` is the landmark number from `dsv/pitch_template.py` (0 = left goal line, far corner).

`clips.csv` columns: `clip_id, match_id, camera (tactical|broadcast), gt_dir, start_frame, frame_base (1 for CVAT),
split (test|dev)`. Optional `pred_scale` if the run's boxes were made at a different size than the clip.

For the event match, make `events_gt.csv` with `time_s,type,team,player` (video seconds; team `home`/`away`), using
the same type names as `events.csv`.

## Running it

Run the analysis notebook on the whole match as usual (the clip only needs to fall inside START and END), download
`results.zip`, then:

    cd engine
    python -m eval.score --clips ../eval_data/clips.csv --results my_match=PATH/results.zip --label "current tracker"

Add `--results other_match=...` for each match, `--names my_match=names.csv` once tracks are named, and
`--events my_match=events_gt.csv --team-a my_match=home` for events. It needs Python with numpy, pandas and scipy,
which Kaggle has already.

## Rules

- A clip marked `split=test` from a match in `training_matches.txt` is refused. Add a match there as soon as it is
  used for tuning.
- A run passes a mark only on test clips. Finishing without errors is not passing.
- Score tactical and broadcast separately; they fail in different ways.

## Checking the scorer itself

    cd engine
    python -m eval.test_eval

builds made-up clips with known answers (a perfect run, two team-mates swapping at a crossing, a track break,
missing detections, wrong names, events) and checks every score. With `--trackeval PATH` it also compares HOTA,
MOTA, identity switches and IDF1 with the TrackEval library's own code on random cases.
