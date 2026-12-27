# Deep Scout Video notebooks

Open in Kaggle (needs a Kaggle account, phone-verified):

- **1. Train the models (run once):** [Open in Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/PapaBeer01/deepscout-video-notebooks/blob/main/deepscout-train.ipynb)
- **2. Analyse a match:** [Open in Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/PapaBeer01/deepscout-video-notebooks/blob/main/deepscout-analyse.ipynb)
  - Fast version (branch `engine-fast`): [Open in Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/PapaBeer01/deepscout-video-notebooks/blob/engine-fast/deepscout-analyse.ipynb)

Settings for both: Accelerator **GPU T4 x2**, **Internet on**.
Training also needs a Kaggle secret named `ROBOFLOW_API_KEY` (Add-ons → Secrets). No keys or private links are stored in these notebooks.

## Branch engine-fast: what's new

Same results by another route, built on `engine-v2`. Open the analyse notebook from this branch. `FAST = False` in the settings brings the old way back. The run prints a TIME line at the end (also in `timing.json`).

- **One reading of the video** (`dsv/fast.py`): several processes each take a stretch of the match and share out the graphics cards. The camera's movement and the white pitch lines are saved in that same reading, so stage 2 no longer reads the video again.
- **Ball search**: the whole picture every 3rd time (`BALL_SCAN`), in between only 384 px windows around the balls seen lately. Under half the work. On three 40 s stretches the final ball path was within 15 px of the full search in 95.5%, 97.6% and 98.6% of frames; in the longest disagreements looked at, the new search was the one on the ball.
- **Photos** only for the 300 people followed longest, read by several readers; clips and the check video are cut in parallel. The check video uses the graphics card's encoder when ffmpeg has it.
- **Any video format**: AV1, HEVC or 720p files are turned into a 1080p H.264 copy first (`dsv/prepare.py`), about 5 GB for a match.
- **Pitch lines on strongly coloured grass** (Tottenham v Everton): pale green lines now count, painted adverts no longer spoil a good fit, and the edge of the technical area is no longer taken for the touchline. 91% of that match is mapped.
- **Kits**: a small group of staff or officials can no longer be picked as a team.
- **Bugs fixed**: a wrong pitch fit (penalty box 5 m out) could be accepted and followed; frames the ball model skips on purpose counted as "ball not seen"; a stopped run went on with old data after a settings change; an ffmpeg failure while writing the check video went unnoticed; the xG step crashed when there were no pressures. `ultralytics` is pinned, because a newer version is due to drop an option the engine uses.

## Branch engine-v2: what's new

Built on `scoring-tool` (which holds `lineup-local-save-duels`). Open the analyse notebook from this branch: `CODE_BRANCH` is already `engine-v2`.

- **Events from touches** (`dsv/touches.py`): the ball's change of speed or direction shows who touched it. On Metrica open data game 2 (not used for tuning) with our kinds of errors added: passes found 53% -> 76%, lost balls 16% -> 48%. `--events nearest` brings the old rules back.
- **Event verifier** (`dsv/verify.py`): a second opinion on every pass, lost ball, interception and recovery. Each gets a real chance of being right, for the event and for the two players, and is confirmed, sent to you, or rejected (`events_rejected.csv`). Shots always go to you. `missed.csv` lists likely events the rules threw away; answer them in the Tagger ("Did we miss these?").
- **Who is who** (`dsv/identity.py`): all track ends are matched at once; "sure" chains and "probable" players. Naming one card in the Tagger suggests the same name for his other pieces.
- **Ball**: spare balls outside the lines are dropped once the pitch is mapped, and the ball model can run on 640 px tiles at full size (`BALL_TILE`, `BALL_EVERY`).
- **Teams**: the whole track votes, not its first 5 seconds. `KITS` fixes the two shirt colours when a third colour gets in the way.
- **Halves and goals**: one false clock box can no longer end the match; kick-offs with a few wrongly coloured players count when the ball is on the centre spot after a goal-mouth visit; the scorer comes from which goal the ball was in.
- **Run health** (`dsv/health.py`, `status.json`): every step and its errors, plus checks on teams, pitch, ball, passes and shots. Shown at the end of the run and at the top of the Tagger.
- **Phone**: `results_phone.zip` (photos and small clips, no match video) opens in the same Tagger, which shows one clip at a time on a phone.

Tests: `METRICA=folder python engine/tests/bench_events.py`, `bench_identity.py`, `train_verifier.py` (data: github.com/metrica-sports/sample-data, saved as g1_/g2_ files).

## Branch lineup-local-save-duels: what's new

- **Who is who.** In the Tagger, a name only counts for actions of that player's own team. Automatic naming leaves a track unnamed when the join isn't clear-cut, and never names a track whose kit colour flips between the teams (the tracker jumped to another player). Where two team-mates crossed within 1.2 m and both tracks carry on, the Clips tab lists the moment: their actions after it aren't credited until you say "Names still right" or "Swapped after this". Tracks far from a player's usual area are flagged on the Players tab. All of this runs in the Tagger on an existing results.zip.
- **Offside (rough).** `dsv/events.py` marks a pass (not a throw-in or corner) whose receiver, at the moment of the pass, was in the opponents' half, ahead of the ball and more than 1 m beyond the second-last opponent (the last visible outfield player when the keeper isn't in shot). One broadcast camera rarely shows the whole back line, so treat these as clips to check. Needs a new run.
- **Lineups.** The Tagger has a Lineups tab: formation, starting eleven, bench and shirt numbers for both teams. Set each starter's real position on the Lineups pitch (tap a spot to choose who plays there), add substitutions (who they replaced and the minute), then "Save and name players": each starter's first track comes from their kick-off spot, and every later track is joined to the spot whose player was last seen close by, never two tracks at once. Players who share a name (two L. Martinez) stay separate, shown with their number and position. Naming a track credits every action the tracker gave it. Save the lineup file from the Tagger and give it to the analysis notebook (`LINEUP_DRIVE_ID`) or `analyse.py --lineup lineup.json`, and results.zip carries it (`dsv/lineup.py`). Shirt numbers are not read from the video yet.
- **Duel kinds.** `events.csv` has a `duel_kind` column on "tackle/duel won": tackle (the loser had the ball under control), ground duel (a short scrappy contest), aerial duel (the ball arrived as a long ball; a guess, since the video gives no ball height). The Tagger lets you set the kind, including contested ball (50-50).
- **Goals.** Two fixes: the kick-off after a goal is now seen when one player is on the wrong side of halfway (one wrongly coloured player, or a referee counted as a player, used to hide the kick-off and so the goal), and the shot of a goal is no longer thrown away when the kick-off comes quickly (under 55 s). A goal with no shooter found is still recorded, for you to name the player.
- **Clips centre on the action.** A pass or shot clip runs 1.5 s before to 2 s after the moment the ball leaves the foot. A tackle, duel, interception, recovery or save is tagged when the winner has the ball, so its clip now runs 2.5 s before to 1 s after. The Tagger shows each clip's window and lets you slide a tag (half a second at a time, or to the video's current time).
- **Offline on Windows, tags in a file.** `engine/tagger/tagger_app.c` builds "Deep Scout Tagger.exe" (see `make_page_h.py`): it serves the Tagger from this PC only and saves tags by themselves to Documents\Deep Scout Tagger\tags. To put them in your Claude account later, open the same results.zip in the Tagger on claude.ai and use "Load tags from a file" on the Stats tab. `launcher.py` does the same in Python.
