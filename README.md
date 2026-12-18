# Deep Scout Video notebooks

Open in Kaggle (needs a Kaggle account, phone-verified):

- **1. Train the models (run once):** [Open in Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/PapaBeer01/deepscout-video-notebooks/blob/main/deepscout-train.ipynb)
- **2. Analyse a match:** [Open in Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/PapaBeer01/deepscout-video-notebooks/blob/main/deepscout-analyse.ipynb)

Settings for both: Accelerator **GPU T4 x2**, **Internet on**.
Training also needs a Kaggle secret named `ROBOFLOW_API_KEY` (Add-ons → Secrets). No keys or private links are stored in these notebooks.

## Branch lineup-local-save-duels: what's new

- **Lineups.** The Tagger has a Lineups tab: formation, starting eleven, bench and shirt numbers for both teams. Set each starter's real position on the Lineups pitch (tap a spot to choose who plays there), add substitutions (who they replaced and the minute), then "Save and name players": each starter's first track comes from their kick-off spot, and every later track is joined to the spot whose player was last seen close by, never two tracks at once. Players who share a name (two L. Martinez) stay separate, shown with their number and position. Naming a track credits every action the tracker gave it. Save the lineup file from the Tagger and give it to the analysis notebook (`LINEUP_DRIVE_ID`) or `analyse.py --lineup lineup.json`, and results.zip carries it (`dsv/lineup.py`). Shirt numbers are not read from the video yet.
- **Duel kinds.** `events.csv` has a `duel_kind` column on "tackle/duel won": tackle (the loser had the ball under control), ground duel (a short scrappy contest), aerial duel (the ball arrived as a long ball; a guess, since the video gives no ball height). The Tagger lets you set the kind, including contested ball (50-50).
- **Goals.** Two fixes: the kick-off after a goal is now seen when one player is on the wrong side of halfway (one wrongly coloured player, or a referee counted as a player, used to hide the kick-off and so the goal), and the shot of a goal is no longer thrown away when the kick-off comes quickly (under 55 s). A goal with no shooter found is still recorded, for you to name the player.
- **Clips centre on the action.** A pass or shot clip runs 1.5 s before to 2 s after the moment the ball leaves the foot. A tackle, duel, interception, recovery or save is tagged when the winner has the ball, so its clip now runs 2.5 s before to 1 s after. The Tagger shows each clip's window and lets you slide a tag (half a second at a time, or to the video's current time).
- **Offline on Windows, tags in a file.** `engine/tagger/tagger_app.c` builds "Deep Scout Tagger.exe" (see `make_page_h.py`): it serves the Tagger from this PC only and saves tags by themselves to Documents\Deep Scout Tagger\tags. To put them in your Claude account later, open the same results.zip in the Tagger on claude.ai and use "Load tags from a file" on the Stats tab. `launcher.py` does the same in Python.
