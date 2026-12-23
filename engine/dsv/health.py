"""Run health: did every step work, and do its numbers look like football? Nothing fails quietly.

analyse.py wraps each step in step(); checks() looks at the results before and after the events are made.
Writes status.json (engine version, every step with its error if any, every check) and shows it at the end of the
run; the review pack carries it to the tagger. A red check does not throw a long run away: the results are kept
and clearly marked "don't trust", with the reason and what to do.
"""
import json
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd


class Health:
    def __init__(self, out, log=print):
        self.out, self.log = Path(out), log
        self.d = dict(engine=self._version(), started=time.strftime("%Y-%m-%d %H:%M"), steps=[], checks=[])

    @staticmethod
    def _version():
        try:
            return subprocess.run(["git", "log", "-1", "--format=%h %cd", "--date=short"], capture_output=True, text=True,
                                  cwd=Path(__file__).parent, timeout=10).stdout.strip() or "unknown"
        except Exception:
            return "unknown"

    def step(self, name, fn, needs=None):
        """Run one step. An error is written down with its place in the code, never swallowed."""
        t0 = time.time()
        missing = [n for n in needs or [] if not (self.out / n).exists()]
        if missing:
            self.d["steps"].append(dict(name=name, ok=False, error="not run: missing " + ", ".join(missing)))
            self.log(f"!! {name} NOT RUN: missing {', '.join(missing)}")
            return None
        try:
            r = fn()
            self.d["steps"].append(dict(name=name, ok=True, seconds=round(time.time() - t0)))
            return r
        except Exception as e:
            tb = traceback.extract_tb(e.__traceback__)[-1]
            self.d["steps"].append(dict(name=name, ok=False, error=f"{type(e).__name__}: {e}", where=f"{Path(tb.filename).name}:{tb.lineno}"))
            self.log(f"!! {name} FAILED: {type(e).__name__}: {e} ({Path(tb.filename).name}:{tb.lineno})")
            return None
        finally:
            self.save()

    def check(self, name, value, ok, warn, text, fix=""):
        level = "ok" if ok else "warn" if warn else "bad"
        self.d["checks"].append(dict(name=name, value=value, level=level, text=text, fix="" if ok else fix))
        if not ok:
            self.log(f"{'?' if warn else '!!'} {name}: {text}" + (f" -> {fix}" if fix else ""))

    def tracking(self):
        """Before the events: teams, pitch, ball."""
        o = self.out
        p = pd.read_csv(o / "positions.csv", usecols=["frame", "time_s", "track_id", "team", "role", "x_m", "y_m"])
        q = p[p.team.isin(["A", "B"])].groupby(["frame", "team"]).size().unstack(fill_value=0).reindex(columns=["A", "B"], fill_value=0)
        a, b = float(q.A.mean()), float(q.B.mean())
        r = min(a, b) / max(a, b, .01)
        self.check("Team balance", f"{a:.1f} v {b:.1f} players a frame", r >= .7 and max(a, b) <= 11.5, r >= .5 and max(a, b) <= 12.5,
                   f"team A shows {a:.1f} players a frame, team B {b:.1f}",
                   "the kits were split wrongly: run again with KITS set to the two shirt colours")
        f = pd.read_csv(o / "frames.csv")
        wide = max(1, int((f.shot == "wide").sum()))
        n = sum(1 for _ in open(o / "pitch.csv")) - 1 if (o / "pitch.csv").exists() else 0
        self.check("Pitch mapping", f"{n / wide:.0%}", n / wide >= .85, n / wide >= .6, f"{n / wide:.0%} of the wide frames are mapped to the pitch",
                   "add a seed view for the part of the match that is missing")
        s = pd.read_csv(o / "possession.csv")
        bs = float(s.ball_x_m.notna().mean())
        self.check("Ball", f"{bs:.0%}", bs >= .7, bs >= .5, f"the ball is placed in {bs:.0%} of frames", "use the ball model (BALL_MODEL = True)")
        g = p.sort_values("time_s").groupby("track_id")
        d = np.hypot(g.x_m.diff(), g.y_m.diff()) / g.time_s.diff().clip(lower=.05)
        j = float((d > 12).mean())
        self.check("Jumps", f"{j:.1%}", j < .01, j < .03, f"{j:.1%} of steps are faster than any player can run", "the pitch mapping or the tracks jump")
        life = g.time_s.agg(lambda v: v.max() - v.min())
        self.check("Track length", f"{life.mean():.0f} s", life.mean() >= 15, life.mean() >= 6, f"a player is followed for {life.mean():.0f} s on average before his track breaks")
        self.save()

    def events(self):
        """After the events: do the totals look like a football match?"""
        e = pd.read_csv(self.out / "events.csv")
        H = json.loads((self.out / "halves.json").read_text())
        mins = max(1.0, (H.get("h1_end", H["k2"]) - H["k1"] + max(0, H["end"] - H["k2"])) / 60)
        n = int(e.type.isin(["pass", "throw-in", "corner"]).sum()) / mins
        self.check("Passes", f"{n:.1f} a minute", 7 <= n <= 14, 4.5 <= n <= 17, f"{n:.1f} passes a minute, both teams (real matches: about 8 to 12)",
                   "the ball or the teams are off, so check those first")
        if mins < 10:  # a short test clip: match totals say nothing
            return self.save()
        s = int((e.type == "shot").sum()) / mins * 90
        self.check("Shots", f"{s:.0f} per 90", 8 <= s <= 45, 3 <= s <= 60, f"{s:.0f} shots per 90 minutes, both teams (usual: 15 to 35)")
        self.check("Match length", f"{mins:.0f} min", True if mins < 40 else 40 <= mins <= 55 or 85 <= mins <= 110, mins >= 30, f"{mins:.0f} minutes of play found",
                   "check kick-off, half-time and the end in the tagger")
        if "status" in e:
            j = e[e.conf_players.notna()]  # only what the verifier judges: it never confirms shots, duels or carries
            v = float((j.status == "confirmed").sum() / max(1, len(j)))
            self.check("Verified events", f"{v:.0%}", v >= .6, v >= .4, f"the verifier is sure of {v:.0%} of the passes, lost balls, interceptions and recoveries")
        self.save()

    def finish(self):
        lv = [c["level"] for c in self.d["checks"]]
        failed = [s["name"] for s in self.d["steps"] if not s["ok"]]
        self.d["verdict"] = "bad" if failed or "bad" in lv else "warn" if "warn" in lv else "ok"
        self.save()
        self.log("\n==== RUN HEALTH: " + {"ok": "GOOD", "warn": "CHECK THE POINTS BELOW", "bad": "PROBLEMS, DON'T TRUST THE STATS YET"}[self.d["verdict"]] + f"  (engine {self.d['engine']})")
        for s in self.d["steps"]:
            self.log(f"  {'done  ' if s['ok'] else 'FAILED'} {s['name']}" + ("" if s["ok"] else f": {s['error']}"))
        for c in self.d["checks"]:
            self.log(f"  {dict(ok='good  ', warn='check ', bad='BAD   ')[c['level']]} {c['name']}: {c['text']}")
        return self.d["verdict"]

    def save(self):
        (self.out / "status.json").write_text(json.dumps(self.d, indent=1))
