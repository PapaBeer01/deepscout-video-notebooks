"""Lineups: formation, starting eleven, bench and shirt numbers for both teams.

Make the file in the Deep Scout Tagger (Lineups tab -> "Save lineup file for the video run"). The video run puts it
into results.zip (review_pack/manifest.json, "lineup"), so the Tagger opens with every player ready to pick, and
"Save and name players" names the tracks: each starter by their kick-off spot, then followed through the match.

    python -m dsv.lineup lineup.json        check a lineup file and print it

File format (the Tagger writes it):
    {"version": 1, "teams": {"A": {"name": "Argentina", "formation": "4-3-3",
                                   "xi": [{"number": "23", "name": "Emiliano Martinez"}, ...11, goalkeeper first],
                                   "bench": [{"number": "9", "name": "Julian Alvarez", "on_for": "9", "on_min": "64"}, ...]},
                             "B": {...}}}
Shirt numbers are not read from the video yet: players are about 50 px tall on a tactical camera, too small for
the numbers to be read reliably. The numbers are there for you, and for a number reader later.
"""
import json
import sys
from pathlib import Path

FORMATIONS = {"4-4-2", "4-3-3", "4-2-3-1", "4-1-4-1", "4-4-1-1", "4-3-1-2", "4-1-2-1-2", "3-5-2", "3-4-3", "3-4-2-1",
              "5-3-2", "5-4-1"}


def _player(p):
    if isinstance(p, str):
        p = {"name": p}
    num = str(p.get("number") or "").strip().lstrip("#")
    return {"number": num if num.isdigit() else "", "name": str(p.get("name") or "").strip()[:60]}


def load(path, log=print):
    """The lineup in a clean form, or None when there is no file. Bad entries are dropped with a note, never fatal."""
    if not path:
        return None
    path = Path(path)
    if not path.exists():
        return None
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        log(f"lineup: {path.name} is not a lineup file ({e}); carrying on without it")
        return None
    teams = d.get("teams", d)
    out = {}
    for t in ("A", "B"):
        x = teams.get(t) or {}
        f = str(x.get("formation") or "4-3-3")
        if f not in FORMATIONS:
            log(f"lineup: team {t} formation {f!r} unknown, using 4-3-3")
            f = "4-3-3"
        xi = [_player(p) for p in (x.get("xi") or [])][:11]
        xi += [{"number": "", "name": ""}] * (11 - len(xi))
        bench = []
        for p in (x.get("bench") or []):
            b = _player(p)
            if not (b["name"] or b["number"]):
                continue
            if isinstance(p, dict):  # who a substitute replaced (starting spot 0-10) and the minute, from the Tagger
                on_for, on_min = str(p.get("on_for") or "").strip(), str(p.get("on_min") or "").strip()
                if on_for.isdigit() and int(on_for) < 11 and on_min.isdigit():
                    b["on_for"], b["on_min"] = on_for, on_min
            bench.append(b)
        nums = [p["number"] for p in xi + bench if p["number"]]
        if len(nums) != len(set(nums)):
            log(f"lineup: team {t} has a shirt number twice: {sorted(n for n in set(nums) if nums.count(n) > 1)}")
        out[t] = {"name": str(x.get("name") or "").strip()[:40], "formation": f, "xi": xi, "bench": bench}
    n = sum(1 for t in out for p in out[t]["xi"] + out[t]["bench"] if p["name"] or p["number"])
    if not n:
        log("lineup: the file has no players; carrying on without it")
        return None
    log(f"lineup: {n} players ({out['A']['formation']} v {out['B']['formation']})")
    return out


if __name__ == "__main__":
    lu = load(sys.argv[1] if len(sys.argv) > 1 else "lineup.json")
    if lu:
        for t in ("A", "B"):
            print(f"{t} {lu[t]['name']} {lu[t]['formation']}")
            for p in lu[t]["xi"]:
                print(f"   {p['number']:>3} {p['name']}")
            for p in lu[t]["bench"]:
                print(f"   {p['number']:>3} {p['name']} (bench)")
