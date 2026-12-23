#!/usr/bin/env python
"""Show exactly what FPL's public data says about your team, to debug a wrong squad.

    python scripts/inspect_team.py 1234567

Prints the current/next gameweek, which gameweek squads FPL will give us, your most recent
transfers (with the gameweek each is filed under), and your chips.  If you've made a transfer
this week and it is NOT listed under the next gameweek here, FPL's public data isn't showing it
yet -- use `python run.py team --entry-id N --swap OUT=IN` to add it yourself.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from etl.fpl_api import FPLAPIError, FPLClient          # noqa: E402


def main(entry_id: int) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    c = FPLClient(delay=0.1)
    bs = c.bootstrap()
    names = {e["id"]: e["web_name"] for e in bs["elements"]}
    cur = next((e for e in bs["events"] if e.get("is_current")), None)
    nxt = next((e for e in bs["events"] if e.get("is_next")), None)
    print(f"Current gameweek: {cur['id'] if cur else None}  | Next gameweek: {nxt['id'] if nxt else None}"
          + (f"  (deadline {nxt['deadline_time']})" if nxt else ""))

    hist = c.entry_history(entry_id)
    print("\nChips on record:", [(ch["name"], f"GW{ch['event']}") for ch in hist.get("chips", [])] or "none")
    rows = hist.get("current", [])[-3:]
    print("Last gameweeks (event, transfers made, bank in tenths):",
          [(r["event"], r.get("event_transfers"), r.get("bank")) for r in rows])

    print("\nMost recent transfers (filed under gameweek):")
    transfers = c.entry_transfers(entry_id)
    if not transfers:
        print("  none on record")
    for t in sorted(transfers, key=lambda t: (t["event"], t.get("time", "")))[-6:]:
        print(f"  GW{t['event']:>2}  {t.get('time', '')[:16]}  out {names.get(t['element_out'], t['element_out'])}"
              f" ({t['element_out_cost'] / 10:.1f})  ->  in {names.get(t['element_in'], t['element_in'])}"
              f" ({t['element_in_cost'] / 10:.1f})")

    print("\nSquads FPL will give us:")
    for label, ev in (("current", cur), ("next", nxt)):
        if not ev:
            continue
        try:
            picks = c.entry_picks(entry_id, ev["id"])
            ids = [p["element"] for p in picks["picks"]]
            print(f"  GW{ev['id']} ({label}): OK -> {', '.join(names.get(i, str(i)) for i in ids)}")
        except FPLAPIError as exc:
            print(f"  GW{ev['id']} ({label}): not available ({exc})")
    print("\nIf a transfer you made this week is missing above, add it with:\n"
          "  python run.py team --entry-id %d --swap OUT=IN" % entry_id)
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2 or not sys.argv[1].isdigit():
        sys.exit("usage: python scripts/inspect_team.py <your FPL entry id>")
    try:
        sys.exit(main(int(sys.argv[1])))
    except FPLAPIError as exc:
        print(f"Could not reach the FPL API: {exc}")
        sys.exit(2)
