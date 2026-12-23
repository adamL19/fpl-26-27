"""Build a snapshot of *your* team from the public manager endpoints.

Limitations (the authenticated "my-team" endpoint is not used):
  * the squad is as of the last deadline.  Transfers already made for the upcoming
    gameweek are applied if the public transfers endpoint lists them (UNVERIFIED
    against the live API -- check the printed squad); anything else can be fixed
    by editing data/my_team.json.
  * free transfers are *estimated* by replaying your transfer history.
  * selling prices are rebuilt from your transfer history (FPL keeps only half
    of any price rise, rounded down).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

import unicodedata
from datetime import datetime, timezone

from model.config import FIRST_HALF_LAST_GW, MAX_BANKED_FT


@dataclass
class MySquad:
    players: list[int]
    sell_price: dict[int, int]
    bank: int                         # tenths
    free_transfers: int
    chips_used: list[dict] = field(default_factory=list)   # [{"name": "wildcard", "event": 5}]
    entry_id: int | None = None
    notes: list[str] = field(default_factory=list)
    buy_price: dict[int, int] = field(default_factory=dict)     # tenths, for display / checking
    buy_assumed: list[int] = field(default_factory=list)       # ids whose buy price is a guess
    built_at: str | None = None                                # UTC timestamp of the snapshot

    @property
    def budget(self) -> int:
        return self.bank + sum(self.sell_price.values())

    def save(self, path: str | Path) -> None:
        d = asdict(self)
        d["sell_price"] = {str(k): v for k, v in self.sell_price.items()}
        d["buy_price"] = {str(k): v for k, v in self.buy_price.items()}
        Path(path).write_text(json.dumps(d, indent=2), encoding="utf-8")

    @staticmethod
    def load(path: str | Path) -> "MySquad":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        d["sell_price"] = {int(k): v for k, v in d["sell_price"].items()}
        d["buy_price"] = {int(k): v for k, v in d.get("buy_price", {}).items()}
        return MySquad(**d)


def sell_price(buy: int, now: int) -> int:
    """FPL selling price: keep half of any profit, rounded down (in tenths)."""
    return now if now <= buy else buy + (now - buy) // 2


def estimate_free_transfers(history: dict, chips: list[dict], last_event: int) -> int:
    """Replay weekly transfer counts to estimate free transfers for event last_event+1.

    Rules: 1 FT arrives each week, unused ones bank up to 5, a hit is charged for
    transfers beyond the FTs you have, and Wildcard / Free Hit weeks don't consume FTs.
    """
    made = {int(r["event"]): int(r.get("event_transfers", 0)) for r in history.get("current", [])}
    chip_by_event = {int(c["event"]): c["name"] for c in chips}
    ft = 1                                   # entering GW2 (GW1 transfers are unlimited)
    for ev in range(2, last_event + 1):
        used = made.get(ev, 0)
        if chip_by_event.get(ev) in ("wildcard", "freehit"):
            ft = min(MAX_BANKED_FT, ft + 1)
        else:
            ft = min(MAX_BANKED_FT, max(ft - used, 0) + 1)
    return ft


def build_my_squad(client, entry_id: int, players_df, current_event: int) -> MySquad:
    """players_df needs id, now_cost, start_cost."""
    notes: list[str] = []
    history = client.entry_history(entry_id)
    chips = history.get("chips", [])
    chip_by_event = {int(c["event"]): c["name"] for c in chips}

    # Use the latest GW whose squad is a *real* squad (not a one-week Free Hit).
    ev = current_event
    picks = client.entry_picks(entry_id, ev)
    while picks.get("active_chip") == "freehit" and ev > 1:
        ev -= 1
        picks = client.entry_picks(entry_id, ev)
    if ev != current_event:
        notes.append(f"GW{current_event} was a Free Hit; using your GW{ev} squad.")
    squad_ids = [int(p["element"]) for p in picks["picks"]]
    bank = int(picks.get("entry_history", {}).get("bank", 0))

    # Transfers already made for the upcoming gameweek (event > last played GW) are not in
    # the picks above, so apply them: swap the players and move the bank by the actual
    # sell / buy prices FPL recorded.  Free Hit weeks are ignored (the squad reverts).
    transfers = [t for t in client.entry_transfers(entry_id)
                 if chip_by_event.get(int(t["event"])) != "freehit"]
    transfers.sort(key=lambda t: (int(t["event"]), t.get("time", "")))
    pending = [t for t in transfers if int(t["event"]) > current_event]
    n_applied = 0
    for t in pending:
        out_id, in_id = int(t["element_out"]), int(t["element_in"])
        if out_id in squad_ids and in_id not in squad_ids:
            squad_ids[squad_ids.index(out_id)] = in_id
            bank += int(t["element_out_cost"]) - int(t["element_in_cost"])
            n_applied += 1
        else:
            notes.append(f"Skipped a pending transfer ({out_id} -> {in_id}) that doesn't match your squad.")
    names = players_df.set_index("id")["web_name"]
    notes.append(f"Squad read from your GW{ev} team. {len(pending)} transfer(s) found on record for "
                 f"GW{current_event + 1} or later" + (" (applied)." if pending else
                 " -- if you have already made a transfer for the coming gameweek, FPL's public data "
                 "isn't showing it; add it yourself with --swap (see the README)."))
    recent = [t for t in transfers][-3:]
    if recent:
        notes.append("Latest transfers on record: " + "; ".join(
            f"GW{int(t['event'])}: {names.get(int(t['element_out']), t['element_out'])} -> "
            f"{names.get(int(t['element_in']), t['element_in'])}" for t in recent))

    # Rebuild buy prices from transfer history.
    last_buy: dict[int, int] = {}
    for t in transfers:
        last_buy[int(t["element_in"])] = int(t["element_in_cost"])
    pl = players_df.set_index("id")
    sell, buy_price, assumed = {}, {}, []
    for pid in squad_ids:
        now = int(pl.at[pid, "now_cost"])
        if pid in last_buy:
            buy = last_buy[pid]
        else:
            buy = int(pl.at[pid, "start_cost"])
            assumed.append(pid)
        buy_price[pid] = buy
        sell[pid] = sell_price(buy, now)
    if assumed:
        notes.append(f"{len(assumed)} players have no transfer record (original squad) and are assumed "
                     "bought at their start-of-season price -- marked * in the printout.")

    ft = estimate_free_transfers(history, chips, ev)
    if n_applied:
        # each transfer already made for the upcoming GW has used up one of those free transfers
        ft = max(0, ft - n_applied)
        notes.append(f"Free transfers left this week after the {n_applied} you've already made: {ft}.")
    notes.append("Free transfers are an estimate from your transfer history; "
                 "pass --free-transfers to override.")
    return MySquad(players=squad_ids, sell_price=sell, bank=bank, free_transfers=ft,
                   chips_used=[{"name": c["name"], "event": int(c["event"])} for c in chips],
                   entry_id=entry_id, notes=notes, buy_price=buy_price, buy_assumed=assumed,
                   built_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))


_TRANSLIT = str.maketrans({"ø": "o", "Ø": "O", "ł": "l", "Ł": "L", "đ": "d", "Đ": "D", "æ": "ae",
                           "Æ": "AE", "œ": "oe", "Œ": "OE", "ð": "d", "þ": "th", "ß": "ss"})


def _norm(s: str) -> str:
    s = str(s).translate(_TRANSLIT)
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)).lower().strip()


def resolve_player(ref: str, players_df) -> int:
    """Player id from an id, or from a (case/accent-insensitive) name.  Raises ValueError if the
    name matches nobody or more than one player, listing the candidates."""
    ref = str(ref).strip()
    if ref.isdigit() and int(ref) in set(players_df["id"]):
        return int(ref)
    key = _norm(ref)
    web = players_df["web_name"].map(_norm)
    hits = players_df[web == key]
    if hits.empty:
        sec = players_df["second_name"].map(_norm)
        hits = players_df[(sec == key) | web.str.contains(key, regex=False) | sec.str.contains(key, regex=False)]
    if len(hits) == 1:
        return int(hits["id"].iloc[0])
    if hits.empty:
        raise ValueError(f"No player matches '{ref}'. Try `python run.py players --search {ref}`.")
    cand = ", ".join(f"{r.web_name} (id {r.id}, team {r.team_id})" for r in hits.head(8).itertuples())
    raise ValueError(f"'{ref}' matches several players: {cand}. Use the id number instead, e.g. --swap 123=456.")


def apply_manual_swaps(sq: MySquad, players_df, swaps: list[tuple[str, str]]) -> list[str]:
    """Apply transfers the public API doesn't show.  OUT is sold at your selling price, IN is bought
    at today's price, the bank and free transfers update, and the final squad is validated.
    Raises ValueError (nothing is changed) if anything is off."""
    from model.config import MAX_PER_CLUB, POS_NAME, SQUAD_QUOTA
    pl = players_df.set_index("id")
    squad = list(sq.players); sell = dict(sq.sell_price); buy = dict(sq.buy_price)
    assumed = list(sq.buy_assumed); bank = sq.bank; msgs = []
    for out_ref, in_ref in swaps:
        out_id, in_id = resolve_player(out_ref, players_df), resolve_player(in_ref, players_df)
        if out_id not in squad:
            raise ValueError(f"{pl.at[out_id, 'web_name']} is not in your squad, so he can't be sold. "
                             "If you've already made this transfer and it shows up in the squad list, "
                             "you don't need --swap for it.")
        if in_id in squad:
            raise ValueError(f"{pl.at[in_id, 'web_name']} is already in your squad.")
        price_in = int(pl.at[in_id, "now_cost"])
        bank += sell[out_id] - price_in
        squad[squad.index(out_id)] = in_id
        buy[in_id] = price_in; sell[in_id] = price_in
        sell.pop(out_id); buy.pop(out_id, None)
        if out_id in assumed:
            assumed.remove(out_id)
        msgs.append(f"{pl.at[out_id, 'web_name']} -> {pl.at[in_id, 'web_name']}")
    if bank < 0:
        raise ValueError(f"Those swaps would leave your bank at -£{-bank / 10:.1f}m. "
                         "Check the names, or edit the squad file by hand.")
    pos = pd_counts(pl, squad, "position"); clubs = pd_counts(pl, squad, "team_id")
    for p, q in SQUAD_QUOTA.items():
        if pos.get(p, 0) != q:
            raise ValueError(f"After the swaps you'd have {pos.get(p, 0)} {POS_NAME[p]}s; a squad needs {q}.")
    if max(clubs.values()) > MAX_PER_CLUB:
        raise ValueError(f"After the swaps you'd have more than {MAX_PER_CLUB} players from one club.")
    sq.players, sq.sell_price, sq.buy_price, sq.buy_assumed, sq.bank = squad, sell, buy, assumed, bank
    sq.free_transfers = max(0, sq.free_transfers - len(swaps))
    sq.notes.append("Manual swaps applied: " + "; ".join(msgs) + f". Free transfers left: {sq.free_transfers}.")
    return msgs


def pd_counts(pl, ids, col) -> dict:
    out: dict = {}
    for i in ids:
        out[int(pl.at[i, col])] = out.get(int(pl.at[i, col]), 0) + 1
    return out


def chips_available(chips_used: list[dict], next_gw: int) -> dict[int, set[str]]:
    """{set number: chips still unused}.  Set 1 covers GW1-19, set 2 GW20+."""
    from model.config import CHIPS
    avail = {1: set(CHIPS), 2: set(CHIPS)}
    for c in chips_used:
        s = 1 if int(c["event"]) <= FIRST_HALF_LAST_GW else 2
        avail[s].discard(c["name"])
    if next_gw > FIRST_HALF_LAST_GW:
        avail[1] = set()                      # first set has expired
    return avail
