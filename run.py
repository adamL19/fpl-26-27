#!/usr/bin/env python
"""FPL live dashboard -- command line runner.

    python run.py refresh                       # pull fresh data into data/fpl.sqlite
    python run.py players --search Salah        # find player ids
    python run.py team --entry-id 123456        # snapshot your squad -> data/my_team.json
    python run.py report                        # best squad, value tables, transfers, chips

Run `python run.py <command> -h` for options.  Everything runs from the repo root.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

from db.database import connect, read_table
from model.config import CHIP_LABEL, ModelParams, POS_NAME

ROOT = Path(__file__).parent
DEFAULT_DB = ROOT / "data" / "fpl.sqlite"
DEFAULT_TEAM = ROOT / "data" / "my_team.json"
OUT = ROOT / "output"


def _md(df: pd.DataFrame) -> str:
    df = df.astype(object).where(df.notna(), "-")          # show "-" instead of nan
    try:
        return df.to_markdown(index=False)
    except ImportError:                                       # tabulate not installed
        return df.to_string(index=False)


STALE_HOURS = 6.0


def data_age_hours(players: pd.DataFrame) -> float | None:
    """Hours since the player table was last refreshed (None if unknown)."""
    from datetime import datetime, timezone
    try:
        ts = pd.to_datetime(players["fetched_at"], utc=True).max()
        return (datetime.now(timezone.utc) - ts.to_pydatetime()).total_seconds() / 3600
    except Exception:
        return None


def stale_warning(players: pd.DataFrame) -> str | None:
    age = data_age_hours(players)
    if age is None or age < STALE_HOURS:
        return None
    return (f"Your data is {age:.0f} hours old. FPL changes prices every night, so selling and buying "
            "prices below may be out of date -- run `python run.py refresh` (then `team`) first.")


def cmd_refresh(a) -> None:
    from etl.fpl_api import FPLClient
    from etl.pipeline import refresh
    client = FPLClient(cache_dir=ROOT / "data" / "cache", cache_ttl=a.cache_ttl * 60)
    conn = connect(a.db)
    info = refresh(client, conn, all_players=a.all_players)
    print(f"Done: {info['players']} players, {info['histories']} histories -> {a.db}")


def cmd_players(a) -> None:
    conn = connect(a.db)
    pl = read_table(conn, "players"); tm = read_table(conn, "teams").set_index("id")["short_name"]
    q = pl[pl["web_name"].str.contains(a.search, case=False, na=False)
           | pl["second_name"].str.contains(a.search, case=False, na=False)].copy()
    q["team"] = q["team_id"].map(tm); q["pos"] = q["position"].map(POS_NAME); q["price"] = q["now_cost"] / 10
    print(q[["id", "web_name", "team", "pos", "price", "status"]].to_string(index=False))


def cmd_team(a) -> None:
    from etl.fpl_api import FPLClient
    from etl.my_team import build_my_squad
    from model.analysis import find_next_gw
    conn = connect(a.db)
    pl = read_table(conn, "players"); ev = read_table(conn, "events")
    client = FPLClient(cache_dir=ROOT / "data" / "cache", cache_ttl=0)
    next_gw = find_next_gw(ev)
    sq = build_my_squad(client, a.entry_id, pl, max(next_gw - 1, 1))
    if a.swap:
        from etl.my_team import apply_manual_swaps
        try:
            swaps = []
            for s in a.swap:
                if "=" not in s:
                    raise ValueError(f"--swap needs OUT=IN, e.g. --swap Saka=Palmer (got '{s}').")
                o, i = s.split("=", 1)
                swaps.append((o, i))
            apply_manual_swaps(sq, pl, swaps)
        except ValueError as exc:
            raise SystemExit(f"Could not apply --swap: {exc}")
    if a.free_transfers is not None:
        sq.free_transfers = a.free_transfers
    if a.bank is not None:
        sq.bank = int(round(a.bank * 10))
    if a.chips_used is not None:
        sq.chips_used = [{"name": c.split("@")[0], "event": int(c.split("@")[1])} for c in a.chips_used]
    sq.save(a.team_file)
    names = pl.set_index("id")["web_name"]
    warn = stale_warning(pl)
    if warn:
        print("WARNING:", warn)
    print(f"Saved {a.team_file}\n")
    now = pl.set_index("id")["now_cost"]
    rows = [{"player": names[i], "bought": f"{sq.buy_price.get(i, 0)/10:.1f}" + ("*" if i in sq.buy_assumed else ""),
             "now": f"{int(now[i])/10:.1f}", "SELL": f"{sq.sell_price[i]/10:.1f}"} for i in sq.players]
    print(_md(pd.DataFrame(rows)))
    print(f"\n  bank £{sq.bank/10:.1f}m | selling value £{sum(sq.sell_price.values())/10:.1f}m | "
          f"total budget £{sq.budget/10:.1f}m")
    print(f"  est. free transfers {sq.free_transfers} | chips used {sq.chips_used or 'none'}")
    print("  CHECK: the SELL column should match 'Selling price' on the FPL Transfers page, and bank "
          "should match your bank.\n  If any differ, edit data/my_team.json (sell_price is in tenths of £m, "
          "e.g. 57 = £5.7m) and re-run report.")
    for n in sq.notes:
        print("  note:", n)
    print("Edit the JSON if anything is off (e.g. transfers you've queued but not yet confirmed).")


def _load_my_squad(a):
    from etl.my_team import MySquad
    p = Path(a.team_file)
    if p.exists():
        sq = MySquad.load(p)
        if a.free_transfers is not None:
            sq.free_transfers = a.free_transfers
        if a.bank is not None:
            sq.bank = int(round(a.bank * 10))
        return sq
    return None


def cmd_backtest(a) -> None:
    from model.analysis import find_next_gw
    from model.backtest import backtest, rolling_backtest
    conn = connect(a.db)
    last_done = find_next_gw(read_table(conn, "events")) - 1
    last_cut = a.last_cutoff or last_done - a.k
    first = a.first_cutoff
    if last_cut < first:
        raise SystemExit(f"Not enough played gameweeks yet (have {last_done}); need > {first + a.k}.")
    print(f"Walk-forward backtest: project from data up to GW c, score GW c+1..c+{a.k}, "
          f"c = {first}..{last_cut}\n")
    print(rolling_backtest(conn, first, last_cut, a.k).to_string(index=False))
    print("\nspearman: higher is better (rank agreement).  rmse: lower is better (points error per player).")


def _chip_vs_transfer_note(recommended: list[str]) -> str:
    if not recommended:
        return ""
    names = " and ".join(CHIP_LABEL[c] for c in recommended)
    if "freehit" in recommended:
        tail = ("Playing it means you make no normal transfers this week (they would be wasted, because "
                "your squad reverts next week), and your free transfer is kept for later.")
    else:
        tail = ("If you play it, make your changes with the chip instead of the normal transfers below; "
                "your free transfers are kept for later.")
    return (f"> **The chip plan recommends playing {names} this gameweek.** The squad it would pick is "
            f"shown under *Chip plan* further down. {tail}\n")


def _chip_team_sections(ctx, sq, plan, gw, chips, cg, build_chip_team, recommended) -> list[str]:
    from model.analysis import lineup_table
    out: list[str] = []
    pl = ctx.players.set_index("id")
    short = ctx.teams.set_index("id")["short_name"]
    names = pl["web_name"]
    xp = ctx.xp_all
    for chip in chips:
        print(f"Building the {CHIP_LABEL[chip]} squad ...")
        ct = build_chip_team(ctx.players, ctx.xp_all, sq.players, sq.sell_price, sq.bank,
                             plan.chosen.squad, gw, chip, ctx.params)
        lt, lu = lineup_table(ctx, ct.squad, gw)
        lt.to_csv(OUT / ("freehit_team.csv" if chip == "freehit" else "wildcard_team.csv"), index=False)
        tag = "" if chip in recommended else " (not recommended this week -- shown because you asked)"
        out.append(f"#### {CHIP_LABEL[chip]} squad for GW{gw}{tag}\n")
        if chip == "freehit":
            out.append("A Free Hit lets you make unlimited changes for **one gameweek only**; your squad "
                       "(and bank) then reverts to what you have now. This is the best single-week squad:\n")
        else:
            out.append("A Wildcard lets you make unlimited changes and the new squad is **kept**; "
                       f"it is chosen for the next {len(ct.horizon_gws)} gameweeks (GW{ct.horizon_gws[0]}-"
                       f"GW{ct.horizon_gws[-1]}), not just this one:\n")
        gain = ct.xpts_new - ct.xpts_base
        line = (f"Formation **{lu.formation}** | Captain **{names[lu.captain]}** | Vice **{names[lu.vice]}** | "
                f"GW{gw} expected points **{ct.xpts_new:.1f}** vs {ct.xpts_base:.1f} without the chip "
                f"(**{gain:+.1f}**)")
        if chip == "wildcard":
            line += f" | over GW{ct.horizon_gws[0]}-{ct.horizon_gws[-1]}: **{ct.horizon_new - ct.horizon_base:+.1f}** pts"
        out.append(line + f" | squad cost £{ct.cost / 10:.1f}m, £{ct.bank_after / 10:.1f}m left in the bank\n")
        out.append(_md(lt) + "\n")
        moves = []
        outs = sorted(ct.transfers_out, key=lambda i: (pl.at[i, "position"], -sq.sell_price.get(i, 0)))
        ins = sorted(ct.transfers_in, key=lambda i: (pl.at[i, "position"], -pl.at[i, "now_cost"]))
        wsum = lambda i: float(sum(xp.at[i, g] for g in ct.horizon_gws))
        span = (f"GW{ct.horizon_gws[0]}" if len(ct.horizon_gws) == 1
                else f"GW{ct.horizon_gws[0]}-{ct.horizon_gws[-1]}")
        for o in outs:
            moves.append({"change": "OUT", "pos": POS_NAME[int(pl.at[o, "position"])], "player": names[o],
                          "team": short[int(pl.at[o, "team_id"])], "price": sq.sell_price[o] / 10,
                          f"xPts {span}": round(wsum(o), 1)})
        for i in ins:
            moves.append({"change": "IN", "pos": POS_NAME[int(pl.at[i, "position"])], "player": names[i],
                          "team": short[int(pl.at[i, "team_id"])], "price": pl.at[i, "now_cost"] / 10,
                          f"xPts {span}": round(wsum(i), 1)})
        kept = 15 - len(ct.transfers_in)
        if moves:
            out.append(f"Changes from your current squad ({len(ct.transfers_in)} players change, {kept} stay; "
                       "OUT prices are your selling prices):\n\n" + _md(pd.DataFrame(moves)) + "\n")
        else:
            out.append("This squad is identical to your current one -- the chip would change nothing.\n")
        flagged = lt[lt["availability"] != ""]
        if len(flagged):
            out.append("Check team news: " + "; ".join(f"{r.player} ({r.availability})" for r in flagged.itertuples()) + ".\n")
    out.append("These squads come from the same projections as everything else, so check team news and "
               "prices on the FPL site before you confirm a chip -- once played it can't be undone.\n")
    return out


def cmd_report(a) -> None:
    from etl.my_team import chips_available
    from model.analysis import (best_squad_from_scratch, lineup_table, load_context, squad_table,
                                value_table)
    from model.chips import build_chip_team, compute_chip_gains
    from model.transfers import plan_transfers

    params = ModelParams(horizon=a.horizon)
    conn = connect(a.db)
    ctx = load_context(conn, params)
    OUT.mkdir(exist_ok=True)
    pl = ctx.players.set_index("id")
    lines = [f"# FPL report -- next gameweek: GW{ctx.next_gw}\n"]
    warn = stale_warning(ctx.players)
    if warn:
        print("WARNING:", warn)
        lines.append(f"> **Warning:** {warn}\n")

    # 1. projections -------------------------------------------------------
    horizon = ctx.horizon_gws()
    xp = ctx.xp_all
    proj = ctx.players[["id", "web_name", "position", "team_id", "now_cost", "status", "news"]].copy()
    for g in horizon:
        proj[f"GW{g}"] = proj["id"].map(xp[g]).round(2)
    proj["horizon_xpts"] = proj["id"].map(xp[horizon].sum(axis=1)).round(1)
    proj.sort_values("horizon_xpts", ascending=False).to_csv(OUT / "projections.csv", index=False)

    # 2. value by position -------------------------------------------------
    val = value_table(ctx)
    val.drop(columns="_ok").to_csv(OUT / "value_by_position.csv", index=False)
    lines.append(f"## Best value by position (next {len(horizon)} GWs, starters only)\n")
    for pos in ("GK", "DEF", "MID", "FWD"):
        top = val[(val["pos"] == pos) & val["_ok"]].head(8)[
            ["player", "team", "price", "xpts", "xpts_per_m", "xpts_over_repl_per_m"]]
        lines.append(f"**{pos}**\n\n{_md(top)}\n")

    # 3. best squad from scratch ------------------------------------------
    print("Solving best 100.0m squad ...")
    best = best_squad_from_scratch(ctx, a.horizon)
    tbl = squad_table(ctx, best)
    tbl.to_csv(OUT / "best_squad.csv", index=False)
    lu = best.lineups[ctx.next_gw]
    lines.append(f"## Best possible squad at £100.0m (Wildcard-style, optimised over {len(horizon)} GWs)\n")
    lines.append(f"Cost £{best.cost/10:.1f}m | formation {lu.formation} | "
                 f"horizon score {best.objective:.1f}\n\n{_md(tbl)}\n")

    # 4. your team: transfers + chips -------------------------------------
    sq = _load_my_squad(a)
    if sq is None:
        lines.append("## Your team\n\nNo team loaded. Run `python run.py team --entry-id <id>` "
                     "(or create data/my_team.json) to get transfer and chip advice.\n")
    else:
        avail = chips_available(sq.chips_used, ctx.next_gw)
        lines.append("## Your team\n")
        lines.append(f"Bank £{sq.bank/10:.1f}m | squad value £{sum(sq.sell_price.values())/10:.1f}m (selling) | "
                     f"free transfers {sq.free_transfers} | chips left: "
                     + "; ".join(f"set {s}: {', '.join(CHIP_LABEL[c] for c in sorted(v)) or 'none'}"
                                 for s, v in avail.items()) + "\n")
        print("Planning transfers ...")
        buffer = int(round(a.buffer * 10))
        plan = plan_transfers(ctx.players, ctx.xp_all, ctx.xp_cons_all, ctx.weights(), sq.players,
                              sq.sell_price, sq.bank - buffer, sq.free_transfers, ctx.params)
        transfer_at = len(lines)
        lines.append("### Transfer recommendation\n")
        lines.append(f"**{plan.reason}**\n")
        if plan.pairs:
            lines.append(_md(pd.DataFrame(plan.pairs)[["out", "in", "sell_out", "price_in",
                                                       "out_xpts", "in_xpts", "gain"]]) + "\n")
            spent = sum(p["price_in"] for p in plan.pairs); got = sum(p["sell_out"] for p in plan.pairs)
            lines.append(f"**Budget check:** bank £{sq.bank/10:.1f}m + £{got:.1f}m from selling "
                         f"(`sell_out`, your selling prices) - £{spent:.1f}m buying = "
                         f"**£{(sq.bank/10 + got - spent):.1f}m left**"
                         + (f" (the plan keeps a £{a.buffer:.1f}m safety buffer)" if buffer else "") + ". "
                         "Please confirm the `sell_out` prices on the FPL Transfers page before "
                         "relying on this -- if they differ, correct `sell_price` in data/my_team.json "
                         "and re-run.\n")
        opt_rows = [{"transfers": o.n_transfers, "hits": o.hits, "horizon_pts": round(o.objective, 1),
                     "net_after_costs": round(o.net, 1),
                     "long_term_check": None if o.robust_net is None else round(o.robust_net, 1)}
                    for o in plan.options]
        lines.append("Options considered:\n\n" + _md(pd.DataFrame(opt_rows)) + "\n")
        (OUT / "transfers.json").write_text(json.dumps(
            {"reason": plan.reason, "free_transfers": plan.free_transfers, "moves": plan.pairs,
             "options": opt_rows}, indent=2), encoding="utf-8")

        # ---- your XI, bench and captain for the next gameweek, after the suggested transfers
        gw = ctx.next_gw
        lt, lu = lineup_table(ctx, plan.chosen.squad, gw)
        _, lu_now = lineup_table(ctx, sq.players, gw)
        lt.to_csv(OUT / "my_lineup.csv", index=False)
        names = ctx.players.set_index("id")["web_name"]
        pts = lu.xi_points + lu.captain_extra
        pts_now = lu_now.xi_points + lu_now.captain_extra
        lines.append(f"### Your lineup for GW{gw}"
                     + (" (after the suggested transfers)" if plan.chosen.n_transfers
                        else " (no transfers suggested, so this is your current squad)") + "\n")
        compare = (f" ({pts_now:.1f} without the transfers)" if plan.chosen.n_transfers else "")
        lines.append(f"Formation **{lu.formation}** | Captain **{names[lu.captain]}** | "
                     f"Vice-captain **{names[lu.vice]}** | Expected points **{pts:.1f}**{compare}"
                     f" | Bench expected {lu.bench_points:.1f}\n")
        lines.append(_md(lt) + "\n")
        flagged = lt[lt["availability"] != ""]
        if len(flagged):
            lines.append("Check team news before the deadline: " + "; ".join(
                f"{r.player} ({r.availability})" for r in flagged.itertuples()) + ".\n")
        lines.append(f"Based on GW{gw} projections only. The bench order is goalkeeper first, then outfield "
                     "players by expected points. Re-run closer to the deadline if team news changes.\n")

        print("Planning chips (this solves a few dozen optimisation problems) ...")
        cg = compute_chip_gains(ctx.players, ctx.xp_all, sq.players, sq.sell_price, sq.bank,
                                ctx.next_gw, ctx.params, avail, quick=a.quick,
                                baseline_ids=plan.chosen.squad)
        tab = cg.table.copy()
        tab.insert(0, "n_fix_total", ctx.proj.long.groupby("gw")["n_fix"].sum().reindex(tab.index).fillna(0).astype(int))
        tab.round(2).to_csv(OUT / "chip_plan.csv")
        lines.append("### Chip plan\n")
        if cg.schedule:
            sched = pd.DataFrame([{"chip": CHIP_LABEL[k.split("@")[0]], "set": k.split("@")[1][3:],
                                   "play in GW": g,
                                   "est. gain (pts)": round(float(cg.table.at[g, k.split("@")[0]]), 1)}
                                  for k, g in sorted(cg.schedule.items(), key=lambda kv: kv[1])])
            lines.append(_md(sched) + f"\n\nTotal estimated gain: {cg.total_gain:.1f} pts. "
                         "Gains are estimates and interact (e.g. a Wildcard changes your squad); "
                         "re-run weekly as doubles/blanks are confirmed.\n")
        else:
            lines.append("No chips left to schedule.\n")
        # ---- the squad a Free Hit / Wildcard would pick, when one is recommended for this gameweek
        gw_now = ctx.next_gw
        active_set = 1 if gw_now <= 19 else 2
        now_chips = [k.split("@")[0] for k, g in cg.schedule.items()
                     if g == gw_now and k.split("@")[0] in ("wildcard", "freehit")]
        if a.chip_teams:
            now_chips += [c for c in ("freehit", "wildcard")
                          if c in avail.get(active_set, set()) and c not in now_chips]
        if now_chips:
            for line in _chip_team_sections(ctx, sq, plan, gw_now, now_chips, cg, build_chip_team,
                                            recommended=[c for c in now_chips
                                                         if any(k.startswith(c + "@") and g == gw_now
                                                                for k, g in cg.schedule.items())]):
                lines.append(line)
            lines.insert(transfer_at, _chip_vs_transfer_note(
                [c for c in now_chips if any(k.startswith(c + "@") and g == gw_now
                                             for k, g in cg.schedule.items())]))
        top_gain = cg.table[["wildcard", "freehit", "bboost", "3xc"]].round(1)
        lines.append("Estimated gain by gameweek (pts):\n\n" + _md(top_gain.reset_index()) + "\n")

    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nFiles written to {OUT}/")


def _safe_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def main(argv=None) -> None:
    _safe_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=str(DEFAULT_DB))
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("refresh", help="pull data from the FPL API")
    p.add_argument("--all-players", action="store_true", help="fetch history for every player")
    p.add_argument("--cache-ttl", type=float, default=0, help="reuse cached API responses younger than N minutes")
    p.set_defaults(fn=cmd_refresh)

    p = sub.add_parser("players", help="search player ids")
    p.add_argument("--search", required=True)
    p.set_defaults(fn=cmd_players)

    p = sub.add_parser("team", help="snapshot your squad from your FPL entry id")
    p.add_argument("--entry-id", type=int, required=True)
    p.add_argument("--team-file", default=str(DEFAULT_TEAM))
    p.add_argument("--free-transfers", type=int)
    p.add_argument("--bank", type=float, help="in £m, e.g. 0.5")
    p.add_argument("--swap", action="append", metavar="OUT=IN",
                   help="a transfer you've made that FPL's public data doesn't show yet, by name or id, "
                        "e.g. --swap Saka=Palmer (repeat for more). Only use it if the squad printed "
                        "still has the OUT player.")
    p.add_argument("--chips-used", nargs="*", help="e.g. wildcard@5 bboost@9  (names: wildcard freehit bboost 3xc)")
    p.set_defaults(fn=cmd_team)

    p = sub.add_parser("report", help="projections, best squad, transfers, chip plan")
    p.add_argument("--team-file", default=str(DEFAULT_TEAM))
    p.add_argument("--horizon", type=int, default=8)
    p.add_argument("--free-transfers", type=int)
    p.add_argument("--bank", type=float)
    p.add_argument("--quick", action="store_true", help="faster, rougher chip scan")
    p.add_argument("--chip-teams", action="store_true",
                   help="always show the Free Hit and Wildcard squads for this gameweek, "
                        "not only when the plan says to play one now")
    p.add_argument("--buffer", type=float, default=0.0,
                   help="£m of budget to hold back as a safety margin for transfers, e.g. 0.1")
    p.set_defaults(fn=cmd_report)

    p = sub.add_parser("backtest", help="check the model against held-out gameweeks")
    p.add_argument("--k", type=int, default=3, help="gameweeks predicted per test")
    p.add_argument("--first-cutoff", type=int, default=6)
    p.add_argument("--last-cutoff", type=int)
    p.set_defaults(fn=cmd_backtest)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
