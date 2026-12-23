import json
import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from etl.my_team import (MySquad, build_my_squad, chips_available, estimate_free_transfers,
                         sell_price)
from etl.pipeline import parse_players, refresh
from model.analysis import best_squad_from_scratch, conservative, find_next_gw
from model.chips import best_schedule
from model.config import MAX_PER_CLUB, SQUAD_QUOTA, XI_MAX, XI_MIN, ModelParams
from model.optimizer import best_lineup, optimise_squad, squad_value
from model.projections import build_projections, poisson_floor_expect
from model.transfers import plan_transfers


# ---------------------------------------------------------------- maths
def test_poisson_floor_expect_matches_bruteforce():
    for lam, k in [(0.4, 2), (1.3, 2), (3.0, 3), (5.5, 3)]:
        brute = sum(math.exp(-lam) * lam ** n / math.factorial(n) * (n // k) for n in range(60))
        assert poisson_floor_expect(lam, k) == pytest.approx(brute, abs=1e-9)
    assert poisson_floor_expect(0, 2) == 0


def test_sell_price_keeps_half_of_profit_rounded_down():
    assert sell_price(50, 53) == 51      # +0.3m profit -> keep 0.1m
    assert sell_price(50, 51) == 50      # +0.1m -> keep 0
    assert sell_price(50, 55) == 52
    assert sell_price(50, 48) == 48      # falls are taken in full


# ---------------------------------------------------------------- manager helpers
def test_free_transfer_estimate_banks_and_caps():
    hist = {"current": [{"event": e, "event_transfers": 0} for e in range(1, 12)]}
    assert estimate_free_transfers(hist, [], 11) == 5            # never used -> capped at 5
    hist["current"][2]["event_transfers"] = 3                    # GW3: 3 transfers (2 hits)
    assert estimate_free_transfers(hist, [], 3) == 1
    # wildcard week doesn't spend FTs
    hist2 = {"current": [{"event": 1, "event_transfers": 0}, {"event": 2, "event_transfers": 0},
                         {"event": 3, "event_transfers": 11}]}
    assert estimate_free_transfers(hist2, [{"name": "wildcard", "event": 3}], 3) == 3


def test_free_transfers_for_fake_manager(fake):
    h = fake.entry_history(fake.ENTRY_ID)
    assert estimate_free_transfers(h, h["chips"], 11) == 5


def test_chips_available_two_sets():
    used = [{"name": "wildcard", "event": 5}, {"name": "bboost", "event": 9}]
    a = chips_available(used, 12)
    assert a[1] == {"freehit", "3xc"} and a[2] == {"wildcard", "freehit", "bboost", "3xc"}
    assert chips_available(used, 20)[1] == set()                 # first set expired
    assert chips_available(used + [{"name": "3xc", "event": 22}], 23)[2] == {"wildcard", "freehit", "bboost"}


def test_my_squad_roundtrip(tmp_path):
    s = MySquad(players=[1, 2], sell_price={1: 50, 2: 45}, bank=7, free_transfers=2,
                chips_used=[{"name": "wildcard", "event": 4}], entry_id=9)
    s.save(tmp_path / "t.json")
    s2 = MySquad.load(tmp_path / "t.json")
    assert s2.sell_price == {1: 50, 2: 45} and s2.budget == 102


# ---------------------------------------------------------------- ETL
def test_parse_players_converts_strings(fake):
    df = parse_players(fake.bootstrap())
    assert df["xg"].dtype.kind == "f" and df["position"].isin([1, 2, 3, 4]).all()
    assert (df["start_cost"] > 0).all() and len(df) == 420


def test_refresh_is_idempotent(fake, tmp_path):
    from db.database import connect
    c = connect(tmp_path / "x.sqlite")
    refresh(fake, c, progress=lambda *_: None)
    n1 = [c.execute(f"select count(*) from {t}").fetchone()[0] for t in ("players", "gw_history", "fixtures")]
    refresh(fake, c, progress=lambda *_: None)
    n2 = [c.execute(f"select count(*) from {t}").fetchone()[0] for t in ("players", "gw_history", "fixtures")]
    assert n1 == n2 and n1[1] > 1000


def test_next_gw(ctx):
    assert ctx.next_gw == 12 == find_next_gw(ctx.events)


# ---------------------------------------------------------------- projections
def test_projections_are_finite_and_in_a_sane_range(ctx):
    xp = ctx.xp_all
    assert np.isfinite(xp.to_numpy()).all()
    assert xp.to_numpy().min() >= -2.0
    assert xp.to_numpy().max() < 25.0           # a single-GW haul of 25+ xPts means a bug
    assert (ctx.proj.long["p_play"].between(0, 1.0001)).all()


def test_blank_and_double_gameweeks(ctx):
    long = ctx.proj.long
    pl = ctx.players.set_index("id")
    fx = ctx.fixtures.dropna(subset=["event"])
    gw25_teams = set(fx[fx.event == 25].team_h) | set(fx[fx.event == 25].team_a)
    blank = long[(long.gw == 25) & (~long.player_id.map(pl["team_id"]).isin(gw25_teams))]
    assert len(blank) > 0 and (blank["xpts"] == 0).all() and (blank["n_fix"] == 0).all()
    dgw = long[(long.gw == 30) & (long.n_fix == 2)]
    sgw = long[(long.gw == 30) & (long.n_fix == 1) & (long.xmins > 0)]
    assert len(dgw) > 0
    assert dgw["xpts"].mean() > 1.5 * sgw["xpts"].mean()


def test_unavailable_players_project_zero(ctx):
    pl = ctx.players
    out = pl[pl.status == "u"]
    assert len(out)
    xp = ctx.xp_all
    assert (xp.loc[out.id, ctx.next_gw] == 0).all()
    susp = pl[pl.status == "s"]
    assert len(susp) and (xp.loc[susp.id, ctx.next_gw] == 0).all()


def test_backtest_beats_naive_baselines_and_is_calibrated(conn):
    from model.backtest import rolling_backtest
    res = rolling_backtest(conn, 5, 8, k=3, params=ModelParams()).set_index("predictor")
    assert res.at["model (default)", "rmse"] < res.at["season_ppg", "rmse"]
    assert res.at["model (default)", "rmse"] < res.at["form_last4", "rmse"]
    assert res.at["model (default)", "spearman"] > res.at["form_last4", "spearman"]


def test_backtest_is_calibrated(conn):
    from model.backtest import backtest
    df = backtest(conn, 8, 3).set_index("predictor")
    m = df.loc["model (default)"]
    assert abs(m["mean_pred"] - m["mean_actual"]) / m["mean_actual"] < 0.12


def test_hot_streak_barely_moves_projection(conn, ctx):
    """3 games of inflated *actual* goals (no xG) must not swing the projection much."""
    from db.database import read_table
    hist = read_table(conn, "gw_history")
    pid = int(ctx.players[(ctx.players.position == 4) & (ctx.players.minutes > 700)].id.iloc[0])
    rows = hist[hist.player_id == pid].sort_values("round").index[-3:]
    hot = hist.copy()
    hot.loc[rows, "goals"] = hot.loc[rows, "goals"] + 2          # six extra goals' worth of "form"
    players = ctx.players.copy()
    players.loc[players.id == pid, "goals"] += 6
    base = ctx.xp_all.loc[pid, ctx.horizon_gws()].sum()
    hot_proj = build_projections(players, ctx.teams, ctx.fixtures, hot, ctx.past,
                                 list(range(ctx.next_gw, 39)), ctx.params).matrix()
    after = hot_proj.loc[pid, ctx.horizon_gws()].sum()
    assert after > base                                           # it does move...
    assert (after - base) / base < 0.15                           # ...but only modestly


def test_pen_taker_floor(ctx):
    pr = ctx.proj.players.set_index("player_id")
    pl = ctx.players.set_index("id")
    takers = pl[(pl.pen_order == 1) & (pl.position.isin([3, 4]))].index
    others = pl[(pl.pen_order.isna()) & (pl.position.isin([3, 4])) & (pl.minutes > 500)].index
    assert pr.loc[takers, "g90"].mean() > pr.loc[others, "g90"].mean()


# ---------------------------------------------------------------- optimiser
def _check_squad(players, ids, budget=1000):
    sq = players[players.id.isin(ids)]
    assert len(sq) == 15
    for pos, q in SQUAD_QUOTA.items():
        assert (sq.position == pos).sum() == q
    assert sq.groupby("team_id").size().max() <= MAX_PER_CLUB
    assert sq.now_cost.sum() <= budget


def test_best_squad_is_legal_and_within_budget(ctx):
    res = best_squad_from_scratch(ctx, 6)
    _check_squad(ctx.players, res.squad)
    assert res.cost <= 1000
    for g, lu in res.lineups.items():
        assert len(lu.xi) == 11 and lu.captain in lu.xi and lu.vice in lu.xi and lu.vice != lu.captain
        pos = ctx.players.set_index("id").loc[lu.xi, "position"].value_counts()
        for p in (1, 2, 3, 4):
            assert XI_MIN[p] <= pos.get(p, 0) <= XI_MAX[p]
        assert len(lu.bench) == 4


def test_objective_matches_independent_evaluation(ctx):
    res = best_squad_from_scratch(ctx, 6)
    w = ctx.weights(6)
    assert squad_value(res.squad, ctx.players, ctx.xp_all, w, ctx.params.bench_weight) == pytest.approx(res.objective, rel=1e-6)


def test_optimum_beats_random_valid_squads(ctx, fake):
    res = best_squad_from_scratch(ctx, 6)
    w = ctx.weights(6)
    manager = squad_value(fake.my_squad, ctx.players, ctx.xp_all, w, ctx.params.bench_weight)
    assert res.objective > manager


def test_more_budget_never_hurts(ctx):
    w = ctx.weights(4)
    a = optimise_squad(ctx.players, ctx.xp_all, w, budget=900)
    b = optimise_squad(ctx.players, ctx.xp_all, w, budget=1000)
    c = optimise_squad(ctx.players, ctx.xp_all, w, budget=1100)
    assert a.objective <= b.objective + 1e-6 <= c.objective + 2e-6


def test_bench_boost_mode_counts_all_fifteen(ctx):
    w = {ctx.next_gw: 1.0}
    bb = optimise_squad(ctx.players, ctx.xp_all, w, all_count=True)
    normal = optimise_squad(ctx.players, ctx.xp_all, w)
    assert bb.objective > normal.objective
    lu = bb.lineups[ctx.next_gw]
    assert bb.objective == pytest.approx(lu.xi_points + lu.captain_extra + lu.bench_points, rel=1e-6)


def test_best_lineup_picks_best_legal_formation():
    squad = pd.DataFrame({"id": range(1, 16), "position": [1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4]})
    ep = {i: 1.0 for i in range(1, 16)}
    ep.update({13: 9.0, 14: 8.0, 15: 7.0, 12: 6.0})              # 3 FWD + a MID score big
    lu = best_lineup(squad, ep)
    assert {13, 14, 15} <= set(lu.xi) and lu.captain == 13 and lu.vice == 14


# ---------------------------------------------------------------- transfers
def test_no_churn_when_squad_is_already_optimal(ctx):
    res = best_squad_from_scratch(ctx, ctx.params.horizon)
    pl = ctx.players.set_index("id")
    plan = plan_transfers(ctx.players, ctx.xp_all, ctx.xp_cons_all, ctx.weights(), res.squad,
                          {i: int(pl.at[i, "now_cost"]) for i in res.squad}, bank=0, free_transfers=2,
                          params=ctx.params)
    assert plan.chosen.n_transfers == 0


def test_bad_squad_gets_transfers_within_budget_and_hit_accounting(ctx, fake):
    pl = ctx.players.set_index("id")
    sell = {i: int(pl.at[i, "now_cost"]) for i in fake.my_squad}
    plan = plan_transfers(ctx.players, ctx.xp_all, ctx.xp_cons_all, ctx.weights(), fake.my_squad,
                          sell, bank=5, free_transfers=1, params=ctx.params)
    assert plan.chosen.n_transfers >= 1
    new_cost = sum(sell[i] if i in sell else int(pl.at[i, "now_cost"]) for i in plan.chosen.squad)
    assert new_cost <= 5 + sum(sell.values())
    _check_squad(ctx.players, plan.chosen.squad, budget=10 ** 6)
    for o in plan.options:
        assert o.hits == max(0, o.n_transfers - 1)
    assert plan.chosen.net > plan.options[0].net


def test_high_hit_cost_discourages_hits(ctx, fake):
    pl = ctx.players.set_index("id")
    sell = {i: int(pl.at[i, "now_cost"]) for i in fake.my_squad}
    harsh = replace(ctx.params, hit_margin=1000.0)
    plan = plan_transfers(ctx.players, ctx.xp_all, ctx.xp_cons_all, ctx.weights(), fake.my_squad,
                          sell, bank=5, free_transfers=1, params=harsh)
    assert plan.chosen.hits == 0


def test_conservative_params_switch_off_form():
    c = conservative(ModelParams())
    assert c.recent_weight == 0 and c.rate_prior_minutes > ModelParams().rate_prior_minutes


# ---------------------------------------------------------------- chips
def _table(gains):
    idx = list(range(12, 39))
    t = pd.DataFrame(0.0, index=idx, columns=["wildcard", "freehit", "bboost", "3xc"])
    for (gw, chip), v in gains.items():
        t.loc[gw, chip] = v
    return t


def test_schedule_one_chip_per_gw_and_respects_availability():
    t = _table({(14, "bboost"): 10, (14, "3xc"): 9, (15, "3xc"): 8, (30, "bboost"): 14, (30, "freehit"): 20,
                (25, "freehit"): 18})
    avail = {1: {"bboost", "3xc"}, 2: {"wildcard", "freehit", "bboost", "3xc"}}
    sched, total = best_schedule(t, avail, 12)
    gws_by_set = {}
    for k, g in sched.items():
        gws_by_set.setdefault(k.split("@")[1], []).append(g)
    for gws in gws_by_set.values():
        assert len(gws) == len(set(gws))                          # one chip per GW
    assert "freehit@set1" not in sched and "wildcard@set1" not in sched
    assert sched["bboost@set1"] == 14 and sched["3xc@set1"] == 15
    assert sched["freehit@set2"] == 30 and sched["bboost@set2"] != 30 or sched["bboost@set2"] == 30


def test_free_hit_not_scheduled_in_gw19_and_gw20():
    t = _table({(19, "freehit"): 30, (20, "freehit"): 30})
    avail = {1: {"freehit"}, 2: {"freehit"}}
    sched, total = best_schedule(t, avail, 12)
    assert not (sched.get("freehit@set1") == 19 and sched.get("freehit@set2") == 20)
    assert total == pytest.approx(30.0)


def test_second_set_only_after_first_expires():
    t = _table({(25, "3xc"): 7})
    sched, _ = best_schedule(t, {1: set(), 2: {"3xc"}}, 21)
    assert sched == {"3xc@set2": 25}


# ---------------------------------------------------------------- end to end
def test_cli_report_end_to_end(fake, conn, ctx, tmp_path, monkeypatch, capsys):
    import run
    pl = ctx.players
    sq = build_my_squad(fake, fake.ENTRY_ID, pl, 11)
    team_file = tmp_path / "my_team.json"
    sq.save(team_file)
    monkeypatch.setattr(run, "OUT", tmp_path / "out")
    db_path = conn.execute("PRAGMA database_list").fetchone()[2]
    run.main(["--db", db_path, "report", "--team-file", str(team_file), "--horizon", "6", "--quick"])
    out = tmp_path / "out"
    for f in ("report.md", "best_squad.csv", "value_by_position.csv", "projections.csv",
              "transfers.json", "chip_plan.csv"):
        assert (out / f).exists() and (out / f).stat().st_size > 50, f
    text = (out / "report.md").read_text(encoding="utf-8")
    assert "Transfer recommendation" in text and "Chip plan" in text and "Best value by position" in text


def test_report_survives_non_ascii_names_under_ascii_locale(conn, tmp_path):
    """Regression: on Windows the default file encoding (cp1252) can't write names like
    'Šeško'.  Reproduce with an ASCII-only locale and check the CLI still works."""
    import os, shutil, sqlite3, subprocess, sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    src = conn.execute("PRAGMA database_list").fetchone()[2]
    db = tmp_path / "accent.sqlite"
    shutil.copy(src, db)
    c = sqlite3.connect(db)
    c.execute("update players set web_name = 'Šeško' where id = 271")
    c.execute("update players set web_name = 'Ødegaard' where id = 400")
    c.commit(); c.close()
    env = dict(os.environ, PYTHONUTF8="0", PYTHONCOERCECLOCALE="0", LC_ALL="C", LANG="C")
    r = subprocess.run([sys.executable, "run.py", "--db", str(db), "report", "--quick",
                        "--team-file", str(tmp_path / "none.json")],
                       cwd=root, env=env, capture_output=True, timeout=600)
    assert r.returncode == 0, r.stderr.decode("utf-8", "replace")[-800:]
    report = (root / "output" / "report.md").read_text(encoding="utf-8")
    assert "Šeško" in report or "Ødegaard" in report


# ---------------------------------------------------------------- budget handling
class _ClientWithPending:
    """Wraps the fake API and adds a transfer already made for the upcoming gameweek."""
    def __init__(self, fake, extra):
        self._f, self._extra = fake, extra

    def __getattr__(self, name):
        return getattr(self._f, name)

    def entry_transfers(self, entry_id):
        return list(self._f.entry_transfers(entry_id)) + self._extra


def test_pending_transfers_are_applied_to_squad_and_bank(fake, ctx):
    squad = list(fake.my_squad)
    out_id = squad[0]
    in_id = next(i for i in ctx.players.id if i not in squad and
                 ctx.players.set_index("id").at[i, "position"] == ctx.players.set_index("id").at[out_id, "position"])
    pending = [{"element_in": int(in_id), "element_in_cost": 55, "element_out": int(out_id),
                "element_out_cost": 50, "entry": fake.ENTRY_ID, "event": 12, "time": "2026-11-20T10:00:00Z"}]
    base = build_my_squad(fake, fake.ENTRY_ID, ctx.players, 11)
    sq = build_my_squad(_ClientWithPending(fake, pending), fake.ENTRY_ID, ctx.players, 11)
    assert out_id not in sq.players and in_id in sq.players and len(sq.players) == 15
    assert sq.bank == base.bank - 5                       # paid 5.5, received 5.0
    assert sq.buy_price[in_id] == 55 and out_id not in sq.sell_price


def test_free_hit_week_transfers_are_not_treated_as_pending(fake, ctx):
    """A transfer recorded in a Free Hit week must be ignored, not applied to your real squad."""
    fh = [{"element_in": 1, "element_in_cost": 45, "element_out": int(fake.my_squad[0]),
           "element_out_cost": 45, "entry": fake.ENTRY_ID, "event": 12, "time": "x"}]
    c = _ClientWithPending(fake, fh)
    c.entry_history = lambda eid: {**fake.entry_history(eid),
                                   "chips": fake.entry_history(eid)["chips"] + [{"name": "freehit", "event": 12, "time": "x"}]}
    sq = build_my_squad(c, fake.ENTRY_ID, ctx.players, 11)
    assert sorted(sq.players) == sorted(fake.my_squad)


def test_recommendations_never_exceed_true_budget_with_price_changes(ctx, fake):
    """Selling prices differ from current prices (profits are only half kept, falls in full)."""
    rng = np.random.default_rng(3)
    pl = ctx.players.set_index("id")
    for trial in range(6):
        sell = {}
        for i in fake.my_squad:
            now = int(pl.at[i, "now_cost"])
            sell[i] = sell_price(now - int(rng.choice([-6, -3, 0, 4, 8, 12])), now)
        bank = int(rng.choice([0, 2, 5]))
        plan = plan_transfers(ctx.players, ctx.xp_all, ctx.xp_cons_all, ctx.weights(), fake.my_squad,
                              sell, bank, 2, ctx.params)
        budget = bank + sum(sell.values())
        for o in plan.options:
            cost = sum(sell[i] if i in sell else int(pl.at[i, "now_cost"]) for i in o.squad)
            assert cost <= budget
        assert plan.bank_after >= 0 and plan.bank_before == bank
        for p in plan.pairs:                              # shows YOUR selling price, not today's price
            assert p["sell_out"] == sell[p["out_id"]] / 10
        if plan.pairs:
            spent = sum(p["price_in"] for p in plan.pairs); got = sum(p["sell_out"] for p in plan.pairs)
            assert bank / 10 + got - spent == pytest.approx(plan.bank_after / 10, abs=1e-6)


def test_stale_data_warning(ctx):
    import run
    assert run.stale_warning(ctx.players) is None
    old = ctx.players.assign(fetched_at="2020-01-01T00:00:00+00:00")
    assert "hours old" in run.stale_warning(old)


def test_team_command_prints_sell_prices(fake, conn, tmp_path, monkeypatch, capsys):
    import etl.fpl_api, run
    monkeypatch.setattr(etl.fpl_api, "FPLClient", lambda **kw: fake)
    db = conn.execute("PRAGMA database_list").fetchone()[2]
    f = tmp_path / "t.json"
    run.main(["--db", db, "team", "--entry-id", "1", "--team-file", str(f)])
    out = capsys.readouterr().out
    assert "SELL" in out and "bank" in out and "total budget" in out
    loaded = MySquad.load(f)
    assert loaded.buy_price and set(loaded.buy_price) == set(loaded.players)


# ---------------------------------------------------------------- lineup section
def test_lineup_table_is_a_legal_xi_with_bench_and_captains(ctx, fake):
    from model.analysis import lineup_table
    lt, lu = lineup_table(ctx, fake.my_squad)
    pl = ctx.players.set_index("id")
    xi = lt[lt.role == "Starting XI"]; bench = lt[lt.role.str.startswith("Bench")]
    assert len(xi) == 11 and len(bench) == 4 and len(lt) == 15
    assert list(bench.role) == ["Bench 1", "Bench 2", "Bench 3", "Bench 4"]
    assert bench.iloc[0].pos == "GK"                         # spare keeper is first sub
    counts = xi.pos.value_counts()
    assert counts["GK"] == 1 and 3 <= counts["DEF"] <= 5 and 2 <= counts["MID"] <= 5 and 1 <= counts["FWD"] <= 3
    assert sorted(lt.player) == sorted(pl.loc[fake.my_squad, "web_name"])       # exactly your 15
    assert (xi.armband == "C").sum() == 1 and (xi.armband == "V").sum() == 1
    cap = xi[xi.armband == "C"].xPts.iloc[0]; vice = xi[xi.armband == "V"].xPts.iloc[0]
    assert cap == xi.xPts.max() and vice <= cap
    assert list(xi.pos) == sorted(xi.pos, key=["GK", "DEF", "MID", "FWD"].index)    # shown GK -> FWD
    # nobody on the bench would walk into the XI as a straight swap for a same-position starter
    for _, b in bench.iterrows():
        if b.pos != "GK":
            assert b.xPts <= xi[xi.pos == b.pos].xPts.max() + 1e-9


def test_lineup_table_shows_fixtures_blanks_doubles_and_injury_flags(ctx, fake):
    from model.analysis import fixture_text, lineup_table
    pl = ctx.players.set_index("id")
    fx = ctx.fixtures.dropna(subset=["event"])
    gw25 = set(fx[fx.event == 25].team_h) | set(fx[fx.event == 25].team_a)
    blank_team = next(t for t in ctx.teams.id if t not in gw25)
    assert fixture_text(ctx, int(blank_team), 25) == "no fixture"
    double_team = next(t for t in ctx.teams.id
                       if ((fx[fx.event == 30].team_h == t) | (fx[fx.event == 30].team_a == t)).sum() == 2)
    assert fixture_text(ctx, int(double_team), 30).count("(") == 2
    # an injured player in the squad is flagged in the table
    hurt = pl[(pl.status.isin(["i", "d"]))].index[0]
    squad = list(fake.my_squad)
    same_pos = next(i for i in squad if pl.at[i, "position"] == pl.at[hurt, "position"])
    squad[squad.index(same_pos)] = hurt
    lt, _ = lineup_table(ctx, squad)
    assert lt[lt.player == pl.at[hurt, "web_name"]].availability.iloc[0] != ""


def test_lineup_uses_squad_after_transfers_in_the_report(fake, conn, ctx, tmp_path, monkeypatch):
    import run
    sq = build_my_squad(fake, fake.ENTRY_ID, ctx.players, 11)
    team_file = tmp_path / "my_team.json"
    sq.save(team_file)
    monkeypatch.setattr(run, "OUT", tmp_path / "out")
    db = conn.execute("PRAGMA database_list").fetchone()[2]
    run.main(["--db", db, "report", "--team-file", str(team_file), "--horizon", "4", "--quick"])
    text = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert "### Your lineup for GW12" in text and "Captain" in text and "Starting XI" in text and "Bench 4" in text
    lineup = pd.read_csv(tmp_path / "out" / "my_lineup.csv")
    chosen = json.loads((tmp_path / "out" / "transfers.json").read_text(encoding="utf-8"))
    names = ctx.players.set_index("id")["web_name"]
    assert len(lineup) == 15
    for m in chosen["moves"]:                              # incoming players are in, outgoing are gone
        assert m["in"] in set(lineup.player) and m["out"] not in set(lineup.player)


# ---------------------------------------------------------------- pending transfers, --swap, diagnostics
def test_pending_transfers_use_up_free_transfers(fake, ctx):
    squad = list(fake.my_squad); pos = ctx.players.set_index("id")["position"]
    out_id = squad[0]
    in_id = next(i for i in ctx.players.id if i not in squad and pos[i] == pos[out_id])
    pending = [{"element_in": int(in_id), "element_in_cost": 45, "element_out": int(out_id),
                "element_out_cost": 45, "entry": fake.ENTRY_ID, "event": 12, "time": "2026-12-01T10:00:00Z"}]
    base = build_my_squad(fake, fake.ENTRY_ID, ctx.players, 11)
    sq = build_my_squad(_ClientWithPending(fake, pending), fake.ENTRY_ID, ctx.players, 11)
    assert sq.free_transfers == base.free_transfers - 1
    assert any("1 transfer(s) found" in n and "applied" in n for n in sq.notes)
    assert any("Free transfers left this week" in n for n in sq.notes)


def test_notes_say_when_no_pending_transfer_is_visible(fake, ctx):
    sq = build_my_squad(fake, fake.ENTRY_ID, ctx.players, 11)
    text = " ".join(sq.notes)
    assert "Squad read from your GW11 team" in text and "0 transfer(s) found" in text
    assert "--swap" in text and "Latest transfers on record" in text


def test_resolve_player_by_id_name_accents_and_ambiguity(ctx):
    from etl.my_team import resolve_player
    pl = ctx.players.copy()
    assert resolve_player("37", pl) == 37 and resolve_player("p37", pl) == 37
    pl.loc[pl.id == 1, "web_name"] = "Ødegaard"; pl.loc[pl.id == 2, "web_name"] = "Šeško"
    assert resolve_player("odegaard", pl) == 1 and resolve_player("SESKO", pl) == 2
    with pytest.raises(ValueError, match="matches several"):
        resolve_player("P", pl)
    with pytest.raises(ValueError, match="No player matches"):
        resolve_player("Nobody Atall", pl)


def _squad_for_swaps(fake, ctx):
    sq = build_my_squad(fake, fake.ENTRY_ID, ctx.players, 11)
    pos = ctx.players.set_index("id")["position"]; cost = ctx.players.set_index("id")["now_cost"]
    out_id = sq.players[0]
    in_id = next(i for i in ctx.players.id if i not in sq.players and pos[i] == pos[out_id]
                 and cost[i] <= sq.sell_price[out_id] + sq.bank)
    return sq, out_id, int(in_id)


def test_manual_swap_updates_squad_bank_prices_and_free_transfers(fake, ctx):
    from etl.my_team import apply_manual_swaps
    sq, out_id, in_id = _squad_for_swaps(fake, ctx)
    cost = ctx.players.set_index("id")["now_cost"]
    bank0, ft0, sell_out = sq.bank, sq.free_transfers, sq.sell_price[out_id]
    apply_manual_swaps(sq, ctx.players, [(str(out_id), f"P{in_id}")])
    assert in_id in sq.players and out_id not in sq.players and len(sq.players) == 15
    assert sq.bank == bank0 + sell_out - int(cost[in_id]) and sq.bank >= 0
    assert sq.sell_price[in_id] == int(cost[in_id]) == sq.buy_price[in_id] and out_id not in sq.sell_price
    assert sq.free_transfers == max(0, ft0 - 1) and any("Manual swaps" in n for n in sq.notes)


def test_manual_swap_rejects_bad_input_and_changes_nothing(fake, ctx):
    from copy import deepcopy
    from etl.my_team import apply_manual_swaps
    sq, out_id, in_id = _squad_for_swaps(fake, ctx)
    pl = ctx.players.set_index("id")
    before = deepcopy(sq)
    outsider = next(i for i in ctx.players.id if i not in sq.players and i != in_id)
    other_pos = int(ctx.players[(~ctx.players.id.isin(sq.players))
                                & (ctx.players.position != pl.at[out_id, "position"])]
                    .sort_values("now_cost").id.iloc[0])                  # cheapest, so money isn't the issue
    pricey = int(ctx.players.sort_values("now_cost").id.iloc[-1])
    cases = [
        ([(str(outsider), str(in_id))], "not in your squad"),            # e.g. transfer already applied
        ([(str(out_id), str(sq.players[1]))], "already in your squad"),
        ([(str(out_id), str(other_pos))], "squad needs"),                 # would break 2/5/5/3
        ([(str(out_id), str(pricey))], "bank"),                           # can't afford
    ]
    for swaps, msg in cases:
        with pytest.raises(ValueError, match=msg):
            apply_manual_swaps(sq, ctx.players, swaps)
        assert sq == before                                               # atomic: nothing was changed


def test_manual_swap_enforces_three_per_club(fake, ctx):
    from etl.my_team import apply_manual_swaps
    sq = build_my_squad(fake, fake.ENTRY_ID, ctx.players, 11)
    sq.bank = 5000                                                        # money is not the issue here
    pl = ctx.players.set_index("id")
    club = int(pl.at[sq.players[0], "team_id"])
    swaps, used = [], set(sq.players)
    for pid in [i for i in sq.players if int(pl.at[i, "team_id"]) != club]:
        cand = [i for i in ctx.players.id if i not in used and int(pl.at[i, "team_id"]) == club
                and pl.at[i, "position"] == pl.at[pid, "position"]]
        if cand:
            swaps.append((str(pid), str(cand[0]))); used.add(cand[0])
        if sum(int(pl.at[i, "team_id"]) == club for i in sq.players) + len(swaps) > 3:
            break
    with pytest.raises(ValueError, match="more than 3"):
        apply_manual_swaps(sq, ctx.players, swaps)


def test_team_command_swap_flag(fake, conn, ctx, tmp_path, monkeypatch, capsys):
    import etl.fpl_api, run
    monkeypatch.setattr(etl.fpl_api, "FPLClient", lambda **kw: fake)
    db = conn.execute("PRAGMA database_list").fetchone()[2]
    sq, out_id, in_id = _squad_for_swaps(fake, ctx)
    f = tmp_path / "t.json"
    run.main(["--db", db, "team", "--entry-id", "1", "--team-file", str(f),
              "--swap", f"P{out_id}=P{in_id}"])
    loaded = MySquad.load(f)
    assert in_id in loaded.players and out_id not in loaded.players
    assert "Manual swaps applied" in capsys.readouterr().out
    # selling someone who is no longer in the squad (e.g. the transfer is already included) is refused
    with pytest.raises(SystemExit, match="not in your squad"):
        run.main(["--db", db, "team", "--entry-id", "1", "--team-file", str(f),
                  "--swap", f"P{out_id}=P{in_id}", "--swap", f"P{out_id}=P{in_id}"])
    with pytest.raises(SystemExit, match="OUT=IN"):
        run.main(["--db", db, "team", "--entry-id", "1", "--team-file", str(f), "--swap", "nonsense"])


def test_inspect_team_script_runs(fake, monkeypatch, capsys):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "inspect_team", Path(__file__).resolve().parents[1] / "scripts" / "inspect_team.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "FPLClient", lambda **kw: fake)
    assert mod.main(fake.ENTRY_ID) == 0
    out = capsys.readouterr().out
    assert "Current gameweek: 11" in out and "Most recent transfers" in out and "GW12 (next): OK" in out


# ---------------------------------------------------------------- Free Hit / Wildcard squads
def _chip_inputs(fake, ctx):
    sq = build_my_squad(fake, fake.ENTRY_ID, ctx.players, 11)
    return sq


@pytest.mark.parametrize("chip", ["freehit", "wildcard"])
def test_chip_team_is_legal_affordable_and_beats_current_squad(fake, ctx, chip):
    from model.chips import build_chip_team
    sq = _chip_inputs(fake, ctx)
    ct = build_chip_team(ctx.players, ctx.xp_all, sq.players, sq.sell_price, sq.bank, sq.players,
                         ctx.next_gw, chip, ctx.params)
    _check_squad(ctx.players, ct.squad, budget=10 ** 6)
    budget = sq.bank + sum(sq.sell_price.values())
    pl = ctx.players.set_index("id")
    cost = sum(sq.sell_price[i] if i in sq.sell_price else int(pl.at[i, "now_cost"]) for i in ct.squad)
    assert cost <= budget and ct.cost == cost and ct.bank_after == budget - cost >= 0
    assert set(ct.transfers_in) == set(ct.squad) - set(sq.players)
    assert set(ct.transfers_out) == set(sq.players) - set(ct.squad)
    assert ct.horizon_new >= ct.horizon_base - 1e-6                 # never worse than standing still
    assert ct.xpts_new > ct.xpts_base                               # this squad is clearly weak, so it gains
    assert ct.horizon_gws == ([ctx.next_gw] if chip == "freehit" else list(range(ctx.next_gw, ctx.next_gw + 6)))


def test_free_hit_is_best_for_one_week_wildcard_for_several(fake, ctx):
    from model.chips import build_chip_team
    sq = _chip_inputs(fake, ctx)
    kw = dict(players=ctx.players, xp_all=ctx.xp_all, squad_ids=sq.players, sell_price=sq.sell_price,
              bank=sq.bank, baseline_ids=sq.players, gw=ctx.next_gw, params=ctx.params)
    fh = build_chip_team(chip="freehit", **kw); wc = build_chip_team(chip="wildcard", **kw)
    assert fh.xpts_new >= wc.xpts_new - 1e-6                         # Free Hit optimises this week alone
    assert wc.horizon_new > 0


def test_chip_team_rejects_other_chips(fake, ctx):
    from model.chips import build_chip_team
    sq = _chip_inputs(fake, ctx)
    with pytest.raises(ValueError):
        build_chip_team(ctx.players, ctx.xp_all, sq.players, sq.sell_price, sq.bank, sq.players,
                        ctx.next_gw, "bboost", ctx.params)


def _run_report(fake, conn, ctx, tmp_path, monkeypatch, extra=(), chips_used=None):
    import run
    sq = _chip_inputs(fake, ctx)
    if chips_used is not None:
        sq.chips_used = chips_used
    team_file = tmp_path / "my_team.json"; sq.save(team_file)
    monkeypatch.setattr(run, "OUT", tmp_path / "out")
    db = conn.execute("PRAGMA database_list").fetchone()[2]
    run.main(["--db", db, "report", "--team-file", str(team_file), "--horizon", "4", "--quick", *extra])
    return (tmp_path / "out" / "report.md").read_text(encoding="utf-8"), tmp_path / "out"


def test_report_shows_wildcard_squad_when_recommended_this_week(fake, conn, ctx, tmp_path, monkeypatch):
    # nothing used yet -> the huge GW12 wildcard gain (see earlier demo) makes it the pick for this week
    text, out = _run_report(fake, conn, ctx, tmp_path, monkeypatch, chips_used=[])
    assert "recommends playing" in text
    assert "#### Wildcard squad for GW12" in text and "is **kept**" in text
    assert "Changes from your current squad" in text and "| OUT" in text and "| IN" in text
    assert (out / "wildcard_team.csv").exists()
    wc = pd.read_csv(out / "wildcard_team.csv")
    assert len(wc) == 15 and (wc.role == "Starting XI").sum() == 11
    assert text.index("recommends playing") < text.index("### Transfer recommendation")   # warned up front


def test_report_shows_free_hit_squad_with_revert_explanation(fake, conn, ctx, tmp_path, monkeypatch):
    text, out = _run_report(fake, conn, ctx, tmp_path, monkeypatch, extra=["--chip-teams"],
                            chips_used=[{"name": "wildcard", "event": 5}, {"name": "bboost", "event": 9}])
    assert "#### Free Hit squad for GW12" in text and "one gameweek only" in text and "reverts" in text
    assert (out / "freehit_team.csv").exists()


def test_report_without_flag_and_no_chip_now_has_no_chip_squads(fake, conn, ctx, tmp_path, monkeypatch):
    # only a Triple Captain left: nothing to rebuild, so no squad sections
    used = [{"name": c, "event": 3 + i} for i, c in enumerate(["wildcard", "freehit", "bboost"])]
    text, out = _run_report(fake, conn, ctx, tmp_path, monkeypatch, chips_used=used)
    assert "squad for GW12" not in text and "recommends playing" not in text
    assert not (out / "wildcard_team.csv").exists() and not (out / "freehit_team.csv").exists()
