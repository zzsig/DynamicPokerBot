"""Shared fixtures. Most tests need no download; the rest say in their skip reason what to run."""

import gzip
import json
from random import Random

import pytest

from pokerbot.game.cards import strength
from pokerbot.game.table import FOLD, STACK, Hand
from pokerbot.page.game import Game
from pokerbot.solving.betting import Sizes
from pokerbot.solving.search import SearchStrategy, Settings
from pokerbot.strategies import baseline
from pokerbot.strategies.stacks import AnyStack
from pokerbot.strategies.strategy import Decision, GtoStrategy, Spot

from players import make_prior

PREFLOP_GROUPS = [a + b + kind for i, a in enumerate("AKQJT98765432")
                  for b in "AKQJT98765432"[i:] for kind in ([""] if a == b else ["s", "o"])]


class StubStrategy:
    """Two strength groups and a fixed mix, standing in for the real strategy."""

    stack = STACK

    def __init__(self, strong=(0.0, 0.5, 0.5), weak=(0.5, 0.4, 0.1), gaps="nearest"):
        self.gaps = gaps
        self.mix = {True: strong, False: weak}  # chances of fold, check or call, raise

    def card_group(self, hole, board):
        return strength(tuple(hole), ()) > 0.6  # ignores the board, to stay quick

    def spot(self, view):
        pot_raise = max(view.street_bets) + view.pot + view.to_call
        actions = (FOLD, view.passive) + ((view.raise_to(pot_raise),) if view.can_raise else ())
        return Spot(view, None, (), actions)

    def decide_for(self, spot, group):
        fold, passive, bet = self.mix[group]
        if not spot.view.to_call:
            passive, fold = passive + fold, 0.0
        row = (fold, passive, bet)[:len(spot.actions)]
        return Decision(spot.actions, tuple(p / sum(row) for p in row), "exact")

    def checksums(self):
        return {"meta.json": "stub"}

    def decide(self, view):
        return self.decide_for(self.spot(view), self.card_group(view.hole, view.board))


@pytest.fixture
def stub_strategy():
    return StubStrategy()


@pytest.fixture(scope="session")
def project_code():
    data = baseline.data_dir()
    if not baseline.source_dir(data).is_dir():
        pytest.skip("needs the strategy project's code: python -m pokerbot.baseline --code-only")
    baseline.use_source(data)


@pytest.fixture(scope="session")
def full_strategy_data():
    data = baseline.data_dir()
    if not (baseline.store_dir(data) / "meta.json").exists():
        pytest.skip("needs the full strategy: python -m pokerbot.baseline")
    return data


def toy_bucket(hole, board):
    return min(49, int(50 * strength(tuple(hole), tuple(board))))


def write_model(path, rows):
    header = {"checkpoint_header": {"abstraction": baseline.SCHEMA,
                                    "table": {"stacks": [10_000, 10_000]}}}
    with gzip.open(path, "wt") as stream:
        for row in [header, *sorted(rows, key=lambda row: row[0])]:
            stream.write(json.dumps(row) + "\n")


def make_strategy_data(data, rows):
    """Write `rows` as a prepared strategy in the folder `data`."""
    store = baseline.store_dir(data)
    store.mkdir(parents=True)
    write_model(data / "model.gz", rows)
    meta = {"format": baseline.STORE_FORMAT}
    meta |= baseline.convert([data / "model.gz"], store, 1, len(rows))
    groups = {str(group): (group + 0.5) / 50 for group in range(50)}
    preflop = {name: 0.3 + 0.55 * strength(representative(name), ()) for name in PREFLOP_GROUPS}
    meta["strength"] = {"preflop": preflop, "flop": groups, "turn": groups, "river": groups}
    (store / "meta.json").write_text(json.dumps(meta))
    return data


def representative(name):
    return name[0] + "c", name[1] + ("c" if name.endswith("s") else "d")


@pytest.fixture(scope="session")
def toy(project_code, tmp_path_factory):
    """A tiny strategy in the real file format, with every kind of gap in it.

    Returns (data folder, {key: original row}, views that were used to build it).
    """
    from src.blueprint.abstraction import information_key

    # The code is found through sys.path, so the toy folder only holds the strategy.
    one_row = [["0" * 32, ["check", "min"], [0.4, 0.6], 1.0, 1]]
    first = make_strategy_data(tmp_path_factory.mktemp("first"), one_row)
    reader = GtoStrategy(first, bucket=toy_bucket)
    rng = Random(1)
    rows, views = {}, []
    for number in range(120):
        hand = Hand.deal(rng, number % 2)
        while not hand.finished:
            spot = reader.spot(hand.view())
            views.append(spot.view)
            for group in (PREFLOP_GROUPS if not hand.board else range(50)):
                observation, cards = reader._cards(spot, group)
                key = information_key(observation, spot.menu, schema=baseline.SCHEMA,
                                      equity_cards=cards)
                rows.setdefault(key, toy_row(key, [choice.name for choice in spot.menu]))
            hand.act(rng.choice([a for a in spot.actions if a.kind != "fold"]))
    rows = {key: row for key, row in rows.items() if row}
    data = make_strategy_data(tmp_path_factory.mktemp("toy"), list(rows.values()))
    return data, rows, views


def toy_row(key, names):
    """A made-up row: 30% missing, 10% never reached, 10% never learned, the rest learned."""
    rng = Random(key)
    kind = rng.random()
    if kind < 0.3:
        return None
    weights = [1.0 if kind < 0.5 else rng.random() for _ in names]
    total = 0.0 if kind < 0.4 else 5.0
    return [key, names, [w / sum(weights) for w in weights], total, 3]


# The play page

QUICK = Settings(flop=Sizes((1.0,), (), 1), turn_on_flop=Sizes((), (), 0),
                 river_on_flop=Sizes((), (), 0), turn=Sizes((1.0,), (), 1),
                 river_on_turn=Sizes((), (), 0), river=Sizes((1.0,), (), 1),
                 flop_rounds=8, turn_rounds=4, turn_cards=4, river_rounds=8)


@pytest.fixture
def hands_file(tmp_path):
    return tmp_path / "play" / "hands.jsonl"


@pytest.fixture
def game(stub_strategy, hands_file):
    return Game(AnyStack(stub_strategy), make_prior(), hands_file, Random(3))


@pytest.fixture
def solving(stub_strategy, hands_file):
    strategy = SearchStrategy(AnyStack(stub_strategy), QUICK)
    return Game(strategy, make_prior(), hands_file, Random(3))
