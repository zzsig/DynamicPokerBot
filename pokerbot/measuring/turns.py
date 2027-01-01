"""What the bot wins from weak players from the turn or flop on, with nearly all luck taken out.

`python -m pokerbot.turns` compares, against the people in `weak`:

- stored: the strategy that the bot starts from, looked up and never changed.
- adapting: `AdaptiveBot`, which looks one action ahead.
- solving: `SearchStrategy`, which solves the hand without regard to the opponent.
- solving-flop: the same from the flop on. It only differs with `--street flop`, like from-flop.
- adapting-solved: `AdaptiveBot` on top of solving, which is how the play page plays.
- both: `ExploitingBot`, which solves the turn and river against the opponent's habits.
- small-bets: the same without its bigger bets.
- from-flop: `ExploitingBot` that solves the flop in that way too. It only differs with
  `--street flop`.
- small-from-flop: the same without its bigger bets.

Each spot takes a new person, and an adapting bot that has played 0 to 300 hands against them. It
then plays on until a hand reaches the turn, or the flop with `--street flop`, with chips left to
bet. From there every player gets the same spot, with what was learned so far.

We know exactly how the person and the bot choose, so nothing is played out by chance. The program
follows the betting to its end instead, for every hand the person can have and `HOLES` of the hands
the bot can have, and adds up what is won times its chance. Four things are still drawn, in ways
that do not change the average: those hands of the bot, the cards to come, one of the person's bet
sizes each time they bet, and which of the unlikeliest lines are followed.

`--set gto` plays against near-GTO players instead, to see what the bot gives up against them for
the sake of the others. The opponent "stored" plays the strategy that the bot starts from. "solved"
plays by it as well, but solves the turn and river as `SearchStrategy` does. The bot knows its own
strategy best, so also meet strong players who play another one, with `--opponents-from FOLDER`.

Results are big blinds per 100 hands dealt, including those that end before that street. All ways to
play are alike there, so those hands add nothing to the difference.
"""

import argparse
import copy
import json
import math
import os
from dataclasses import replace
from pathlib import Path
from random import Random

import numpy as np

from pokerbot.adapting.adaptive import AdaptiveBot
from pokerbot.adapting.calibrate import load_prior, stored
from pokerbot.adapting.exploit import ExploitingBot
from pokerbot.adapting.opponent_model import OpponentModel
from pokerbot.game.boards import HOLDS, hand_values, warm_up
from pokerbot.game.cards import COMBOS, DECK
from pokerbot.game.public import record_hand
from pokerbot.game.table import BIG_BLIND, STACK, STREETS, Hand, PlayerActed
from pokerbot.measuring.match import play_hand
from pokerbot.measuring.score import SETS
from pokerbot.measuring.sessions import summary
from pokerbot.opponents.weak import KnownPerson
from pokerbot.shared.cli import (
    add_strategy_options, check_file, commit, make_strategy, open_trained, strategy_details,
    strategy_label,
)
from pokerbot.shared.parallel import run_parallel
from pokerbot.solving.search import SearchStrategy, Settings, views
from pokerbot.strategies.bot import GtoBot

PLAYERS = ("stored", "adapting", "solving", "solving-flop", "adapting-solved", "small-bets", "both",
           "from-flop", "small-from-flop")
NEAR_GTO = ("stored", "solved")
HOLES = 40  # hands of the bot in each spot
TRIES = 25  # hands dealt to find one that reaches the turn
LEAST = 0.08  # lines with a smaller chance than this, times their pot, are not all followed
# The turn card was drawn from 49 and the river from 48, but the players' own cards leave 45 and 44.
FACTORS = {3: 1.0, 4: 49 / 45, 5: 48 / 44}
RUNOUTS = 200  # pairs of cards to come that stand for all of them after an all in on the flop


def make_players(strategy, model: OpponentModel, solving: Settings = Settings()) -> dict:
    """Everything here has `decide(view)`."""
    solved = SearchStrategy(strategy, solving)
    from_flop = replace(solving, first_street="flop")

    def exploiting(settings, bigger_bets=True):
        bot = ExploitingBot(strategy, model, learning=False, solving=settings)
        bot.solver.bigger_bets = bigger_bets
        return bot

    return {"stored": strategy,
            "adapting": AdaptiveBot(strategy, model, learning=False),
            "solving": solved,
            "solving-flop": SearchStrategy(strategy, from_flop),
            "adapting-solved": AdaptiveBot(solved, model, learning=False),
            "small-bets": exploiting(solving, bigger_bets=False),
            "both": exploiting(solving),
            "from-flop": exploiting(from_flop),
            "small-from-flop": exploiting(from_flop, bigger_bets=False)}


def chance_table(view, decide, holes) -> dict:
    """For each action, its chance with each of `holes`. None is a hand that does not matter."""
    table = {}
    for i, hole in enumerate(holes):
        if hole is None:
            continue
        decision = decide(replace(view, hole=hole))
        for action, chance in zip(decision.actions, decision.probabilities):
            table.setdefault(action, np.zeros(len(holes)))[i] += chance
    return table


class KnownPlayer:
    """The chances of a player described by `known`, worked out once for hands played alike."""

    def __init__(self, known: KnownPerson):
        self.known, self._groups = known, {}

    def table(self, view, weights: np.ndarray) -> dict:
        """The chance of each action with each of `COMBOS` that has some weight."""
        if view.board not in self._groups:
            self._groups[view.board] = {}
        groups, spot = self._groups[view.board], self.known.spot(view)
        rows, places, chosen = {}, np.zeros(len(COMBOS), int), np.flatnonzero(weights)
        for i in chosen:
            if i not in groups:
                groups[i] = self.known.card_group(COMBOS[i], view.board)
            places[i] = rows.setdefault(groups[i], len(rows))
        table = {}
        for group, row in rows.items():
            decision = self.known.decide_for(spot, group)
            for action, chance in zip(decision.actions, decision.probabilities):
                table.setdefault(action, np.zeros(len(rows)))[row] += chance
        result = {}
        for action, by_row in table.items():
            result[action] = np.zeros(len(COMBOS))
            result[action][chosen] = by_row[places[chosen]]
        return result


class Spot:
    """A hand that has reached the flop or the turn, with the hands that both players can have
    there.

    The bot is in seat 0. `ours` and `theirs` say how likely it is to have each of `holes` and the
    person each of `COMBOS`, so that together they add up to 1 over all pairs without a shared card.
    """

    def __init__(self, hand: Hand, bot, known: KnownPerson, rng: Random):
        self.person = KnownPlayer(known)
        ours, theirs = self._chances_so_far(hand, bot)
        alone = sum(theirs[HOLDS[card]].sum() * HOLDS[card] for card in DECK)
        met = theirs.sum() - alone + theirs  # the chance of their hands without our two cards
        chosen = rng.choices(range(len(COMBOS)), ours * met, k=HOLES)
        self.holes = [COMBOS[i] for i in chosen]
        self.ours, self.theirs = 1 / (HOLES * met[chosen]), theirs
        self.apart = np.array([~np.any([HOLDS[card] for card in hole], axis=0)
                               for hole in self.holes], dtype=float)
        left = [card for card in DECK if card not in hand.board]
        runout = (*hand.board, *rng.sample(left, 5 - len(hand.board)))
        # The same hand with other cards to come. Nobody looks at the players' own cards in it.
        spare = [card for card in DECK if card not in runout]
        self.hand = Hand([*spare[:4], *runout], hand.button, hand.stack)
        for event in hand.history:
            if isinstance(event, PlayerActed):
                self.hand.act(event.action)
        self.name = f"{runout}{rng.random()}"
        self._showdowns = {}

    def _chances_so_far(self, hand: Hand, bot) -> tuple[np.ndarray, np.ndarray]:
        """How likely the bot and the person were to play this hand so far with each of COMBOS."""
        possible = np.ones(len(COMBOS))
        for card in hand.board:
            possible[HOLDS[card]] = 0
        ours, theirs = possible.copy(), possible.copy()
        for view, action in views(hand.button, hand.stack, tuple(hand.history)):
            if view.seat == 1:
                theirs *= self.person.table(view, theirs)[action]
            else:
                holes = [hole if weight else None for hole, weight in zip(COMBOS, ours)]
                ours *= chance_table(view, bot.decide, holes)[action]
        return ours, theirs

    def value(self, decide) -> float:
        """What the bot wins from here in chips, on average, if it plays by `decide`."""
        return self._follow(self.hand, decide, self.ours, self.theirs, ())

    def _follow(self, hand: Hand, decide, ours, theirs, path) -> float:
        view = hand.view()
        if view.seat == 0:
            held = [hole if weight else None for hole, weight in zip(self.holes, ours)]
            options = [(action, ours * chances, theirs)
                       for action, chances in chance_table(view, decide, held).items()]
        else:
            options = [(action, ours, theirs * chances)
                       for action, chances in self._one_size(
                           self.person.table(view, theirs), theirs, path).items()]
        total = 0.0
        for action, mine, their in options:
            after = copy.deepcopy(hand)
            after.act(action)
            step = (*path, (action.kind, action.raise_to))
            if after.finished:
                total += self._end(after, len(hand.board), mine, their)
                continue
            if len(after.board) > len(hand.board):
                gone = HOLDS[after.board[-1]]
                mine = mine * [after.board[-1] not in hole for hole in self.holes]
                their = np.where(gone, 0, their) * FACTORS[len(after.board)]
            size = mine @ self.apart @ their * sum(after.contributed) / sum(self.hand.contributed)
            kept = min(1.0, size / LEAST)
            # Every way to play draws the same number for the same line.
            if kept and Random(f"{self.name}-keep-{step}").random() < kept:
                # It counts for the lines left out, and is more likely to be followed further for
                # it.
                total += self._follow(after, decide, mine / kept, their, step)
        return total

    def _one_size(self, table: dict, theirs, path) -> dict:
        """One of the person's bet sizes stands for all of them, each as often as it is chosen."""
        raises = [action for action in table if action.kind == "raise"]
        shares = [table[action] @ theirs for action in raises]
        if len(raises) < 2 or not sum(shares):
            return table
        chosen = Random(f"{self.name}-size-{path}").choices(range(len(raises)), shares)[0]
        kept = {action: row for action, row in table.items() if action.kind != "raise"}
        kept[raises[chosen]] = table[raises[chosen]] * sum(shares) / shares[chosen]
        return kept

    def _end(self, hand: Hand, cards: int, ours, theirs) -> float:
        """`cards` were on the board at the last action."""
        matched = min(hand.contributed)
        if hand.folded is not None:
            return (1 if hand.folded == 1 else -1) * matched * float(ours @ self.apart @ theirs)
        return matched * float(ours @ self._showdown(cards) @ theirs)

    def _showdown(self, cards: int) -> np.ndarray:
        """The share of the matched chips that each of `holes` wins from each of `COMBOS`, averaged
        over the cards that can follow the first `cards` of the board."""
        if cards not in self._showdowns:
            board, runouts = self.hand.runout[:cards], self._runouts(cards)
            total = np.zeros((len(self.holes), len(COMBOS)))
            places = [COMBOS.index(hole) for hole in self.holes]
            for runout in runouts:
                full = (*board, *runout)
                live = ~np.any([HOLDS[card] for card in full], axis=0)
                values = np.zeros(len(COMBOS))
                values[live] = hand_values(full, np.flatnonzero(live))
                total += np.sign(values[places, None] - values) * live * live[places, None]
            factor = math.prod(FACTORS[count] for count in range(cards + 1, 6))
            self._showdowns[cards] = total * self.apart * factor / len(runouts)
        return self._showdowns[cards]

    def _runouts(self, cards: int) -> list:
        """What can follow the first `cards` of the board: on the turn every river, and on the flop
        `RUNOUTS` pairs of cards."""
        rest = [card for card in DECK if card not in self.hand.runout[:cards]]
        if cards == 3:
            draw = Random(f"{self.name}-runouts")
            return [draw.sample(rest, 2) for _ in range(RUNOUTS)]
        return [()] if cards == 5 else [(card,) for card in rest]


def play_spot(strategy, prior, person, players, hands: int, name: str,
              solving: Settings = Settings(), street: str = "turn",
              stack: int = STACK, theirs=None) -> np.ndarray:
    """Chips won from `street` on per hand dealt, by each of `players`, after 0 to `hands` hands.

    `person` is someone from `weak`, or one of `NEAR_GTO`. Those play the strategy `theirs`, which
    is the bot's own if it isn't given.
    """
    model, rng = OpponentModel(prior), Random(f"turns-{name}")
    learner = AdaptiveBot(strategy, model)
    if person in NEAR_GTO:
        theirs = theirs or strategy
        known = SearchStrategy(theirs, solving) if person == "solved" else theirs
        person = GtoBot(theirs)  # both play like this until `street` comes
    else:
        known = KnownPerson(person)
    for number in range(rng.randrange(hands + 1)):
        hand = Hand.deal(rng, number % 2)
        play_hand(hand, (learner, person), (rng, rng))
        learner.hand_over(record_hand(hand, 0))
    bots = make_players(strategy, model, solving)
    reached = hands_that_reach(street, (bots["adapting"], person), stack, rng)
    if not reached:
        return np.zeros(len(players))
    spot = Spot(rng.choice(reached), bots["adapting"], known, rng)
    return np.array([spot.value(bots[player].decide) for player in players]) * (
        len(reached) / TRIES)


def hands_that_reach(street: str, players, stack: int, rng: Random) -> list[Hand]:
    """Those of `TRIES` hands between these players where the betting gets to `street`."""
    reached = []
    for number in range(TRIES):
        hand = Hand.deal(rng, number % 2, stack)
        while not hand.finished and STREETS.index(hand.street) < STREETS.index(street):
            hand.act(players[hand.actor].act(hand.view(), rng))
        if not hand.finished:
            reached.append(hand)
    return reached


def _rate(chips: np.ndarray) -> str:
    result = summary(chips)
    return f"{result.rate:+.1f} ± {result.margin:.1f} bb/100"


def report(results: dict[str, dict[str, np.ndarray]], over) -> str:
    """`results[kind][player]` has the chips won per hand for each spot.

    The first spots of every kind make up one sample, the second ones another, and so on.
    """
    players = list(next(iter(results.values())))
    pairs = [(player, other) for other in over for player in players if player != other]

    def lines(chosen):
        average = {player: np.mean([results[kind][player] for kind in chosen], axis=0)[:, None]
                   for player in players}
        return [f"  {player}: {_rate(average[player])}" for player in players] + [
            f"  {player} over {other}: {_rate(average[player] - average[other])}"
            for player, other in pairs]

    text = []
    for kind in results:
        text += [kind, *lines([kind])]
    return "\n".join([*text, f"average of {len(results)}", *lines(list(results))])


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", choices=(*SETS, "gto"), default="practice")
    parser.add_argument("--opponents-from", type=Path, metavar="FOLDER",
                        help="another trained strategy, for the players of `--set gto`")
    parser.add_argument("--players", choices=PLAYERS, nargs="+",
                        default=("adapting-solved", "both"))
    parser.add_argument("--over", choices=PLAYERS, nargs="+", default=("adapting-solved",),
                        help="who the others are compared with")
    parser.add_argument("--spots", type=int, default=20, help="for each kind of player")
    parser.add_argument("--hands", type=int, default=300,
                        help="the most hands that the bot has learned from")
    parser.add_argument("--street", choices=("flop", "turn"), default="turn",
                        help="where the players start to play apart")
    parser.add_argument("--stack", type=int, default=STACK // BIG_BLIND, metavar="BIG_BLINDS",
                        help="in the hands that are compared. The bot always learns at 100")
    parser.add_argument("--seed", type=int, default=1)
    add_strategy_options(parser, solve=False)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--save", type=Path, metavar="FILE", help="save every spot as JSON")
    return parser


def check(parser: argparse.ArgumentParser, args) -> None:
    """Refuse options that make no sense together."""
    if args.spots < 2 or args.hands < 0:
        parser.error("needs at least 2 spots, and no negative number of hands")
    if not 1 <= args.stack <= STACK // BIG_BLIND:
        parser.error(f"--stack must be from 1 to {STACK // BIG_BLIND} big blinds")
    if not set(args.over) <= set(args.players):
        parser.error("--over must be among --players")
    if args.opponents_from and args.set != "gto":
        parser.error("--opponents-from is only for --set gto")
    if args.save:
        check_file(args.save)


def main():
    parser = make_parser()
    args = parser.parse_args()
    check(parser, args)
    strategy = make_strategy(args)
    prior = load_prior(strategy, strategy_label(args))
    theirs = stored(open_trained(args.opponents_from)) if args.opponents_from else None
    warm_up()
    kinds = NEAR_GTO if args.set == "gto" else SETS[args.set]
    jobs = [(kind, i) for i in range(args.spots) for kind in kinds]

    def job(number):
        kind, index = jobs[number]
        name = f"{args.seed}-{index}-{kind}"
        return play_spot(strategy, prior, kind if args.set == "gto" else kinds[kind].meet(name),
                         args.players, args.hands, name, street=args.street,
                         stack=args.stack * BIG_BLIND, theirs=theirs)

    played = dict(zip(jobs, run_parallel(job, len(jobs), args.workers)))
    results = {kind: {player: np.array([played[kind, i][row] for i in range(args.spots)])
                      for row, player in enumerate(args.players)} for kind in kinds}
    print(report(results, args.over))
    if args.save:
        args.save.write_text(json.dumps({
            "commit": commit(), "strategy_sha256": strategy.checksums(), "seed": args.seed,
            **strategy_details(args), "set": args.set, "hands": args.hands, "street": args.street,
            "stack": args.stack, "opponents_from": str(args.opponents_from or "own"),
            "chips_by_spot": {kind: {player: values.round(3).tolist()
                                     for player, values in rows.items()}
                              for kind, rows in results.items()}}) + "\n")
