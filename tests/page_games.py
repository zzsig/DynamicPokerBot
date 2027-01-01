"""How to play on the page in tests. The games themselves are fixtures in conftest.py."""

from random import Random

from pokerbot.page.game import Game


def as_dealt(state):
    """What does not depend on the cards of the hand that has just been dealt."""
    past = -1 if state["won"] is not None else None
    return {"results": state["results"][:past], "hand": state["hand"],
            **{part: state[part] for part in ("chips", "start", "game_hand")}}


def reopen(game):
    """What you get when you close the bot and start it again."""
    return Game(game.strategy, game.prior, game.file, Random(3))


def act(game, kind, raise_to=0):
    game.act(game.number, len(game.hand.history), kind, raise_to)


def play_on(game, rng, chances=(1, 6, 2)):
    """Finish the hand with random legal actions."""
    while not game.hand.finished:
        view = game.hand.view()
        kinds = ["fold", "passive", "raise"]
        kind = rng.choices(kinds, chances)[0]
        if kind == "raise" and view.can_raise:
            act(game, "raise", rng.randint(view.min_raise_to, view.max_raise_to))
        elif kind == "fold" and view.to_call:
            act(game, "fold")
        else:
            act(game, view.passive.kind)


def give_up(game):
    """Fold at the first bet."""
    play_on(game, Random(1), (1, 0, 0))


def play_hands(game, count):
    """Finish `count` hands. An even count leaves the button to you, so the bot cannot act first."""
    rng = Random(7)
    play_on(game, rng)
    while len(game.results) < count:
        game.next_hand(game.number)
        play_on(game, rng)


def finish_with(game, folded):
    """Play hands until one ends with a fold by `folded`, or at a showdown if it is None."""
    rng = Random(5)
    for _ in range(300):
        play_on(game, rng)
        if game.hand.folded == folded:
            return
        game.next_hand(game.number)
    raise AssertionError("no such hand came up")
