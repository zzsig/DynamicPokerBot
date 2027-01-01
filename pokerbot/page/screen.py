"""What the page shows of a game, in words and numbers. play.html turns it into a table."""

import eval7

from pokerbot.game.cards import hand_value
from pokerbot.game.public import FOLD_, RAISE_, PublicState
from pokerbot.game.table import STREETS, Action, Hand, PlayerActed
from pokerbot.measuring.match import summarize
from pokerbot.page.game import BOT, YOU, Choice, Game
from pokerbot.page.saved_hands import MOST_CHIPS
from pokerbot.solving.search import SearchStrategy

NO_ARTICLE = ("two pair", "trips", "quads")
# A winner is only named after this many hands, with a rate this many margins away from zero.
CLEAR_HANDS = 100
CLEAR_MARGINS = 1.5


def page_state(game: Game) -> dict:
    """Everything the page shows. The bot's cards are only in it when you may see them."""
    hand = game.hand
    shown = hand.finished and (hand.folded is None or game.revealed)
    after = game.chips_after() if hand.finished else game.chips
    turn = None
    if not hand.finished:
        view = hand.view()
        turn = {"to_call": view.to_call, "min": view.min_raise_to, "max": view.max_raise_to}
    return {
        "hand": game.number, "step": len(hand.history), "button": hand.button,
        "cards": hand.holes[YOU], "bot_cards": hand.holes[BOT] if shown else None,
        "frames": frames(hand, game.chips), "turn": turn,
        "chips": game.chips, "chips_after": after, "over": not all(after),
        "start": game.start, "most_chips": MOST_CHIPS,
        "game": sum(game.games) + all(after), "games": game.games,
        "game_hand": game.number - game.first_hand,
        "won": hand.winnings()[YOU] if hand.finished else None,
        "folded": hand.folded,
        "made": [made_hand(hole + hand.board) for hole in hand.holes]
                if hand.finished and hand.folded is None else None,
        "choices": [describe_choice(choice, game.chips) for choice in game.choices]
                   if shown else [],
        "results": game.results, "rate": rate(game.results),
        "adjusted": game.adjusted, "adjusted_rate": rate(game.adjusted),
        "verdict": verdict(game.adjusted),
        "recent": game.recent[::-1],
        "flop_play": {"on": game.flop_play, "now": game.solver is not None,
                      "possible": isinstance(game.strategy, SearchStrategy),
                      "smallest_stack": game.bot.settings.smallest_solved},
        "read": what_it_knows(game), "habits": habit_rows(game),
    }


def what_it_knows(game: Game) -> dict:
    """What the bot believes about you, and how far it moved its play because of it."""
    model = game.bot.model
    likeliest, chance = next(iter(model.models["types"].likely().items()))
    return {"trust": model.trust, "model": model.best, "hands": model.hands,
            "type": likeliest, "type_chance": chance,
            "resets": model.resets, "smallest_stack": game.bot.settings.smallest_stack,
            "decisions": len(game.moves),
            "moved": sum(game.moves) / len(game.moves) if game.moves else 0.0}


def habit_rows(game: Game) -> list[dict]:
    """How often you fold and raise, next to most players."""
    rows = []
    for street in STREETS:
        for name in ("facing a bet", "free"):
            if (street, name) in game.habits:
                habit = game.habits[street, name]
                yours, usual = habit.yours / habit.count, habit.usual / habit.count
                rows.append({
                    "street": street, "facing": name == "facing a bet", "count": habit.count,
                    "fold": yours[FOLD_], "usual_fold": usual[FOLD_],
                    "raise": yours[RAISE_], "usual_raise": usual[RAISE_]})
    return rows


def frames(hand: Hand, chips: tuple[int, int]) -> list[dict]:
    """The table after each step of the hand, so that the page can play the steps one by one.

    `chips` is what each player had before it, which may be more than they can lose in it.
    """
    state = PublicState(hand.button, hand.stack)

    def frame(**step):
        return {"street": state.street, "board": state.board, "bets": tuple(state.bets),
                "stacks": tuple(had - paid for had, paid in zip(chips, state.paid)),
                "pot": sum(state.paid), "seat": None, "text": None, **step}

    result = [frame()]
    for event in hand.history:
        text, seat = None, None
        if isinstance(event, PlayerActed):
            seat, text = event.seat, describe_action(state, event.seat, event.action, chips)
        state.apply(event)
        result.append(frame(seat=seat, text=text))
    return result


def describe_action(state: PublicState, seat: int, action: Action, chips: tuple[int, int]) -> str:
    """An action as said at a table, such as "Bet 300". `state` is from just before it, and
    `chips` is what each player had before the hand."""
    if action.kind == "raise":
        text = f"Raise to {action.raise_to:,}" if max(state.bets) else f"Bet {action.raise_to:,}"
        all_in = action.raise_to - state.bets[seat] == state.stack - state.paid[seat]
    else:
        owed = state.to_call(seat)
        text = f"Call {owed:,}" if action.kind == "call" else action.kind.capitalize()
        all_in = action.kind == "call" and owed == state.stack - state.paid[seat]
    if not all_in:
        return text
    if chips[seat] == state.stack:
        return text + ", all in"
    if action.kind == "call":  # the other player is all in, and this one has chips left
        return text
    return text + (", puts you all in" if seat == BOT else ", puts the bot all in")


def made_hand(cards) -> str:
    """The best hand in the cards, such as "a pair" or "two pair"."""
    name = eval7.handtype(hand_value(cards)).lower()
    return name if name in NO_ARTICLE else f"a {name}"


def describe_choice(choice: Choice, chips: tuple[int, int]) -> dict:
    view = choice.view
    state = PublicState(view.button, view.stack)
    for event in view.history:
        state.apply(event)
    usually = choice.base.probabilities if choice.base else [None] * len(choice.adapted.actions)
    return {"street": view.street, "options": [
        {"text": describe_action(state, view.seat, action, chips), "usual": usual, "played": played,
         "chosen": action == choice.action}
        for action, usual, played in zip(choice.adapted.actions, usually,
                                         choice.adapted.probabilities)]}


def rate(results: list[int]) -> dict | None:
    """Your big blinds per 100 hands with its 95% range, once there are enough hands for one."""
    if len(results) < 30:
        return None
    result = summarize(results, 1)
    return {"rate": result.rate, "margin": result.margin}


def verdict(results: list[int]) -> str | None:
    """Who is ahead: "winning" or "losing" if that is clear, "ahead" or "behind" if it may still
    flip, "close" if it is open, and None before there is a rate.

    The page is read after every hand, and a 95% range is only meant for one look. Between equal
    players it left out zero at some point in 27 to 43% of simulated 500-hand matches. With the
    limits here that fell to 1 to 5% for most styles, but it was about 1 in 10 in one sample of a
    player with rare, very large results.
    """
    found = rate(results)
    if found is None:
        return None
    size = abs(found["rate"])
    if size <= found["margin"]:
        return "close"
    clear = len(results) >= CLEAR_HANDS and size > CLEAR_MARGINS * found["margin"]
    if found["rate"] > 0:
        return "winning" if clear else "ahead"
    return "losing" if clear else "behind"
