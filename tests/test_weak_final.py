"""STOP: like `weak_final`, this is not for anyone who works on how the bot plays or adapts."""

from dataclasses import replace

import pytest

from pokerbot.opponents.weak import AVERAGE, PRACTICE
from pokerbot.opponents.weak_extreme import EXTREME
from pokerbot.opponents.weak_final import FINAL, Moody
from test_weak import check_every_choice


@pytest.mark.parametrize("name", FINAL)
def test_every_choice_is_legal_and_never_folds_for_free(name):
    check_every_choice(name, FINAL[name])


def test_the_same_name_is_the_same_person():
    for kind in FINAL.values():
        assert kind.meet("a").habits == kind.meet("a").habits != kind.meet("b").habits
        # The name also says how someone's habits move with few big blinds.
        assert kind.meet("a").name == "a"


def test_no_player_is_in_two_sets():
    everyone = [*PRACTICE.values(), *EXTREME.values(), *FINAL.values()]
    assert len({kind.habits for kind in everyone}) == len(everyone) == 25
    assert all(name == f"final-{number}" for number, name in enumerate(FINAL, 49))


def test_a_moody_player_changes_for_a_stretch_of_hands():
    calm, wild = AVERAGE, replace(AVERAGE, opens=0.9)
    bot, moods = Moody(calm, wild, every=10, lasts=3, first=4), []
    for _ in range(26):
        bot.new_hand()
        moods.append(bot.habits is wild)
    assert [number for number, mood in enumerate(moods) if mood] == [4, 5, 6, 14, 15, 16, 24, 25]


def test_moods_only_depend_on_the_number_of_hands():
    # Both sides of a deal must meet the player in the same mood.
    name = next(name for name, kind in FINAL.items() if isinstance(kind.meet("a"), Moody))
    twins, seen = [FINAL[name].meet("a") for _ in range(2)], []
    for bot in twins:
        rows = []
        for _ in range(200):
            bot.new_hand()
            rows.append(bot.habits)
        seen.append(rows)
    assert seen[0] == seen[1] and len(set(seen[0])) == 2
