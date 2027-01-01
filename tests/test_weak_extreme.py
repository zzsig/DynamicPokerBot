import math
from dataclasses import fields

import pytest

from pokerbot.opponents.weak import AVERAGE, PRACTICE, SHARE
from pokerbot.opponents.weak_extreme import EXTREME
from test_weak import check_every_choice


@pytest.mark.parametrize("name", EXTREME)
def test_every_choice_is_legal_and_never_folds_for_free(name):
    check_every_choice(name, EXTREME[name])


def test_the_same_name_is_the_same_person():
    for kind in EXTREME.values():
        assert kind.meet("a").habits == kind.meet("a").habits != kind.meet("b").habits


def test_the_names():
    assert list(EXTREME) == [f"extreme-{number}" for number in range(1, 9)]


def test_they_are_unusual_in_many_ways_at_once():
    shares = [entry.name for entry in fields(AVERAGE) if entry.metadata["varies"] == SHARE]

    def unusual(kind):
        """How many of the kind's habits are clearly not the average person's, in log odds."""
        pairs = [(getattr(kind.habits, name), getattr(AVERAGE, name)) for name in shares]
        return sum(abs(math.log(one / (1 - one)) - math.log(other / (1 - other))) > 0.4
                   for one, other in pairs)

    assert all(unusual(kind) >= 10 for kind in EXTREME.values())
    # The maniac bets and raises with almost anything, which shows in many habits too.
    assert all(unusual(kind) < 8 for name, kind in PRACTICE.items() if name != "maniac")
