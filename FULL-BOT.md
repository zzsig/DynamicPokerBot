# Everything switched on together

Every part of the bot was tested when it was built, mostly against the bot as it was at that time. This page
tests them together: what the whole bot wins, what each part adds to that, and what it costs in thinking time.

Zachary's limit counts as much as the winnings (2026-12-25): "I want this bot not to lose signifcantly to GTO
players." The goal stays to win from weak ones.

## The versions of the bot

Each one adds something to the one before. Names in brackets are those in `python -m pokerbot.turns`.

| | What it does |
| --- | --- |
| Stored (`stored`) | Looks everything up in its stored strategies, `stack-sizes-v2` |
| Solving (`solving`) | Works out the turn and river while playing |
| **Play page** (`adapting-solved`) | Also shifts its play to the opponent, one action ahead. This is what people play now |
| Habits (`both`) | Solves the turn and river against the opponent's own habits instead |
| **Full bot** (`from-flop`) | Does so on the flop too. This is everything we have |

Three more show what single parts are worth: `adapting` shifts without solving, `solving-flop` solves from the
flop on without any habits, and `small-from-flop` is the full bot without its bigger bets.

Below 50 big blinds the play page's bot doesn't adapt, so there it is the same as solving.

## How it is measured

1. **The whole hand, without solving.** `score` and `sessions` play full sessions of 300 hands with the stored
   strategy and with `adapting`. That takes no thinking time, so many hands are possible. For the strong
   players, what the stored strategy wins is played apart, because without learning even more hands are
   possible.
2. **From the flop on, with solving.** `python -m pokerbot.turns --street flop` gives every version the same
   hands from the flop on, after 0 to 300 hands with the opponent, and adds up all that can happen instead of
   drawing it. All versions play like `adapting` before the flop there.
3. **The total** of a version is what `adapting` wins in 1, plus what that version wins more than `adapting`
   in 2, from the same kind of opponent. For strong ones that is the one that doesn't solve, because only that
   one can play whole hands quickly. With 25 big blinds nothing adapts before the flop, so `adapting` is the
   stored strategy there.

Results are in big blinds per 100 hands (bb/100) with 95% ranges. The two ranges of a total are independent
and are added as squares.

## Who it plays

- **Eight new weak players,** `final-49` to `final-56` (pull request 33), modelled on real people. Their file
  was not opened here, and no setting was ever chosen with them.
- **The usual casual player** of `weak.py`.
- **Two new strong players.** They were trained for this test, and nothing in the bot has met them. The strong
  players of all earlier tests used mostly the bot's own bet sizes. These don't:

| In pots | Opens to | Reraises | Flop bets | Turn bets | River bets |
| --- | --- | --- | --- | --- | --- |
| The bot | 2 or 3 big blinds | 1 | 0.33, 0.75, 1.5 | 0.33, 0.75, 1.5 | 0.33, 0.75, 1.5 |
| `small` | 2.5 (2 when short) | 1.25 (1 when short) | 0.25, 0.6 | 0.4, 1 | 0.5, 1, 2 |
| `big` | 3 | 1 | 0.5, 1 | 0.67, 1.5 | 0.67, 1.25, 2.5 |

  Both can also go all in at any time. They were trained by `pokerbot.all_hands` for 100, 50 and 25 big
  blinds, as long as the bot's own strategies or longer. In `turns` each one is met twice: as "stored", and as
  "solved", which also solves the turn and river.

  Only their bet sizes are new. Their hands are sorted into the same groups as the bot's own, and the same
  trainer made them, so the bot may still see sooner that they are strong than with a complete stranger.

## Plan

Written before the first result. The bot does not change after this point: it is pull request 32 at 4bdb670.

| Run | Command | Seed |
| --- | --- | --- |
| Whole hands, eight weak | `score --set final`, 100 sessions with 100 big blinds, 60 with 50 and with 25 | 6101 |
| Whole hands, casual | `score --set casual --sessions 200`, the same stacks | 6101 |
| Whole hands, strong | The stored strategy against `small` and `big`, 300,000 deals from both sides (`level.py`), at each stack | 6103 |
| What adapting changes there | `sessions --opponent itself --opponents-from small` (and `big`) `--players baseline adapting --sessions 150 --hands 300`, with 100 and 50 big blinds | 6102 |
| From the flop on, eight weak | `turns --street flop --set final --spots 16`, and 8 with 50 and with 25 | 6111 |
| From the flop on, casual | `turns --street flop --set casual --spots 48`, and 32 with 50 and with 25 | 6112 |
| From the flop on, strong | `turns --street flop --set gto --opponents-from small` (and `big`) `--spots 40`, and 16 with 50 and with 25 | 6113 |

All of it plays the default strategies. With 100 big blinds, `turns` compares all versions of the bot. With 50
and 25 it leaves out `solving` and `small-from-flop`, because one spot takes 1 to 4 minutes of computing. The
three stacks meet the same people, so for an average over stacks they are averaged within each spot first. The
same goes for averages over players.

Before this was written, the programs were tried on practice players with 100 big blinds, and 16,000 hands of
the stored strategy were played against `small` to see how long that takes (-13 ± 15). Nothing was changed
because of them.

### Marks

"Clearly" means that the whole 95% range is on that side of zero.

**Weak players**

1. With 100 big blinds, the full bot wins clearly more than the play page's bot from the eight on average, and
   also from the casual player.
2. Its total is above zero in the best estimate against each of the eight and against the casual player, with
   100 big blinds.
3. With 50 and 25 big blinds averaged, it does not win clearly less than the play page's bot from the eight or
   from the casual player, and the best estimate over the eight is above zero.

**Strong players**

4. With 100 big blinds, the total of the full bot against each of the two is not clearly below zero, and the
   best estimate of the two on average is above -5. The same is worked out for the play page's bot, because
   that is what people play now.
5. Using habits costs little against them: the full bot over `solving-flop`, averaged over the two, is above
   -3 in the best estimate and not clearly below zero. Once for 100 big blinds, and once for 50 and 25
   averaged.
6. The full bot does not lose clearly to the play page's bot in what the two win from strong players, at 100
   big blinds.

**Misleading the bot on purpose**

7. No false habit pays clearly: what it wins later is not clearly more than what it costs to show. See below.

If mark 4, 5 or 6 is missed, the advice is to keep the full bot off the play page, whatever it wins from weak
players.

### Which parts are worth their time

These are not marks. For every part, this is reported against weak and against strong players, at every stack:

| Part | Compared |
| --- | --- |
| Solving the turn and river | solving over stored |
| Shifting one action ahead, without and with solving | adapting over stored, play page over solving |
| Using habits in the solving of the turn and river | habits over play page |
| Solving the flop in the same way | full bot over habits |
| All use of habits after the flop | full bot over `solving-flop` |
| The bigger bets | full bot over `small-from-flop` |

A part **slows the bot down for nothing** if it takes thinking time, and against the weak players at 100 big
blinds its best estimate is under +3 and it is not clearly above zero. If the first two parts together win
clearly less than the sum of each alone, they **overlap**.

### Misleading

The bot takes someone for a type of player from all that it sees, also in small pots. So the cheapest way to
mislead it may be to play badly only while the pot is small, for ever, and perfectly in the big ones. That is
what is tested:

- A false habit is shown in every decision where the pot is at most 10 big blinds after calling. In larger
  pots the misleader plays a near-GTO strategy while the bot learns, for 300 hands.
- The false habits: folding, calling or betting far too much, on all streets or only after the flop; never
  raising after the flop; playing like a `station`, a `maniac` or a `nit`; and two with **bet sizes**: betting
  big only with strong hands and small only with weak ones, or the other way round.
- **What it costs** is counted in whole sessions against the bot that adapts without solving, in hands 101 to
  300 of 100 sessions (seed 6121).
- **What it wins** is what a perfect player, who knows the bot's strategy in that spot exactly, wins more from
  it in pots of more than 10 big blinds than from a bot that met no false habit. This is worked out for one
  street at a time (flop, turn and river), with no mistakes on the others, and added up: 16 flops, 24 turns
  and 32 rivers (seed 6122). For the flop only the full bot is worked out, because this way of measuring
  doesn't fit the stored strategy's bets there.

That favours the misleader: nobody knows the bot that well, the perfect play in big pots would show the bot
something too, and against the full bot the false habits cost more than against the one that doesn't solve.

It is repeated for someone who plays like a whole weak practice player for 300 hands and then plays near-GTO,
as in `EXPLOITING.md`, to see whether the improved read of pull request 30 unlearns as fast as the one before.

## Changes to the plan before the strong runs

Written on 26 December 2026 at 04:29 UTC, after the reviewer's remarks. Only the first whole hands had been
started, and none of their results had been looked at.

1. **More strong spots.** With 100 big blinds there are 96 spots instead of 40 for each of "stored" and
   "solved" and each strong player, without `both` and `small-from-flop`. Those two are only played on the
   first 40 spots.
2. **Are `small` and `big` strong?** Each counts as strong if, with 100 big blinds, (a) the stored strategy
   wins at most 10 bb/100 from it in the best estimate, which is what it wins from the default strategy before
   it, and (b) a perfect opponent wins at most 1.5 times as much from it as from the bot's stored strategy,
   from the turn on (`pokerbot.exact --worst-case turn`). One that fails is trained three times as long, once.
   If it fails again, the marks for strong players are judged with the other one and `100bb-v1`, the
   long-trained strategy of the test in `EXPLOITING.md`.
3. **What counts in the marks.** Marks 5 and 6 are about the average of all four: "stored" and "solved" of
   `small` and of `big`. The four are averaged within each spot first. The total in mark 4 has three parts for
   strong players, so three ranges: the stored strategy in whole hands, what adapting changes there, and
   `turns`. The lower end of every range is reported, and a pass doesn't mean that nothing is lost.
4. **Totals with 50 and 25 big blinds** are for an opponent the bot has met before with 100, because `turns`
   always learns there. In `score` and `sessions` with 50 it learns with 50.
5. **Misleading.** One street at a time, added up, is an estimate and not an upper limit, because a plan over
   several streets could win more. Mark 7 becomes: for every false habit, what it wins less what it costs is
   at or below zero in the best estimate, and not clearly above it. A habit that misses this is measured once
   more with a new seed and twice as many spots, and then only the repeat counts.
6. **Thinking time** is measured on this cloud machine with nothing else running (four cores at 2.3 GHz). The
   play page's bot, habits and the full bot each play 60 hands against the same casual players after learning
   from 100 quick hands, and every decision is timed. For a Mac, GitHub's test job times the solving and the
   full bot's decisions on an M1.

## The first result, and what changes because of it

Written on 26 December 2026 at 06:15 UTC. Up to then only `small` and `big` had been played, with 100 big
blinds.

**Both are strong.** A perfect opponent from the turn on wins 83 ± 4 from `small`, 77 ± 4 from `big` and
86 ± 4 bb/100 from the bot's own strategy. The stored strategy wins +1.0 ± 2.5 from `small`, and +1.6 ± 6.5
from `big` in the sessions.

**Adapting loses to them.** This is main's read, the one that people play against today (150 sessions of 300
hands for each, seed 6102; 24 spots for "stored" and for "solved", seed 6113):

| Adapting over not adapting, bb/100 | `small` | `big` |
| --- | --- | --- |
| Whole hands, without solving | -4.3 ± 2.6 | **-20.2 ± 5.0** |
| From the flop on, play page over solving the turn and river | | -7.9 ± 6.2 |
| From the flop on, full bot over solving from the flop without habits | | -9.4 ± 7.5 |

The bot sees rightly that both are strong. But then the habit model takes over, because it predicts any strong
player with another strategy better than the bot's starting expectations do. When no other model may take over,
adapting costs 1.0 ± 2.7 instead of 18.5 ± 9.8 against `big` (the same 40 sessions).

Solving wins part of it back. In total the play page's bot wins -6.4 ± 11.7 from `big` as "stored" and the full
bot +1.0 ± 13.0, where only solving, without adapting, would win about +4 and +7. So adapting makes both worse
against strong players, which is what the limit is about. The fault is being fixed in pull request 35. The rest
of the plan is played by the fixed bot, with these changes:

1. **The bot under test** is this branch joined with pull request 35, as it is when its own tests have passed.
   Added at 08:50 UTC, before any run of the fixed bot against a stranger: that is e1a8ab2, joined as baaf671.
2. **Two other strong strangers.** The fix was found with `small` and `big`, so they are practice now. In their
   place come `third` and `fourth`. They have other bet sizes than the bot, `small` and `big`, and also **other
   groups of hands**: 80 on each flop instead of 100, 267 on the turn instead of 7,818 and 650 on the river
   instead of 1,950. Their bet sizes are only written down here after the runs, so that nobody can prepare the
   bot for them. The betting trees with 100 big blinds have the SHA-256 sums `d4b7cef924e2` and `88cb06a96881`.
   They have to pass the same check of their strength. They do (added at 08:50 UTC): the stored strategy wins
   8.0 ± 2.6 from `third` and 7.5 ± 2.5 from `fourth`, and a perfect opponent from the turn on wins 103 ± 6 and
   87 ± 5, against 86 ± 4 from the bot's own.
3. **The marks stay the same,** with `third` and `fourth` in the place of `small` and `big`. The seeds for them
   are 6202 (sessions), 6203 (level) and 6213 (from the flop on).
4. **The new weak players and the casual player** have not been played yet, by any version. They were held
   back, because each final player can only be used once. Their part of the plan stays as it is.
5. **What doesn't adapt is played first:** the stored strategy and the two that only solve, against `third`,
   `fourth` and the casual player. Pull request 35 doesn't touch those, and the hands are the same.

**Thinking time**, measured before the fix: 60 hands with 100 big blinds against casual players on
the idle cloud machine, in seconds.

| | Flop, middle / longest | Turn, middle / longest | River, longest | A whole hand on average |
| --- | --- | --- | --- | --- |
| Play page | 0.0 / 0.0 | 1.9 / 4.0 | 0.2 | 0.8 |
| Habits | 0.0 / 0.0 | 5.1 / 11.5 | 0.4 | 2.2 |
| Full bot | 3.6 / 4.1 | 4.6 / 11.7 | 0.3 | 3.7 |
| Solving from the flop on, no habits | 1.7 / 2.5 | 1.6 / 3.8 | 0.2 | 1.7 |

On GitHub's Apple M1 the full bot takes 2.1 to 5.8 seconds on the flop and 3.8 to 7.4 on the turn.
