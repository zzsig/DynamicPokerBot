# Measuring the bot

bb/100 means big blinds won per 100 hands. Every result is reported, good or bad.

Two things have changed since these runs. The `strong` and `call` settings of `--thin-raises` were
removed, so repeating their runs needs commit 52d04b4. And all-ins with one or two cards to come are
now averaged over every possible board instead of 500 random ones, which moves results for the same
seed by a little, but not on average.

## Verdict

**The bot plays correctly, but it is not close to unbeatable.** The default version (`keep`) missed its
pass mark: over 100,000 hands each, it beat 7 of 12 scripted opponents, lost to 3 and was too close to
call against 2. An attacker that knows its strategy wins 309 ± 24 bb/100, about four times
what folding every hand would lose.

`keep` stays the default, because neither candidate met the rule set before round two. The rule's
limits were not all useful, though. See "What decided it" below.

The bot is usable as the starting strategy for building and testing the adaptive part. It is not a
safe strategy to fall back on, so gains there should be measured against this bot, not assumed.

## First round

These ran on commit 5840515 with seed 2026. "Rule off" is today's `--thin-raises keep`. "Rule on" is
nearly today's `call`, but left rows borrowed from similar hands or sizes alone. The rule and its
limit of 3,000 visits were chosen after seeing results against some of these same opponents.

| Opponent | Rule off | Rule on | Change on the same deals |
| --- | --- | --- | --- |
| always-all-in | +193.0 ± 7.6 | +193.0 ± 7.6 | 0 |
| random | +344.8 ± 14.4 | +334.8 ± 14.5 | -9.9 ± 4.1 |
| always-calls | +256.7 ± 9.5 | +256.7 ± 9.5 | 0 |
| calls-too-much | **-69.6 ± 8.7** | +9.7 ± 6.8 | +79.3 ± 6.4 |
| folds-too-much | +15.3 ± 3.7 | +29.1 ± 2.9 | +13.8 ± 3.2 |
| tight-aggressive | **-7.9 ± 6.6** | +5.4 ± 6.0 | +13.3 ± 5.6 |
| maniac | +161.5 ± 11.7 | +127.7 ± 12.8 | -33.8 ± 12.9 |
| the published original | +8.4 ± 6.2 | +7.5 ± 5.6 | -0.8 ± 6.9 |
| rule on against rule off | | -1.5 ± 5.6 | |

That is 100,000 hands for each scripted opponent and 200,000 for each of the last two rows. The bot
missed its pass mark, which was to beat every scripted opponent with the whole 95% range above zero.

## Plan for the second round

This section was written before any of these runs. The rule almost stops the bot from raising over bets on the turn
and river, so `strong`, a narrower version, is now a second candidate.

- **New opponents:** 100,000 hands against each of `bets-often`, `traps`, `bets-big`, `bets-small`
  and `solid`, with `keep`, `strong` and `call`, seed 2027. The bot has never played them.
- **Earlier opponents:** `strong` on the same hands as the first round, seed 2026.
- **Head to head:** 200,000 hands of `strong` against `keep`, seed 2027.
- **Attacker:** 20,000 hands on every street for all three, and from the turn for `keep` and
  `strong`, seed 2027. With bet sizes the strategy does not know, 3,000 hands for `keep` and
  `strong`. It is slow, and its range of about ± 60 can only show a large weakness. The result is a
  lower bound on what the bot can lose. Folding every hand would lose 75 bb/100.

`keep` stays the default unless a candidate meets all of these, on the same deals as `keep`:

1. Its average change over the five new opponents is above zero with 95% confidence.
2. It is not clearly worse in any test, the attacker's and the earlier opponents included. Clearly
   worse means the whole 95% range of the change is below -5 bb/100.
3. The attacker does not win over 20 bb/100 more against it, by the best estimate, on every street.

If both meet them, the one with the larger average change wins.

## Second round

These ran on commit 52d04b4. "Change" compares with `keep` on the same deals.

### New opponents (seed 2027, 100,000 hands each)

| Opponent | `keep` | `strong` | Change | `call` | Change |
| --- | --- | --- | --- | --- | --- |
| bets-often | +38.4 ± 4.8 | +30.7 ± 3.9 | -7.7 ± 4.1 | +29.1 ± 3.5 | -9.3 ± 4.3 |
| traps | **-24.2 ± 5.6** | -2.4 ± 4.9 | +21.7 ± 2.8 | +1.7 ± 4.7 | +25.9 ± 3.2 |
| bets-big | +11.1 ± 6.7 | +26.7 ± 6.7 | +15.6 ± 6.0 | +15.5 ± 6.5 | +4.4 ± 6.4 |
| bets-small | +6.8 ± 10.5 | +112.6 ± 8.3 | +105.8 ± 10.2 | +15.6 ± 6.0 | +8.8 ± 10.3 |
| solid | -2.4 ± 9.5 | +70.5 ± 8.5 | +72.9 ± 8.7 | +18.6 ± 7.3 | +21.0 ± 9.1 |
| Average change | | | +41.7 ± 3.8 | | +10.1 ± 3.8 |

Four of these five use the same simple style as the earlier opponents with other settings, so they are
only partly new.

### Earlier opponents (seed 2026, 100,000 hands each, 200,000 for the original)

| Opponent | `keep` | `strong` | Change |
| --- | --- | --- | --- |
| always-all-in | +193.0 ± 7.6 | +193.0 ± 7.6 | 0 |
| random | +344.8 ± 14.4 | +292.7 ± 14.5 | **-52.1 ± 7.9** |
| always-calls | +256.7 ± 9.5 | +256.7 ± 9.5 | 0 |
| calls-too-much | **-69.6 ± 8.7** | +20.9 ± 6.9 | +90.5 ± 6.0 |
| folds-too-much | +15.3 ± 3.7 | +35.6 ± 3.0 | +20.2 ± 3.2 |
| tight-aggressive | **-7.9 ± 6.6** | +30.3 ± 6.0 | +38.2 ± 5.9 |
| maniac | +161.5 ± 11.7 | +170.2 ± 13.0 | +8.7 ± 12.3 |
| the published original | +8.4 ± 6.2 | +31.3 ± 5.7 | +23.0 ± 6.5 |

Head to head, `strong` beat `keep` by 25.4 ± 5.6 over 200,000 hands (seed 2027).

### Attacker (seed 2027)

These are the attacker's winnings, so lower is better for the bot.

| Attack | `keep` | `strong` | Change | `call` | Change |
| --- | --- | --- | --- | --- | --- |
| On every street, 20,000 hands | 49.5 ± 20.0 | 192.6 ± 18.7 | **+143.0 ± 23.0** | 180.5 ± 16.8 | **+130.9 ± 21.8** |
| From the turn, 20,000 hands | 309.1 ± 24.1 | 280.2 ± 21.4 | -28.9 ± 20.5 | | |
| Unknown sizes, 3,000 hands | 97.2 ± 51.6 | 258.2 ± 47.9 | **+161.0 ± 59.9** | | |

### What decided it

- **`strong`** met the first condition but failed the other two. It is clearly worse against `random`
  and against two of the three attacks, and the attack on every street won 143 bb/100 more.
- **`call`** met the first condition and failed the other two on the attack on every street. The first
  version of this rule was also clearly worse against `maniac` in round one.

One caution about the rule itself: what the bot can lose is at least what the *best* attack wins. That
is the attack from the turn, where `strong` did slightly better than `keep` (280 against 309). So these
runs do not show that `keep` is safer overall. `strong` did better in most matches, but it is easier
for some attacks to read, probably because it no longer bluffs when it raises in those spots.
