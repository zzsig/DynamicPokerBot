# Measuring the bot

bb/100 means big blinds won per 100 hands. Every result is reported, good or bad.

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

Written before any of these runs. The rule almost stops the bot from raising over bets on the turn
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
