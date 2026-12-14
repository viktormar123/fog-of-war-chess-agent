# Crimson Fog: a search-based Fog of War chess agent

Team members: Viktor, Yanyu, Terry, Esther, Kyle

## 1. Introduction

Fog of War is a variant of chess where each player can only see the squares that their pieces can legally move to in the next move. All other squares are hidden. In addition, there is no check rule, so a big risk is for a player to leave their king under attack, with the game ending when one side captures the other's king.

We introduce Crimson Fog, which is our bot to tackle this difficult version of chess. It keeps a weighted set of guesses about what the hidden board looks like at every move. Crimson Fog builds a small imperfect-information game out of those guesses and solves it, following the design of Obscuro (Zhang and Sandholm, 2026). On December 7 at 13:08, the leaderboard snapshot we use throughout this report, our final version v8 was 10th with a rating of 1915, after 213 wins, 10 draws and 123 losses in its 346 games. Our peak was 4th place at a rating of 2085, with v3 on October 26. Section 5 uses a different cutoff: all 9,715 of our arena games up to December 1.

The rest of the report is organised as follows. Section 2 describes how the bot works and measures how much the hidden information is worth. Section 3 connects the design to the course. Section 4 covers what we tried, including ablations of the search. Section 5 explains why gains in our own tests rarely carried over to the arena, and Section 6 is a case study of two king-safety fixes.

## 2. How Crimson Fog works

This section describes v7. Our final version v8 (Section 4.3) changed only the network in the opponent-move prior: a transformer scores the 64 most heavily weighted boards and smaller distilled networks score the rest.

Crimson Fog uses a two-stage process before making every move. First, it updates its belief of what the board looks like. This belief is a set of up to 100,000 complete, clear boards. Each board within this sample is consistent with everything that the bot has seen so far and is given a weight. Whenever the opponent makes a move the bot cannot see, every board branches into all the moves that the opponent could have made, and an opponent-move prior decides how much weight to give to each branch. Most of this prior comes from a small neural network that was trained by behaviour cloning on public arena games of teams rated 1800 and above. For the most heavily weighted boards, it is mixed 70/30 with a softmax over Stockfish's evaluations. On top of this, a set of multipliers fitted to the data raises the probability of move types that the network tends to under-predict, most of which are checks from squares we cannot see. These hidden checks are especially deadly, since we have no room for error. A second learned model adjusts where the bot thinks the enemy king and queen are likely to be. Before the search, we raise the belief weights to the power 1.13, which sharpens them a little compared with the raw belief (v1 to v3 used 1.5, which sharpened them more).

To pick its move, the bot draws 128 boards from its belief set and builds a two-player game over them. Boards that look the same from our side are grouped into one information set, which means our strategy is not allowed to depend on which of them is the true board. This is also how the opponent's information is tracked. Predictive CFR+ then solves this game for both players within the time the bot has for the move. At the edges of the search tree, positions are scored by Stockfish 19 at depth 2, blended 75/25 with a learned evaluation built from Fog of War features.

One way our design differs from Obscuro is in how the root boards are weighted. While Obscuro gives them all the same weight, Crimson Fog weights its boards based on the bot's belief weight. Section 4.2 shows that this choice matters a great deal.

### 2.1 How much is the hidden information worth?

Before building the CFR+ search, we measured how much the hidden information is worth. We gave diagnostic copies of our then-best determinized bot parts of the true board, which no real agent may see, and played them against the unchanged bot (Figure 1). With the full board, the copy scored 99% over 100 games. Knowing only the 3x3 zone around the enemy king, or around the enemy queen, was worth 75.5% (100 games each). Both zones together gave 90% (50 games). The exact square of the enemy king alone gave only 56.5% (100 games).

We took two lessons from this. First, almost all of the game's difficulty is the hidden information, because a bot that sees the board wins almost every game. Second, rough knowledge of where the two most dangerous enemy pieces are is worth more than exact knowledge of one of them. This fits with the learned king and queen correction described above, which scored 61% over 50 games when we added it (Figure 2).

![](figures/fig_oracle.png)

*Figure 1. Score of oracle copies of the bot (shown part of the true board) against the same bot without the oracle. These were diagnostic agents only and were never submitted. Bars are 95% normal-approximation intervals.*

## 3. Course connection

The search follows the lectures on games where a player does not see the whole board (L7 and L8). Each move, the bot draws 128 boards from its belief and treats them as one small game. Boards that look the same from our side count as one situation, so the move we play cannot depend on which of those boards is the true one. The bot also remembers every observation it has made. The weighted sample of boards stands in for that situation.

CFR+ is the method that picks the move in this small game (Zinkevich et al., 2007; Tammelin, 2014). At each situation it keeps a tally of how much it regrets not having tried each move, and it updates the tally with the value of reaching that situation and playing the move. The regret of the whole solve is at most the sum of the positive parts of these tallies (L8, Thm L8.2). We use the RM+ form of the tally. It has the same bound as ordinary regret matching, and it is the form that works better in practice (L5). A predictive variant (Farina et al., 2021) also uses the direction from the previous pass through the tree. The supplementary notes S4 discuss the same idea.

In a two-player zero-sum game, the average of the strategies produced during CFR converges to an equilibrium, and an equilibrium strategy holds its value against any opponent (L8, §L8.1.3; L3, Thm L3.2). Our bot does not inherit that guarantee. It solves a sample of boards, and it scores positions at the edge of the search with Stockfish instead of playing the rest of the game. There is no bound on how much a dedicated opponent could exploit the full strategy.

Obscuro has a gadget that tries to keep this safety while solving a subgame (Brown and Sandholm, 2017). We tried it three times. It scored 54%, 49% and 44% over 50 games, so we left it out. We also tried letting the opponent model choose the opponent's moves inside the tree. The solve then prepares for one assumed opponent (L4, §L4.2.1). That version scored 17% over 35 games when the model's weight was 0.5, and 46% when its weight was 0.1. In the bot we shipped, the model only sets the weights on the hidden boards. The tree search does not call it.

## 4. A short history and what we tried

All scores count a win as 1, a draw as 1/2 and a loss as 0, which is standard in chess competitions. Numbers in brackets throughout the report are 95% confidence intervals.

### 4.1 Before the arena

The earlier prototypes of Crimson Fog, originally written in Python, kept a random sample of boards that was consistent with what it had seen up to that position, looked one opponent reply ahead, and scored 82.5% against the course's baseline model. We also tried exact particle weighting, small policy networks trained with PPO, distillation and game-theoretic root solves, but none of them beat this simple version. That PPO is the early Python prototype. It is separate from the PPO search prior in Section 4.5. Profiling showed that the exact filter spent 82.6% of its time in observation and rules code, so we rewrote the engine in C++.

The C++ engine started out with determinized search, which means sampling boards, searching each one as if it were the true board, and then combining the results. It beat the Python agent in 92.5 to 100% of games, so this became our frontrunner. Searching the top moves more deeply scored 64.2% over 200 games, and adding Stockfish evaluations on each sampled board then gave the largest single step, 71.8% over 200 games against the deeper version. One limitation of determinized search is that it assumes the bot will later find out the true board, so it tends to undervalue moves that hedge or gather information. The CFR+ subgame solve does not make that assumption, and its first full configuration scored 67% over 100 games against the determinized champion. Calibrated leaves, the learned evaluation, the king and queen correction and the temperature raised that to 81% over 100 games. We added depth-2 Stockfish, and this became our first released version on the arena (v1).

### 4.2 Which parts of the search mattered

Figure 2 collects the head-to-head tests behind the final search design. Three results stand out. First, replacing determinized search with the CFR+ subgame solve won 66% of 50 games against our best determinized bot, and the first full CFR+ configuration won 67% of 100. Second, weighting the 128 root boards by our belief, instead of uniformly as Obscuro does, is the largest single effect we measured: with uniform weights the bot scored only 22% (8 wins, 3 draws and 33 losses; [0.10, 0.33]). Third, several other parts of Obscuro, and more general search methods, did not help our version. The safe-resolve gadget scored 54%, 49% and 44% in three 50-game tests. With 256 root boards instead of 128, the bot scored 48% against the determinized bot, where the 128-board version had scored 66%. POMCP and ISMCTS root searches scored 12% and 22%, and twice the think time scored 42.5% over 100 games, so extra compute did not help.

These are local results against our own bots, and Section 5 shows that small local gains often did not carry over to the arena. A score of 0.22 against a coin-flip 0.50 is a much larger gap than the 3 to 5 point effects in that section, so it is less likely to be noise.

![](figures/fig_ablations.png)

*Figure 2. Score of each variant against its reference over 35 to 100 local games. Blue: kept in the arena bot. Orange: tested and dropped. Bars are 95% normal-approximation intervals, which are slightly conservative when there are draws. Labels: c10 is our best determinized bot (1,024 sampled boards); cfr_d1 is the first CFR+ subgame solve, and the CFR pick is the first CFR+ configuration we kept; lb2 is the king and queen belief correction; P3 is the CFR+ bot with calibrated leaves, the learned evaluation, lb2 and belief temperature 1.5; P4 is P3 with depth-2 Stockfish leaves, which became v1.*

### 4.3 Arena versions

Table 1. The arena effect of each version step, measured only on the opponent submissions that both versions played. The score change is in points per 100 games, stratified by opponent submission and colour. The v6 row is based on only 20 games.

| Step | Change | Matched games | Score change | 95% interval |
| --- | --- | --- | --- | --- |
| v1 → v2 | Unseen checks weighted 2.53x; repetition fix | 492 | -3.5 | [-11.1, +4.2] |
| v2 → v3 | Unseen-check factor by opponent move number | 1,020 | +5.0 | [-1.6, +11.5] |
| v3 → v4 | Belief temperature 1.5 to 1.13 | 3,984 | -1.5 | [-5.0, +2.0] |
| v4 → v6 | Opponent prior refit to November data | 20 | -1.7 | [-24.6, +21.2] |
| v4 → v7 | v6 with the refit off before move 10 | 4,145 | +4.4 | [+0.7, +8.0] |
| v7 → v8 | Transformer opponent model (games to December 11) | 1,346 | +2.4 | [-3.7, +8.4] |

Only the v4 → v7 step excludes zero. Version 5 is the separate search line in Section 4.5, uploaded on November 12. Those local matches are not in the main experiment log. On the arena, v5 scored 0.53 over 66 games, which is -10.9 points per 100 games versus the live v4 agent (belief temperature 1.13) [-22.7, +0.9]. Over the 11 opponent submissions that both v1 and v7 played, v7 scored 3.8 points higher, but with an interval of [-4.2, +11.8] this difference is not significant.

v2 and v3 were aimed at the most common way we lost early on. v1 failed to answer 37 of 106 checks from unseen pieces (34.9%), compared with only 6.8% for Greek Gift, the top team. Part of the reason was that our opponent model predicted these checks about 2.3 times less often than they happened. On the arena, v3 reduced losses to unanswered checks, from 16 in v2's 218 games to 6 in 360 (p = 0.0007). At the same time, our king walked onto squares attacked by an unseen piece more often, going from 3 in 604 quiet king moves under v1 and v2 to 12 in 455 under v3 at moves 21 to 45 (p = 0.004). Despite this, the overall score did not change.

From v1 on, the bot pulls the value of a move that repeats a position toward a draw, more strongly each time the position recurs, so it avoids repetition when it is ahead and accepts it when it is behind. The repetition fix in v2 came from two early arena draws by threefold repetition, one of them against HYPOTHERMIA in a position we were winning: Stockfish (depth 12) on the full board, which the bot itself cannot see, gave us a win probability of about 0.87. When the chosen move repeats a position, the bot now considers every move whose value is within 0.05 of it, not only the moves its search was already playing.

In v6, we used a regularized fit over about 25 features to find eight kinds of move that the opponent model mispredicted, and a correction we call Q2rT combined these with quadratic terms in the model's and Stockfish's log-probabilities. Q2rT improved the held-out log-likelihood of top teams' moves by 59.5 thousandths of a nat per move, compared with 3.6 for the best hand-picked corrections. On 150 fresh arena positions, however, it did not pick better moves than the live bot.

v7 uses the same Q2rT correction, but only from the opponent's 10th move onward. When we went through all 9,715 of our arena games up to December 1, we compared v4 and v7 on the 34 opponent submissions that both of them had played, which came to 4,145 games. v7 scored about 37 Elo higher than v4. Most of this came from teams rated between 1700 and 2000, where v7 scored 7.2 points higher. Against teams rated 2000 and above, only 50 of v7's games were against opponent submissions that v4 had also played, so there is insufficient data to determine whether v7 is better or worse there.

After some of the other teams' presentations, our final version v8 replaced the opponent model with an 8-layer transformer on the 64 most likely boards and smaller distilled models on the rest. It predicted held-out arena moves better (+0.31 nats per move) and ranked the true board among the top 64 more often (+3.9 points), but it scored only 0.511 [0.46, 0.56] against v7 over 400 local games. Our arena rating rose after the upload, from about 1840 to 1915 and 10th place on December 7, but was back to about 1830 by December 11. On the 32 opponent submissions that both v7 and v8 played (1,346 games up to December 11), v8 scored 2.4 points higher, with an interval of [-3.7, +8.4] (Table 1), so we cannot tell it apart from v7.

### 4.4 Failed attempts

Hand-written safety terms lost 3 to 23 points, and our attempts to give the bot extra time, nodes or particles did not make any measurable difference. Four other kinds of change looked initially promising in our early tests, but later turned out to be unsuccessful:

- Tuning the search settings with a Gaussian process found settings that looked like they were the best but then did worse on fresh games, for example dropping from 60% over 40 games to 45% over 100 games.
- A penalty for moving onto squares that an unseen piece might be covering fixed 68 of 100 losing decisions offline, but it only scored 49.5% over 100 games.
- Retrained opponent models were able to predict moves more accurately, but then they scored 0.42 and 0.41 over 50 games, below the baseline.
- A rule that selected a move based on its worst case over the sampled boards fixed 35 losing decisions and broke 7 while we tested it offline, but in 50 local games against v7 it scored only 21 out of 50.

### 4.5 A separate line: hidden-attack checks and a learned prior

The versions in Table 1 were tuned by playing copies of our own bot. Those games rarely attack from a square the search cannot see. Terry ran a second line of agents and tested them against Viktor's agent, which does make such attacks. The reference, Terry's original agent, runs two search workers and spends the time that saves on later moves. Against Viktor's agent it scored 0.48 over 50 games (24 wins, 26 losses).

The variants in this line, which we called Hippo, keep that two-worker search and change one piece of it at a time: an extra check for a hidden attack, a different sample of hidden boards, or a different way to spend the clock. Scores below use the same convention as the rest of the report: a draw is half a win. A star means the recorded games include an engine fault, so the score is not a clean measurement.

| Variant | Why we tried it | Result against Viktor's agent |
| --- | --- | --- |
| Two search workers (the reference) | Spend time saved by a second worker on later moves | 0.48 over 50 (24-0-26) |
| Opening only | Play five fast setup moves, then the reference search | 0.49 over 100 (49-0-51) |
| Memory of observations | Track histories the opponent might have seen | 0.36 over 50 (18-0-32) |
| Diverse hidden positions | Keep the sample from collapsing onto one enemy placement, including king threats | 0.42 over 50 (21-0-29)* |
| Learned nonlinear evaluation | Score positions with a learned nonlinear value instead of the linear blend | 0.40 over 50 (20-0-30) |
| One reused worker | Reuse a worker and stabilize how the evaluations are blended | 0.44 over 50 (22-0-28) |
| Colour priorities | More initiative as White, earlier defence as Black | 0.42 over 50 (21-0-29) |
| One legal-move set | Use the same legal moves in the search and in the final choice, as the course rules require | 0.22 over 50 (11-0-39) |

Shorter screens, 8 to 30 games, did not beat the reference either: a fast shelter with hidden-attack and exchange checks scored 0.25 over 8; adding a one-move ambush check scored 0.50 over 8; keeping rare king threats in the sample scored 0.57 over 30*; rejecting moves with immediate king risk scored 0.50 over 12; searching deeper on a danger signal scored 0.33 over 12; allowing a critical move more than ten seconds scored 0.25 over 12. No 50-game candidate reached 0.65.

Terry also trained a policy with proximal policy optimization (PPO) to guide this search. This PPO is not the Python PPO in Section 4.1. Here the policy sees only our own observations. It is trained against a pool of opponents and then used as a prior inside the existing search, so a policy that wins on its own need not make the search stronger. On its training pool, one run won 435 of 512 games (0.85) and a memory run won 205 of 256 (0.80). The pools differ across runs, so those two rates cannot be compared with each other or with Viktor's agent. Against Viktor's agent, the first stage scored 0.44 over 50 (22-0-28). Continuing training scored 0.38 over 50 (19-0-31, 2 faults), then 0.43 over 50 (21-1-28, 2 faults), 0.36 over 50 (18-0-32, 3 faults) and 0.31 over 50 (15-1-34, 1 fault). Applying a trained policy deeper in the search scored 0.40 over 50 (20-0-30, 3 faults). After 32,768 further training games the score was again 0.40 over 50 (20-0-30, 9 faults). A further memory policy, which keeps a decaying record of pieces already seen, scored 0.25 over a clean 50 games (12-1-37). None of these beat the two-worker reference.

We uploaded this line as arena v5 on November 12. It scored 0.53 over 66 games, -10.9 points per 100 games versus the live v4 agent (belief temperature 1.13) [-22.7, +0.9].

## 5. Why our attempts failed to work on the arena

From v1 to v7, a Bradley-Terry fit gives +131 Elo locally (SE 46). The opponent-adjusted arena estimate for the same versions is +17 Elo (SE 31). That arena interval includes zero, so the local gain is not a measured arena gain (Figure 3). Noise is the first reason. When identical copies of the bot played repeated 50-game matches against each other, the score ranged from 35% to 58%. In 33 cases a 50-game screen was followed by a fresh confirmation run. The screens averaged 0.586 and the confirmations averaged 0.510, and the screen score did not predict the confirmation score (slope -0.05). We then simulated the rule we actually used to adopt a change. It starts with a 50-game screen and can stop early. It then keeps a change that scores at least 0.55 over 100 fresh games. If those 100 games score between 0.50 and 0.55, it plays 100 more and keeps the change when the combined 200 reach 0.525. A candidate whose true score is 0.50, which is no improvement, is still adopted 9.7% of the time. Under the empirical-Bayes prior fitted to those 33 pairs (mean true score 0.504, standard deviation 0.024), 15.3% of candidates are adopted, and 13.2% of the adopted candidates have a true score below 0.50. A gain of 3 points, a true score of 0.53 rather than 0.50, needs about 1,000 games in one local arm: a sequential test of 0.50 against 0.53 uses 1,031 games on average when the truth is 0.53. On the arena, at about 180 games a day, 80% power for that same 3-point gain needs about 2,450 games in which both versions meet the same opponents, which takes 15 to 27 days.

![](figures/fig_local_vs_arena.png)

*Figure 3. Elo relative to v1 for each version, measured in local self-play (Bradley-Terry over our version matches) and on the arena (a logistic model with one effect per opponent submission, over 9,715 games to December 1). Bars are 95% intervals.*

Self-play was the second problem. Our versions all share the same blind spots, so a change could beat our own earlier version without helping against anyone else. When we regressed the arena gain of each version on its local gain, the slope was 0.21 [-0.27, 0.75], which rules out the slope of 1 that full transfer would mean. The one step that did carry over to the arena was v4 → v7 (Table 1), which may be because Q2rT was fitted to the moves of real opponents rather than to games against our own bot. Raw arena scores stayed between 0.61 and 0.65 across versions, and between 0.35 and 0.38 against the four teams ranked above us. Arena opponents also punished mistakes that our own copies were rarely able to take advantage of. About 90% of arena losses (267 of the 297 we analyzed) were decided by a piece on a square we could not see, and in its first 14 arena games v1 left a piece hanging to a hidden attacker in 1.86% of decisions, compared with 1.07% locally.

The third problem we identify was that offline measures may have misled us. Of 28 changes, 25 improved their offline measure, but only 3 had a game score clearly above 0.5. This concern was most relevant for tests that were built from positions we had lost. Running the same search again with a different random seed changed the chosen move 34 to 44% of the time, so positions picked because we lost them could partly just be unlucky draws. On one such subset, placebo rules that switched moves blindly scored +0.197 and +0.252, which was higher than the rule we were testing (+0.187).

## 6. A case study: two king-safety fixes

We tested two additional loss patterns that had not yet been verified on v7. For each one, we replayed positions from v7's 773 arena games and let the bot decide again with our updated change switched on. A move scores 0 if it leaves our king capturable, and otherwise it gets Stockfish's depth-10 win probability, which we call the move's value. The intervals come from 2,000 bootstrap resamples of games.

### 6.1 Opening queen trap

Losing early to a check from an unseen queen caused v7 to lose 11 of its 773 games (1.4%). Six of these came from the same trap: in the first few moves, an unseen queen gives check from a4 or b5 (against our king on e8) or from a5 (against our king on e1), and the bot fails to respond. To counter this, we raise the factor on unseen checks by any piece during the opponent's first 10 moves from 2.467, which is the value fitted to data, to 25, so the bot overestimates these checks on purpose.

| Factor | King left capturable on v7 (6 trap positions, 4 runs each) |
| --- | --- |
| 2.467 (live) | 20 of 24 |
| 25 | 0 of 24 |
| 60 | 0 of 24 |

On 60 ordinary positions from the bot's first 10 moves, the factor of 25 changed the value by -0.0015 [-0.0056, +0.0030] and did not lose any kings.

The factor 25 was chosen by trial on these same six positions, so the table above could overstate what it does in new games. This is the same selection problem described in Section 5. To check it, on December 3 we repeated the test on v7's 647 most recent arena games (played between November 29 and December 3, after the factor was chosen), with the same re-decision setup. We took every decision in our first 10 moves where our king was really in check from a piece we could not see (58 positions, 4 runs each), and a random sample of 140 ordinary decisions from our first 10 moves with no such check (2 runs each). Intervals come from 2,000 bootstrap resamples of games.

Table 2. Held-out test of the factor 25 on v7, using positions that were not used to choose it.

| Positions | Number | King left capturable, 2.467 (live) | King left capturable, 25 |
| --- | --- | --- | --- |
| All unseen checks in our first 10 moves | 58 | 54 of 232 (23% [14%, 35%]) | 14 of 232 (6% [1%, 13%]) |
| Checks from a4, a5, b4 or b5 (the trap pattern) | 43 | 29 of 172 (17% [7%, 28%]) | 0 of 172 |
| Checks along the e-file | 12 | 25 of 48 (52% [27%, 77%]) | 14 of 48 (29% [6%, 54%]) |
| Positions where v7 really lost its king on the arena | 10 | 39 of 40 | 11 of 40 |

On the 140 ordinary positions, the factor of 25 changed the value by -0.0017 [-0.0055, +0.0020] and lost no kings with either setting. It chose a different move in 67 of the 280 paired runs.

The fix therefore holds up on new positions for the pattern it was tuned on: no king was lost to a check from a4, a5, b4 or b5. It only partly helps against a different line, a queen check along the e-file (for example ...Qb6, ...cxd4 and then ...Qe6+), which Farsight used to beat v7 twice on December 1 and 2. The test covers only our first 10 moves and single decisions, not whole games.

We did not include the factor of 25 in our final submission, v8 (Section 4.3). The held-out results above were ready on December 3, but we decided not to add the factor to v8 because it had not been tested with v8's new opponent model. The arena then tested the trap for us. From December 8, several teams began opening with an early check from a queen we could not see, for example 1.d4 e6 2.c3 d5 3.Qa4+ against us as Black. In the 160 arena games v8 played on December 6 and 7, it lost no game in 20 plies or fewer. In the next 140 games it lost 10 such games, and 6 of them were exactly this check from a4 or a5, each over within 8 plies. Our rating fell from 1915 and 10th place on December 7 (13:08) to 1834 and 17th place on December 8 (16:07).

These are the same kind of positions where the factor of 25 stopped every king loss in both tables above, including the 43 held-out positions in Table 2, so we expect it would have saved most of these games. Both tests were run on v7, not on v8, and we did not re-test the factor on the new December 8 positions, so for v8 this remains an expectation rather than a result.

### 6.2 Endgame king safety

In endgames the bot sometimes plays a move it rates highly even though some of its sampled boards show its king capturable afterwards. In the endgame, the environment is also more open, leaving the king more vulnerable. We added an optional rule that applies when at least half of the belief set is in an endgame scenario. The rule subtracts k times each move's estimated risk (the share of the belief's boards on which the move leaves the king capturable) from the move's value, and it switches to a lower-risk move if that move then scores higher. On 26 endgame positions where v7 lost its king from a position with a win probability of at least 0.35, the rule looked relatively strong. Over four runs of each position, the live bot left its king capturable 65 times. With k = 1 on all moves, the rule saved 33 of those, did not lose any, and improved the value per decision by +0.195 [+0.106, +0.294].

Because of the issue with loss-selected tests described in Section 5, we also re-decided every endgame move from v7's games, which came to 10,508 decisions from 441 games.

Table 3. The rule applied to every endgame decision. The value change is summed for each game and then averaged over all 773 games, with games that had no endgame decisions counted as zero.

| Setting | Moves changed | Kings saved | Kings lost | Value change per game |
| --- | --- | --- | --- | --- |
| All moves, k = 1 | 1,262 | 98 | 19 | -0.008 [-0.020, +0.004] |
| All moves, k = 5 | 1,437 | 103 | 18 | -0.010 [-0.025, +0.004] |
| King moves only, k = 1 | 970 | 85 | 36 | -0.008 [-0.017, +0.001] |

Overall, using this rule showed no net benefit. Most of the kings it saved were in positions that were already lost, and the median value after a save was 0.06. Only 14 of the 98 saves led to a position valued at 0.35 or more. The bot's risk estimate was above zero in about one decision in five, so the rule also changed more than 1,100 other moves, and those lost 0.015 each on average. Summed over decisions, these moves lost 17.2 in win probability, compared with a net gain of 11.0 from the kings saved and lost.

## 7. Limitations and next steps

One key limitation that runs through the entire search process is how the positions are scored at the leaves. Stockfish, which provides 75% of each leaf value, evaluates every sampled board as if the full board were visible, so even inside the CFR+ solve the leaf values do not take into account what each side can actually see. A next step would be a leaf evaluation trained on Fog of War positions that accounts for what each side can see.

As Section 5 shows, most arena losses were decided by a piece on a square we could not see. The largest group of these was capturing onto a square that an unseen piece is defending. A next step to resolving this issue would be to give the search an explicit value for moves that reveal hidden squares.

There is quite a large gap between Crimson Fog and the top teams. Across all of our arena games, playing White was worth about 95 Elo, and Crimson Fog was weak as Black against every top team. Our opponent model was fixed and was trained on older games, while the top teams kept releasing new versions through November. Early on we were unsure whether recognising the opponent during a game was allowed, so we never trained opponent-specific models. The top team's presentation suggests this helps. In the same vein, an additional limitation is the lack of variation in the pool of opponents. If we were to restart, we could make up behaviour-cloned copies of top arena teams, older versions of our own bot and the course baseline. Growing such a pool from best responses is the idea behind double oracle (L16) and PSRO (L9).

We never measured how exploitable Crimson Fog is. Section 3 explains why there is no exploitability bound for the full game, and the arena rating only shows how the bot does against the opponents that happen to be there. One potential option is to train a best-response bot against Crimson Fog and see how much it can win by.

On the theory side, Crimson Fog plays the strategy from the final pass of CFR+. The convergence result in Section 3 (L8, §L8.1.3) is about the average of every pass, not that final one. Our only test of the average-strategy pick scored 17.5 out of 41 games, which is too small to say which of the two is better.

## 8. Contributions

Viktor: Designed and built the bot, starting from the Obscuro paper and adding new ideas such as belief-weighted search boards, an opponent model trained on arena games and mixed with Stockfish, and a learned correction for where the enemy king and queen are (Section 2). Ran the local experiments behind Sections 2.1, 4.1, 4.2 and 4.4 (over 26,000 games, all on a MacBook M4 Pro) and built and uploaded the arena versions in Section 4.3. AI agents, mainly Claude Opus 5.5 (in Claude Code) and OpenAI Codex (mostly GPT-6 Astra, later GPT-6.2 Astra), wrote most of the code from his specifications. He chose the experiments, reviewed the results and decided what shipped (Section 9).

Yanyu: Ran the two king-safety tests in Section 6, choosing both loss patterns from Viktor's list of open problems. For the opening queen trap (Section 6.1), tested raising the factor on unseen checks during the opponent's first 10 moves and proposed the factor of 25 to the team. For endgame king safety (Section 6.2), tested an optional rule that lowers each move's value by its estimated risk to the king, first on 26 endgame positions where v7 lost its king and then on all 10,508 endgame decisions from v7's games, and reported it as a negative result because it gave no net benefit. Also wrote Sections 1, 3 and 7 and the rest of Section 6, assembled the first full draft of this report and edited later versions.

Terry: Designed the separate search line in Section 4.5 and did the research behind it: a two-worker search, the Hippo checks, and a PPO policy used only as a search prior. Wrote the experiment report those numbers come from. Tested the line locally against Viktor's agent. The two-worker version scored 0.48 over 50 games. No later candidate beat it or reached 0.65 over 50 games. The PPO policies scored 0.80 to 0.85 on their training pools and 0.25 to 0.44 against Viktor's agent. Uploaded the line as arena v5 on November 12 (0.53 over 66 games; -10.9 points per 100 games versus the live v4 agent (belief temperature 1.13) [-22.7, +0.9]).

Esther: wrote the text of Sections 2.1 and 4.2, the held-out test in Section 6.1 (Table 2), the references, and the description of the prototype below. Corrected numbers in the draft, including the intervals in Table 1 and Section 4.3, and decided what those sections should contain. The scripts, the figure data, Figures 1 to 3, and the held-out replays were produced by AI (Section 9). Separately, designed a small prototype bot (crimson-fog-redux) from the decision-time planning idea in Lecture 9: instead of solving a CFR subgame, it samples full boards from a particle-filter belief and scores every candidate move on them with Stockfish. AI wrote that code and ran the matches. In early tests it won 8 of 8 games against a simple capture bot. It was never played against our main bot or submitted to the arena.

Kyle: Analysed why our local gains did not carry over to the arena (Sections 4.3 and 5, Table 1, Figure 3). Collected all 9,715 of our arena games up to December 1 and fitted a model of each game's score with effects for our version, colour and each opponent submission, so versions are compared against equally strong opposition. Repeated each comparison on only the opponent submissions both versions played (Table 1), and fitted a Bradley-Terry model to the local matches. Found that v1 to v7 gained +131 Elo locally (SE 46) and +17 Elo on the arena (SE 31; the interval includes zero), and that v4 to v7 was the step with a clear arena gain (+37 Elo, mostly against teams rated 1700 to 2000). The data and scripts are in docs/analysis/transfer and reproduce with one command. Done with AI assistance, as described in Section 9.

## 9. AI use

We used AI agents, specifically Claude Opus 5.5 (in Claude Code) and OpenAI Codex (mostly GPT-6 Astra, later GPT-6.2 Astra), to write and run code. On the main engine, Claude drafted the code and Codex checked it. We reviewed that output before using it. For areas we did not understand, we asked the agent to explain the idea back, including with a figure, and then checked the explanation. We wrote the report ourselves, each member writing the sections on their own work: Viktor wrote Sections 2, 4.1 and 4.4; Esther wrote Sections 2.1 and 4.2, the held-out test in Section 6.1 and the references; Kyle wrote Sections 4.3 and 5; Terry wrote Section 4.5; Yanyu wrote Sections 1, 3 and 7 and the rest of Section 6, and assembled the first full draft. AI corrected the grammar and polished the structure and the rigour of the report. It also wrote and ran the experiment code and prepared the data behind the figures and tables.

The table below gives the split for each part of the project.

| Part of the project | What AI did | What we did ourselves |
| --- | --- | --- |
| C++ engine (belief filter, CFR+ search, Stockfish bridge) | Claude Code (Opus 5.5) wrote all of the code from our specifications. We wrote no code by hand. Codex (GPT-6 Astra) wrote the earlier Python prototype before we moved to C++ | Viktor designed the bot, starting from Obscuro, decided what to build and checked that it did what was specified |
| Opponent model and learned evaluation | Wrote the data and training scripts and ran the fits | Viktor chose the approach, the training data (top teams rated 1800 and above) and which corrections to test, and decided what to keep |
| Experiment design and choosing what to test next | Claude proposed ideas and ran the tests. Codex reviewed Claude's work and suggested directions, but we stopped using it because it added little | Viktor steered the direction, often rejecting proposals and asking for something different. Key ideas came from him, such as the weights on checks from unseen pieces and the king and queen location correction in Section 2, which unlocked many later gains, and the draw-avoidance fix after we drew a won position by repetition |
| Running matches, statistics and analysis scripts | Wrote and ran the match runner, the statistics and the analysis scripts | Viktor questioned results and asked for new analyses, for example re-deciding the critical moments of lost games to check whether a change would have saved our king, instead of relying only on an overall metric |
| Local-vs-arena analysis (Section 5, Figure 3 data) | Claude Code wrote and ran the code: fetching the 9,715 arena games, the arena and local models, the matched comparisons and the robustness checks | Kyle chose the question and designed the methodology, wrote the README, asked for the analysis and the matched comparisons, reviewed the results, and decided what went into the pull request and the report |
| King-safety tests (Section 6) | Claude looked over the repository and offered advice. Upon approval Claude implemented the king-safety tests in Section 6 and prepared a detailed breakdown of what it did | Yanyu decided what features to implement, drawing from Claude's suggestions. Yanyu also reviewed the code after Claude had written it. Also wrote Section 6 in the report, apart from the held-out test in 6.1 |
| Sections 2.1 and 4.2, Figures 1 to 3, references | Claude wrote the code that checked the draft's numbers against the source files, built the figure data and generated Figures 1 to 3 | Esther wrote the text of Sections 2.1 and 4.2, the figure captions and the references, and decided what to include |
| Held-out test of the factor 25 (Section 6.1, Table 2) | Claude wrote the test scripts, built v7 and Stockfish, fetched the arena replays and ran the re-decisions | Esther wrote the text of the held-out test and Table 2, asked for the test, and checked the results against the output |
| Prototype bot, crimson-fog-redux (Section 8) | Claude wrote all of the code and ran the matches: the rules, the particle-filter belief, the Stockfish move scoring and the local match harness | Esther designed the approach from the decision-time planning idea in Lecture 9, and wrote the description in Section 8 |
| Hippo variants, PPO and arena v5 (Section 4.5) | Codex wrote the code and ran the evaluation matches | Terry designed the strategies and did the research, wrote the experiment report, kept the two-worker version when no later candidate beat Viktor's agent, and uploaded that line as arena v5 on November 12 |
| Report text | Corrected the grammar, and polished the structure and the rigour of the argument | We wrote the report and decided which results to include. Viktor wrote Sections 2, 4.1 and 4.4; Esther wrote Sections 2.1 and 4.2, the held-out test in Section 6.1 and the references; Kyle wrote Sections 4.3 and 5; Terry wrote Section 4.5; Yanyu wrote Sections 1, 3 and 7 and the rest of Section 6 |

## 10. References

- B. H. Zhang and T. Sandholm. General search techniques without common knowledge for imperfect-information games, and application to superhuman Fog of War chess. ICLR 2026. arXiv:2506.01242.
- M. Zinkevich, M. Johanson, M. Bowling and C. Piccione. Regret minimization in games with incomplete information. NeurIPS 2007.
- O. Tammelin. Solving large imperfect information games using CFR+. arXiv:1407.5042, 2014.
- G. Farina, C. Kroer and T. Sandholm. Faster game solving via predictive Blackwell approachability: connecting regret matching and mirror descent. AAAI 2021.
- N. Brown and T. Sandholm. Safe and nested subgame solving for imperfect-information games. NeurIPS 2017.
- The Stockfish developers. Stockfish 19. https://stockfishchess.org

## Appendix: sources for the numbers

Figures 1 and 2 use search_agent/docs/RETRO_CATALOGUE.md (rows C75-C77) and docs/EXPERIMENTS.md §2.3. Table 1 and Figure 3 use docs/analysis/transfer/results/why.json, except the v6 row (docs/EXPERIMENTS.md §1.2) and the v7 → v8 row (docs/analysis/transfer/results/v7_v8.json, games up to December 11). The local and arena Elo figures in Section 5, +131 (SE 46) and +17 (SE 31), are the v1 to v7 comparison in docs/analysis/transfer/README.md. The adoption simulation in Section 5 is the November 19 pipeline simulation in docs/EXPERIMENTS.md §6.1. Section 4.5 uses Terry's match summary of 23 November 2026. Table 2 uses search_agent/runs/research/hid25_heldout_dec3/, tools/rx_hid25_heldout.py and tools/rx_hid25_summary.py. The figures are made by docs/report/figures/make_figures.py.
