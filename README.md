# Fog-of-War Chess Agent

Course project for MIT 6.7980 (Topics in Multiagent Learning), Fall 2026, by team Crimson Fog: Viktor, Yanyu, Terry,
Esther and Kyle.

In Fog-of-War chess each player sees only its own pieces and the squares they can move to. There is no check or
checkmate; a game is won by capturing the king. This agent finished **tied 12th of 54 student teams** on the course
arena (Elo 1851) and peaked at **2nd** (Elo 2085, October 26).

**Read the report:** [`report/report.pdf`](report/report.pdf)

## How it works

Before every move the agent does two things.

1. **Belief.** It keeps up to 100,000 weighted boards, each consistent with everything it has seen. When the opponent
   moves out of sight, each board branches into the opponent's possible moves, weighted by an opponent model: a small
   network behavior-cloned on public arena games of teams rated 1800+, mixed with a softmax over Stockfish
   evaluations on the heaviest boards. A second learned model corrects where the enemy king and queen are.
2. **Search.** It draws 128 boards from the belief and builds a two-player game over them. Boards that look the same
   to us form one information set. Predictive CFR+ solves this game for both players within the move's time budget.
   Leaves are scored by Stockfish 19 at depth 2, blended 75/25 with a learned Fog-of-War evaluation.

Selected local results:

| Test | Score |
| --- | --- |
| CFR+ search vs. our best determinized-search bot | 67% over 100 games |
| Search boards drawn uniformly instead of by belief weight | 22% over 44 games |
| Cheating copy that sees the full board (not a legal agent) | 99% over 100 games |

## Contents

- [`engine/`](engine): the C++ agent and its trained weights (`om.txt` opponent model, `lb.txt` king and queen
  correction, `le.txt` leaf evaluation). [`engine/run.sh`](engine/run.sh) holds the exact arena configuration.
- [`report/`](report): the final report (Markdown source, PDF and figures). It covers the whole team's work,
  including experiments that are not in this code.
- [`scripts/get_stockfish.sh`](scripts/get_stockfish.sh): clones and builds Stockfish 19, which the agent runs as a
  separate UCI process.

This is the code of arena version v7. The final version, v8, swapped the opponent network for a small transformer
whose weights were lost.

## Building

From the repository root (needs a C++20 compiler and `make`):

```bash
scripts/get_stockfish.sh
make -C engine
engine/run.sh
```

The agent speaks the course arena's text protocol on stdin and stdout, so it needs the course referee to play a game.

## Use of AI

AI coding agents (Claude Code and OpenAI Codex) wrote most of the code from Viktor's specifications. The report's
"AI use" section (Section 9) describes how each team member used AI.

## License

Code (`engine/`, `scripts/`) is under the [MIT License](LICENSE). The report and its figures are under
[CC BY 4.0](LICENSE-CC-BY-4.0.md). Stockfish is not included; it is downloaded at build time under its own GPL-3.0
license.
