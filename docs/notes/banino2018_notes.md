# Grid cells paper – study notes

Nov 4, 2026 · @Jakub Kos

## Paper

Banino, Barry et al. 2018, Nature 557, 429–433 – Vector-based navigation using grid-like representations in artificial agents (DeepMind + UCL). [doi](https://doi.org/10.1038/s41586-018-0102-6)

- readable pdf (published Nature layout, 21 pages): [Banino-2018.pdf](https://www.its.caltech.edu/~jkenny/nb250c/papers/Banino-2018.pdf), [supp](https://www.its.caltech.edu/~jkenny/nb250c/papers/Banino-2018-supp.pdf)
- [blog post](https://deepmind.google/blog/navigating-with-grid-like-representations-in-artificial-agents/) has nice animations
- main story = first 5 pages, rest is methods + extra figs

## Grid cells

- neurons in entorhinal cortex, tell you where you are
- each one fires at spots on the floor arranged in a hexagon/honeycomb pattern, quiet in between
- different cells → shifted / bigger / smaller patterns, together = coordinates
- found in rats 2005, Nobel 2014
- other types: place cells (one spot), head direction cells (facing direction), border cells (near walls)

## What they did

step 1 – LSTM gets only speed + turning and has to say where it is (path integration, like walking in the dark counting steps)

- \~25% of units (129/512) became grid-like on their own
- 3 scale clusters, ratio \~1.5 → same as in rats
- only with dropout! without it no grids

step 2 – put that grid network into an agent in DeepMind Lab mazes, task = find goal over and over

- better than pro human player + other agents (place cell agent, A3C, memory agents)
- only one that works in bigger unseen mazes
- only one that takes new shortcuts when doors open (even unseen corridors)

proof it actually uses grids to aim:

- fake goal code → goes straight to empty spot and circles there
- no goal code → drops to basic A3C level
- distance + direction to goal can be decoded from policy LSTM
- silencing grid units hurts more than silencing random ones

→ supports theory that grid cells are for vector-based navigation (direct routes, "as the crow flies")

caveat: trained w/ backprop, so says nothing about how grids develop in the brain

## How the agent sees / finds the goal

- input image 64×64 RGB, first person
- vision net guesses position, but grid net gets it only \~5% of the time, otherwise noisy velocity only (like occasional flashes in a dark room)
- policy LSTM gets the image too (walls, doors, goal)
- distant buildings on horizon = direction cue, no distance

goal:

- new location every episode, in open arena invisible until you step on it
- reach goal → +10 pts, grid activity there saved = goal grid code ("address")
- teleported to random spot, repeat for 90 s
- policy gets current code + goal code, learned by itself (RL, 1e9 steps) to compare them → heads straight there

## Grid cell maps

- same as with electrodes in rats: record one unit while agent moves
- floor split into 32×32 bins, average that unit's activity per bin → heat map
- one map per unit → 512 maps (Ext. Data Fig. 2)
- some show hexagonal peaks = grid-like
- gridness score: rotate map, hexagon matches itself at 60° but not 30°; threshold from shuffled maps (> 0.37)
- NB: hexagon = where in the room the unit fires, not where it sits in the network (network has no layout, just a vector)
