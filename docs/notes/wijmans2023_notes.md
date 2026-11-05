# Emergence of Maps in the Memories of Blind Navigation Agents

Wijmans et al., ICLR 2023 (GT / Meta AI)
https://arxiv.org/abs/2301.13261

## Main idea

Train a plain LSTM with RL to do point-goal nav, no vision at all, only position + heading. It ends up building something map-like in its hidden state anyway. Probably part of why "map-free" nav agents work as well as they do.

## Setup

- PointGoal nav ("go dx, dy from start") in Habitat, Gibson + MP3D houses, eval on unseen scenes
- only sensor is GPS+Compass (pos/heading relative to start). no camera, no collision sensor
- actions: forward 0.25m, turn 10 deg L/R, stop. max 2000 steps
- 3-layer LSTM, 512 units, DD-PPO, ~2B steps
- nothing pushing it toward mapping - no spatial modules, no map loss, no aux tasks, just reward for getting closer / reaching goal

## Results

- ~95% success, about the same as a depth-camera agent (94%). SPL much worse though (62.9 vs 83). still beats a "clairvoyant" Bug algorithm (46 SPL)
- memory really matters: no memory -> ~0% success. perf keeps going up until ~1000 steps of memory (~89m traveled)
- learns wall following on its own
- collisions linearly decodable from hidden state at 98%, and ~10 neurons basically act as a collision sensor
- probe experiment (best part imo): copy final hidden state into a fresh agent and have it redo the route. SPL goes 62.9 -> 85, roughly sighted-agent level. it cuts out detours and takes shortcuts through space the first agent never walked. works in reverse too (T->S). memory from an untrained net doesn't help, so it's learned, not just LSTM structure
- can decode a top-down occupancy map from memory: 32.5% IoU vs 12.5% for untrained. sometimes predicts walls it never touched (e.g. infers a corridor from one wall)
- maps are task dependent - it "forgets" excursions/dead ends and keeps what's useful for the goal

Their bigger claim: mapping might just be the natural solution to navigation, for animals and AI alike (convergent evolution analogy).

## Caveats

- sighted (depth) agents didn't show clear maps. authors think the hard blind setup is what forces it, no easy shortcut solution to latch onto
- no actuation/sensor noise
- only indoor ground nav, houses have strong layout priors
- short episodes, memory reset every time
- no real mechanistic explanation of how the map is stored

## What "memory" means here

It's just the LSTM state (h_t, c_t), not any separate memory module.

- 3 layers x (h + c) x 512 = 3072 numbers. the collision neurons are ~10 of these
- updated every step from inputs (goal, current pos/heading, prev action) + old state. nobody tells it what to keep
- episodic: zeroed at episode start, wiped at the end. so anything it knows about a house comes from that one trip
- vs weights: weights = general skills learned in training (wall following, inferring collisions). memory = facts about this specific house right now (wall here, that hallway was a dead end). like navigation skill vs your mental picture of the building you're in today

How they test it:
- memory budget: rebuild state from only last k observations
- probe: transplant the 3072-dim state into a 2nd agent
- map decoder: separate net reads an occupancy grid out of it

Surprising part is that a flat unstructured vector ends up behaving like a map.
