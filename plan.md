# Plan

New start. Before, we trained an RL agent in Copenhagen and looked for a map in its memory. We did not find one, and we
could not tell if that was because there was no map or because the agent was bad.
Now we start from a paper where we know a map appears, and move step by step towards our city.

**Paper:** Levenstein et al. 2024, *Sequential predictive learning is a unifying theory for hippocampal representation
and replay*. A recurrent network that only predicts what it will see next (here: masked, so it sees only every 6th
observation) ends up with a map of a small room in its memory. Their code is in `third_party/pRNN`.

**Rule:** change one thing at a time. After each step we check that the map is still there, and we always compare with
two controls: the raw observation without a network, and the same network untrained.

## Steps

- [x] **1. Reproduce their room.** Run their code, their network, their room. Do we get the same map?
  Add the controls they did not have: raw observation, and error at places we left out of the fitting.
  - Yes. Masked (k = 5) and next-step, 3 seeds each, 80,000 sequences, their code unchanged (`replication/run.sh`).
  - Ran on a second PC with Fedora (12 cores, 62 GB, CPU only), all six runs at the same time with 1 thread each.
    Started 3 December 2026 at about 18:15 and finished 4 December between 17:57 and 18:53: about 24 hours per run.
  - sRSA: masked 0.66 to 0.70, next-step 0.32 to 0.37, untrained 0.11 or less, raw view -0.18.
  - Our test at places left out of the fit (`replication/unseen.py`, error in squares): masked 0.72 to 0.76,
    next-step 1.2 to 1.3, raw view 7.4, untrained 7.1, constant guess 8.9.
  - So the masked network carries a map that works at places it was not fitted on, and the raw view does not.
    The next-step network is weaker, as in the paper.
- [x] **2. Our own network.** Replace their network with an LSTM like the one we use. Same result?
  - Yes. Masked task (k = 5) with our LSTM cell, 256 units, 3 seeds, 80,000 sequences (`replication/run.sh LSTM`).
    Their code is unchanged, only the cell is ours (`replication/lstm_cell.py`, tested against `torch.nn.LSTM`).
  - Ran on the Fedora PC, the three runs started together on 5 December 2026 at 2:14 and finished on 6 December
    between 18:34 and 19:51: about 40 hours per run.
  - sRSA 0.77 to 0.78 (their network 0.66 to 0.70). Left-out places 0.51 to 0.63 squares (their network 0.72 to 0.76),
    untrained LSTM 7.9, raw view 7.4, constant guess 8.9.
  - So the LSTM builds the map and it works at left-out places at least as well as their network. Their own decoder
    gives a slightly worse error (0.2 to 0.3 against 0.15).
  - Not done: smaller LSTMs.
- [x] **3. Streets instead of a room.** Replace the open room by a small grid of streets and blocks, where moving is only
  along streets. Does the map still form?
  - Yes for the masked task, no for next-step. Their code and network unchanged, only the world is ours
    (`replication/streets.py`: streets one square wide, walls in the nine blocks between them, same shapes, view and
    actions). Masked and next-step, 3 seeds each, 80,000 sequences (`replication/run_streets.sh`).
  - Ran on the Fedora PC, all six started together on 7 December 2026 at 00:27 and finished on 8 December between 17:49
    and 18:14: about 41 to 42 hours per run, while the three LSTM runs of step 2 were still running.
  - Masked: sRSA 0.56 to 0.61, error at left-out places 1.2 to 2.2 squares. Next-step: sRSA about 0.05, left-out error
    3.3 to 5.3. The raw view, the untrained networks and the constant guess are all at about 10.
  - Weaker and later than in the room: masked sRSA peaks at 0.65 to 0.70 and forms after 20,000 to 28,000 sequences
    (under 8,000 in the room). Errors in squares are not comparable with the room's, the number of free squares differs.
- [x] **4. Our observation instead of pixels.** Heading, exits, landmarks in sight, like in our Copenhagen environment.
  Does it still work with the kind of input we will use in the city?
  - Yes, and the map is sharper. Same street grid, but a 35-value observation (heading, 12 exit flags, distance to the
    nearest junction, three landmarks with bearing and near or far) and our LSTM (256 units) on their network code
    (`replication/streets_export.py`, `city_train.py`, `run_streets_coarse.sh`). Masked and next-step, 3 seeds each,
    40,000 sequences.
  - Ran on the Fedora PC, six runs at the same time with 2 threads each, 8 December 2026, about 7.4 hours.
  - Masked: sRSA 0.83 to 0.85, error at left-out places 15 to 16 m (about 0.4 squares). Next-step: sRSA 0.71 to 0.75,
    23 to 24 m. The raw observation is at 144 m and the constant guess at 248 m, so both build a map.
  - Two things changed at once, the observation and the way the agent moves (any exit, turning back less likely), so we
    cannot say how much of the sharper map comes from which. Errors are in metres (36 m per square), not comparable
    with step 3.
- [x] **5. Copenhagen.** First a small piece of the real street graph, then the whole city (2012 nodes).
  Does it survive the real map and the size?
  - Yes for the piece, weaker for the whole city. Same code and network as step 4, with the coarse observation of our
    city environment (90 values, `src/cogmap/env/coarse.py`) and worlds exported by `replication/city_export.py`
    (`city_train.py`, `run_city.sh`). Masked and next-step, 3 seeds each.
  - **Piece (258 nodes, radius 400 m), 40,000 sequences:** masked sRSA 0.88 to 0.90 and left-out error 26 m, next-step
    0.78 to 0.81 and 29 m, raw observation 0.47 and 109 m, constant guess 253 m. Masked is better by sRSA (about 0.1),
    only slightly by error (3 m). An early look at 8,000 sequences had next-step ahead, which was only masked's slow
    start. Ran on the Fedora PC, six runs at the same time, 2 threads each, 8 to 9 December 2026, about 12 hours.
  - **Whole city (2012 nodes), 100,000 sequences:** masked sRSA 0.17 to 0.25 and left-out error 110 to 153 m, next-step
    0.28 to 0.29 and 148 to 197 m, raw observation -0.01 and 708 m, constant guess 814 m. A map forms (5 to 7 times
    below the raw observation) but weaker, and there is no clear winner (masked lower error on average, next-step
    higher sRSA, ranges overlap). Both curves are flat for the last 30,000 to 40,000 sequences. Same machine, 8 to 9
    December 2026, about 22 hours per run.
  - **Whole city, two changes (masked, 3 seeds each, 100,000 sequences, Fedora PC, started 10 December 2026):**
    1200-step sequences with 256 units: sRSA 0.22 to 0.25, left-out error 129 to 137 m, no gain (the gradient is still
    cut every 600 steps), about 66 hours per run. 512 units with 600-step sequences: sRSA 0.20 to 0.27, 79 to 97 m,
    about a third lower error but the same sRSA, about 73 hours per run. All six stopped once after about 19 hours (the
    machine) and were continued from their saved weights (weights reloaded exactly,
    optimiser state rebuilt, so not identical to an uninterrupted run).
  - Pictures for the 512-unit runs: Isomap (`city_isomap_h512.py`) still shows only regions; decoded positions at
    left-out places (`city_decoded.py`) land in the right part of the city and scatter less than with 256 units.
  - Isomap (seed 1): the cut-out shows the shape of the area with the colour order; the whole city only the regions in
    the right order, not the streets. The evaluation walk visits about half of the 2012 nodes, so the left-out error
    is on the visited part.
- [x] **6. Back to RL.** The agent navigates to goals (DRQN) and we add the prediction task as an extra loss.
  Is the map still there when the agent has a goal and chooses its own actions?
  - No clear map. Iván trained 17 DRQN agents on the whole city (`RL/dqn.py`), each with a different mix of curriculum,
    HER, RND bonus and an auxiliary next-observation loss, 1 to 2 hours each on one GPU. The agents that learn reach
    76.6 to 84.0 % success (five goal distances, 100 starts each, 400 steps).
  - Hidden states, same left-out test as in steps 4 and 5: best agent (auxiliary loss + RND + HER) 586 m and sRSA 0.18,
    agent without them 781 m and 0.06. Raw observation 708 m, constant guess 814 m, predictive networks on the same city
    79 to 153 m. So the agents solve the task and hold little position.
  - Not an even comparison: 1 to 2 hours of training against 22 to 74 hours. Open: the same agent with the same training
    time and a larger prediction loss.

## How we measure a map

- **sRSA:** do states that are close in space also have similar hidden states?
- **Decoding:** fit a linear map from hidden state to position, test at places left out of the fitting. Error in squares
  or metres.
- **Controls:** the raw observation, the untrained network, a constant guess.
- **Isomap picture:** only a picture to look at, not a measure.
- Several seeds each (3), and we write down what did not work too.