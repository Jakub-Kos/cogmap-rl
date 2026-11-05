# Papers from the supervisor

| Paper | PDF | Notes |
|---|---|---|
| Banino et al. 2018, *Vector-based navigation using grid-like representations in artificial agents*, Nature 557 | [pdf](banino2018_grid_cells.pdf) | [notes](../notes/banino2018_notes.md) |
| Wijmans et al. 2023, *Emergence of Maps in the Memories of Blind Navigation Agents*, ICLR | [pdf](wijmans2023_emergence_of_maps.pdf) | [notes](../notes/wijmans2023_notes.md) |

Why they matter for us: Wijmans et al. decode an occupancy map from an LSTM's
hidden state (our RQ1 probing recipe), and Banino et al. decode distance and
direction to the goal from the policy LSTM and silence units to test what they
are used for (our RQ3 ablations).
