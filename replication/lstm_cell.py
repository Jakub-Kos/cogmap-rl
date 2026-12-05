"""A standard LSTM cell that fits their time loop (thetaRNNLayer), (step 2 of the plan).

Their loop passes a state tuple from step to step, so the state here is (h, c). Masking, noise, dropout,
truncation, read-out, loss and measurements stay theirs.

Choices, to be reported with any result:
- standard LSTM (as torch.nn.LSTM): no layer norm, tanh, h in (-1, 1), no special forget-gate bias;
- weights start as in their `xavier_init`, biases at zero. Train with --neuralTimescale 1, which switches off
  their identity added to the recurrent weights;
- their internal noise goes inside the candidate's tanh;
- everything is measured on h, not on c.

`weight_hh` is the candidate's recurrent matrix (the name their code expects); the three gates' recurrent
weights are in `weight_gates`, which their optimiser does not know about (train_lstm.py adds it).
"""

import numpy as np
import torch
from torch.nn import Parameter

from prnn.utils.thetaRNN import BaseCell


class LSTMCell(BaseCell):
    def __init__(self, input_size, hidden_size, *args, **kwargs):
        super().__init__(input_size, hidden_size, actfun="tanh")
        self.initialize_weights()

    def initialize_weights(self):
        def uniform(rows, cols):
            bound = np.sqrt(1.0 / cols)
            return Parameter(torch.rand(rows, cols) * 2 * bound - bound)

        n = self.hidden_size
        self.weight_ih = uniform(4 * n, self.input_size)  # order: candidate, input, forget, output
        self.weight_hh = uniform(n, n)  # candidate
        self.weight_gates = uniform(3 * n, n)  # input, forget, output
        self.bias = Parameter(torch.zeros(4 * n))  # same order as weight_ih

    def forward(self, input, internal, state):
        h = state[0]
        # their loop starts with the integer 0 as second state entry
        c = state[1] if len(state) > 1 and torch.is_tensor(state[1]) else torch.zeros_like(h)

        from_input = input @ self.weight_ih.t() + self.bias
        recurrent = torch.cat((h @ self.weight_hh.t(), h @ self.weight_gates.t()), dim=-1)
        g, i, f, o = (from_input + recurrent).chunk(4, dim=-1)

        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g + internal)
        h = torch.sigmoid(o) * torch.tanh(c)
        return h, (h, c)
