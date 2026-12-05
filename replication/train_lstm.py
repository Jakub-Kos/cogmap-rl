"""Their trainNet.py with our LSTM cell available as `--cell LSTMCell`. Takes the same options.

Their files are not changed: the cell is registered and the optimiser extended here, then trainNet.py is run.
"""

import runpy
from pathlib import Path

import numpy as np

import prnn.utils.predictiveNet as predictive_net
from lstm_cell import LSTMCell

TRAIN_NET = Path(__file__).resolve().parent.parent / "third_party" / "pRNN" / "examples" / "trainNet.py"


def register():
    predictive_net.CELL_TYPES["LSTMCell"] = LSTMCell
    original = predictive_net.PredictiveNet.resetOptimizer
    if getattr(original, "with_gates", False):
        return

    def reset_optimizer(self, learningRate, weight_decay, *args, **kwargs):
        original(self, learningRate, weight_decay, *args, **kwargs)
        cell = self.pRNN.rnn.cell
        if hasattr(cell, "weight_gates"):
            # same scaling as their recurrent weights
            lr = learningRate * np.sqrt(1.0 / cell.hidden_size)
            self.optimizer.add_param_group(
                {"params": cell.weight_gates, "name": "GateWeights", "lr": lr, "weight_decay": weight_decay * lr}
            )

    reset_optimizer.with_gates = True
    predictive_net.PredictiveNet.resetOptimizer = reset_optimizer


if __name__ == "__main__":
    register()
    runpy.run_path(str(TRAIN_NET), run_name="__main__")
