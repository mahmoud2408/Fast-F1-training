# LSTM with temporal attention

The LSTM produces a hidden state at each instant in the input window. Additive attention uses the last state as a query, scores every state in the window, and normalizes the scores with softmax over time. The weighted average and the last state feed the speed correction head. `forward_with_attention()` also exposes the attention weights, one per past sample.

The module uses the same lap split and scaling as the original LSTM. It predicts 0.1 seconds ahead and scores both the LSTM and persistence on the same samples.

Use the existing project environment with the root dependencies and PyTorch CPU. See the [LSTM setup](../lstm_modeling/README.md) if needed. From the project root in PowerShell:

```powershell
.\.venv\Scripts\python.exe attention_modeling\main.py
```

Scores, predictions, training history, and the checkpoint go to `results/attention_modeling/`. Plots go to `figures/attention_modeling/`.

[Additive attention reference](https://arxiv.org/abs/1409.0473)
