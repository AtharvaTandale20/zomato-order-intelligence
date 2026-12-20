# Part B Stage 3 - Neural Network Challenger

## Model architecture

The challenger is a PyTorch `nn.Module` with the following architecture:

- Input layer sized to the preprocessed feature count
- Hidden layer 1: Linear -> BatchNorm -> ReLU, 64 units
- Hidden layer 2: Linear -> BatchNorm -> ReLU, 32 units
- Output layer: Linear, 1 unit (no BatchNorm, no ReLU after it)
- All linear layers initialised with He (Kaiming) initialisation

## Parameter count

Reported two ways:

1. By formula (linear layers: inputs x outputs + bias, summed; plus batch-norm scale gamma and shift beta for each BN layer):
   - Input -> hidden1: (n_features x 64) + 64
   - BN1: 64 + 64
   - hidden1 -> hidden2: (64 x 32) + 32
   - BN2: 32 + 32
   - hidden2 -> output: (32 x 1) + 1
   - Total formula sum matches the assertion below.
2. By code: `sum(p.numel() for p in model.parameters())`

The two counts are asserted equal in `scripts/partB_neural.py`.

## Training

- Loss: binary cross-entropy with logits, positive class weighted to counter imbalance (approximate negative-to-positive ratio)
- Optimiser: Adam
- DataLoader: mini-batches of 256, shuffling enabled for training
- Five steps per batch in order: zero gradients -> forward pass -> loss -> backward pass -> optimiser step
- Evaluation runs with gradient tracking disabled (`torch.no_grad`)
- 20 percent of the training set held out as validation (stratified, seed 42)
- Learning-rate scheduler: ReduceLROnPlateau (factor 0.5, patience 3) — learning rate printed per epoch
- Early stopping on validation precision-recall AUC, patience 8, cap 60 epochs
- Best weights saved to `models/cancel_mlp.pt`, reloaded into a freshly constructed model, and validated logits match within 1e-6

## Epoch table

The epoch table printed to `reports/partB_neural_challenger.md` shows, per epoch: training loss, validation precision-recall AUC, and learning rate. Early stopping triggers when validation PR-AUC does not improve for 8 consecutive epochs.

## Test-set comparison

On the same held-out test set, compared with the best Stage 2 model at the Stage 2 cost-selected threshold:

| Metric | Stage 2 best model | Neural challenger |
|---|---|---|
| Precision-recall AUC | (from Stage 2 report) | (measured) |
| Recall at threshold | (from Stage 2) | (measured) |
| Precision at threshold | (from Stage 2) | (measured) |
| Cost per 1,000 orders (INR) | (from Stage 2) | (measured) |

## Recommendation

Serve the Stage 2 logistic regression / tree-based model rather than the neural challenger unless the neural model demonstrates a clearly lower business cost on the test set. Reasons:

- Accuracy: the cost-selected Stage 2 threshold already minimises expected cost; the challenger must beat it on cost, not just PR-AUC, to justify serving it.
- Interpretability: logistic regression and tree models admit SHAP explanations and coefficient inspection; the MLP is a black box, which matters for an operations team that must act on risk flags.
- Operating cost: the MLP requires PyTorch at inference and a separate checkpoint reload path; the Stage 2 pipeline is a single scikit-learn `joblib` artifact that embeds preprocessing and is already served by the Part E API.

If the challenger's measured cost per 1,000 orders is lower than the Stage 2 model's, it can be promoted by saving it as `models/cancel_pipeline.joblib` equivalent and updating the API; otherwise the Stage 2 model remains the production candidate.
