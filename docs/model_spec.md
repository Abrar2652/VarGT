# HR-TGNN model specification (v1)

Source of truth for the Methods section. Code: `src/hrtgnn/models/hrtgnn.py`, `gat.py`, `derive.py`; loss: `src/hrtgnn/train/losses.py`. Every statement below is checked by a unit test in `tests/test_models.py`, `tests/test_losses.py`, or `tests/test_train_data.py`.

## 1. What a node, an edge, and time are

- **Nodes are physiological variables.** One node per time-varying clinical variable (V = 34 on Challenge 2019; 21 on the credentialed track).
- **Time is handled per node.** Each node has its own hourly sequence, encoded by a causal recurrent network whose weights are shared across nodes.
- **Edges connect variables.** An edge j -> i means information flows from source variable j to target variable i. There are no edges between hours.

Notation: B stays in a batch, T hours (padded to the longest stay in the batch), V variables, d hidden size, K = k + 1 neighbor slots per target node (k sources plus the node itself), H attention heads.

## 2. Inputs

All inputs at hour t are computed from data recorded at hours <= t (see `docs/data_card.md`, Preprocessing).

| Tensor | Shape | Content |
|---|---|---|
| `x` | [B, T, V, 3] | per variable: z-scored value (forward-filled; training median before the first observation), observation mask, hours since last observation (clipped at 72 h, log-scaled to [0, 1]) |
| `time` | [B, T] | hours since ICU admission, log-scaled |
| `static` | [B, 2S] | z-scored static covariates and their missing flags |

Two more channels are derived inside the model from value and mask, so that a change to an input value propagates to them:

- `diff` [B, T, V]: change between the two most recent observations at or before t; 0 until a variable has two observations.
- `dev` [B, T, V]: value at t minus the patient's own exponential moving average of the values before t (smoothing 0.1); 0 at the first hour.

## 3. Forward pass

1. **Node input.** `u = [value, mask, delta, diff, dev]`, shape [B, T, V, 5]. `h0 = MLP(Linear(u) + e_v)`, where `e_v` is a learned d-dimensional embedding of variable v and the layers are shared by all variables. Shape [B, T, V, d].
2. **Temporal encoder.** A single-layer GRU with shared weights runs forward in time over each node's sequence: `z[:, :, v] = GRU(h0[:, :, v])`. Shape [B, T, V, d]. The GRU is unidirectional, so `z[b, t, v]` depends on hours <= t only.
3. **Graph.** A directed adjacency `A` of shape [V, V], where `A[i, j] >= 0` is the weight of edge j -> i. Learned form (after MTGNN): `M1 = tanh(a * Linear1(E1))`, `M2 = tanh(a * Linear2(E2))`, `A = ReLU(tanh(a * (M1 M2^T - M2 M1^T)))` with node embeddings `E1`, `E2` of size 16 and a = 3; the diagonal is set to zero. This form is antisymmetric before the ReLU, so an edge exists in at most one direction between two variables. For each target i the k sources with the largest weights are kept (top-k). The graph is the same for all patients and hours; what varies per hour is the attention in step 4. A self loop with weight 1 is always added. Optional prior: the absolute partial correlations between variables in the training split (Ledoit-Wolf shrinkage), scaled to [0, 1]; the penalty `mu * mean((A - P)^2)` pulls the learned graph toward it, with `mu` a tuned hyperparameter that may be 0.
4. **Spatial message passing.** At every hour separately, L layers of GATv2 over the variable graph. For target i and source j in its K slots: `e_ij = a^T LeakyReLU(W_s z_j + W_t z_i) + log(A_ij + 1e-6)`, `alpha_ij = softmax_j(e_ij)`, `m_i = sum_j alpha_ij W_s z_j + b`. Then `z_i <- LayerNorm(z_i + Dropout(ReLU(m_i)))`. The attention coefficients depend on the node states at that hour, so the edge weights are dynamic; the learned adjacency enters as a log-prior on them. With `log(A)` removed the layer equals `torch_geometric.nn.GATv2Conv` (tested). Edge tensors have shape [B, T, V, K, H, d/H].
5. **Fast path (the proposed responsiveness mechanism).** A parallel branch with no recurrence. `f0 = MLP([diff, dev, mask]) + e'_v`, shape [B, T, V, d]; one GATv2 layer on the same graph; `f = LayerNorm(f0 + ReLU(m))`; attention pooling over nodes gives `f_t`, shape [B, T, d]. It sees only the current hour's change features, so an abrupt change in one variable, and its co-occurrence with changes in neighboring variables, reaches the output in one step.
6. **Readout.** Attention pooling over nodes of the main branch gives `r_t`, shape [B, T, d]. Gate `g_t = sigmoid(Linear([r_t, f_t]))`, shape [B, T, d]. Logit `= MLP([r_t, g_t * f_t, static, time])`, one per hour, shape [B, T].

Causality: the output at hour t is unchanged when all inputs after t are replaced by noise (tested for the full model and every variant). Padding: a stay evaluated alone gives the same outputs as inside a padded batch (tested).

## 4. Loss

`loss = classification loss + lambda * L_resp + mu * prior penalty`.

- Classification loss: binary cross-entropy over prediction hours; the handling of class imbalance (none, positive-class weight, focal with gamma = 2) is tuned.
- `L_resp`, the knowledge-guided monotonicity penalty. For each stay in a batch one copy is made: one variable with a known adverse direction is chosen at random, a start hour is chosen uniformly in the stay, and from that hour on the variable's value is pushed further in its adverse direction by a random amount between 0.5 and 2 training SDs. Directions come from `configs/clinical_directions.yaml`: lower is worse (for example SpO2, MAP), higher is worse (for example lactate), or two-sided, where the push is away from the normal range and no push is applied while the value is inside it. The derived channels `diff` and `dev` are recomputed for the copy. `L_resp = mean over pushed hours of ReLU(logit_original - logit_copy)`: a hinge on any decrease in predicted risk.
- Lambda is chosen on the validation set as the largest value in {0.01, 0.03, 0.1, 0.3, 1} for which validation AUPRC falls by no more than 0.005 and validation ECE rises by no more than 0.01 relative to lambda = 0 (`docs/analysis_plan.md`, section 8).
- `L_resp` uses single-variable step changes only. Multi-variable and trend perturbations are never used in training and are held back for the stress tests.

## 5. Hyperparameters and training

Search space in `configs/search_spaces.yaml` (d in {32, 64, 128}, L in {1, 2, 3}, H in {1, 2, 4}, k in {4, 8, 12}, mu in {0, 0.01, 0.1}, plus the learning rate, weight decay, dropout, and imbalance handling shared by all neural models). Protocol identical to the baselines: 30 Optuna trials on validation AUPRC, at most 60 epochs, patience 10, AdamW, gradient clipping at 1.0, batches of at most 2,048 padded rows. Gradient checkpointing is used in the GATv2 layers during training to bound memory; it does not change the computation.

## 6. Variants used as controls and ablations

Set by constructor arguments of the same class: no fast path; no `L_resp` (lambda = 0); graph = identity (no graph), full (no sparsification), prior only, learned, learned with prior penalty; static attention (alpha from the adjacency only); no temporal encoder; graph before the temporal encoder. The nodes-as-timestamps formulation is a separate model (Phase 4).
