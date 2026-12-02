# AI / Machine Learning Track

Independent educational AI/ML track built over bounded float64 NumPy engines in `studio/mathcore/ml/` and verified against independent oracles (`studio/mathcore/reference/ml_ref.py`, `ml_seq_ref.py`, finite-difference gradients, and exact simplex invariants). Runs strictly offline without external paid APIs. `studio/ai/` remains shared scene/simulation infrastructure.

## Modules (88 Capabilities, 160 / 161 Curriculum Topics)

| Module | Category | Capabilities | Scope Notes |
|---|---|---:|---|
| `classical.py` | `classical_ml` | 19 | OLS/multiple/polynomial regression, bias-variance, GD/SGD/minibatch, MSE/MAE losses, logistic regression, L1/L2 regularization, k-NN, trees, random forest, AdaBoost, SVM, kernels, Naive Bayes, CV, metrics, ROC/AUC |
| `unsupervised.py` | `unsupervised` | 7 | k-means, agglomerative hierarchical clustering, DBSCAN, GMM/EM, PCA/SVD, z-score vs Mahalanobis anomaly detection, t-SNE (`UMAP fundamentals` deliberately left uncovered) |
| `deep_learning.py` | `deep_learning` | 14 | Neurons, perceptron, activations, softmax, forward prop, computational graph, backprop + updates, Momentum/RMSProp/Adam, AdamW, LR schedules, init/gradient flow, dropout, batch/layer norm, residual blocks |
| `vision.py` | `computer_vision` | 7 | Image `(H, W, C)` tensors, 2D convolution/padding/stride, pooling & receptive fields, tiny Sobel/ReLU CNN, IoU & NMS, semantic segmentation mIoU, ViT patch embeddings |
| `nlp.py` | `nlp` | 6 | Normalization/tokenization/BPE/vocabulary, BoW & TF-IDF, skip-gram Word2Vec & contextual self-attention, RNN/LSTM/GRU cells, seq2seq encoder-decoder, bigram language modeling & sampling |
| `transformers.py` | `transformers` | 10 | Scaled dot-product attention, multi-head attention, self vs cross-attention, sinusoidal PE, RoPE, transformer block, next-token loss, temperature/top-k/top-p decoding, KV cache & complexity, MoE routing |
| `generative.py` | `generative_ai` | 9 | Linear/trained autoencoders & interpolation, VAE/ELBO, GAN discriminator/training, diffusion forward/reverse schedules, latent diffusion, CFG, autoregressive generation |
| `applied.py` | `applied_ai` | 16 | Chunking, embeddings, ANN indexes, BM25, hybrid RRF, reranking, retrieval metrics, RAG context budget, grounding, rule-based tool agent, LoRA/QLoRA/quantization, distillation, batching/KV serving, sliced evaluation |

See [`docs/curriculum-coverage.md`](../../docs/curriculum-coverage.md) and `python -m studio.advanced list --domain ai_ml`.

## Must Not Do
- Never implement ML/tensor algorithms inside capability modules; call `studio/mathcore/ml/` and verify against `studio/mathcore/reference/`.
