# `studio/mathcore/ml/` — Machine Learning & Deep Learning Engines

Bounded educational ML, optimization, neural network, computer vision, NLP, attention, generative, and retrieval implementations.

## Public Entry Points
- `neural.py`: canonical `sigmoid`, `softmax`, `gelu`, `layer_norm`, autograd `ComputationGraph`, dense MLPs, residual blocks, and gradient-flow probes
- `models/`: OLS/ridge/lasso/polynomial/logistic regression, decision trees, random forests, AdaBoost, linear SVM, kernel matrices, Naive Bayes, KNN, ROC/AUC, CV (`losses_and_linear.py`, `classifiers.py`, `evaluation.py`)
- `cluster.py`: `kmeans` (k-means++), agglomerative hierarchical clustering, `dbscan`, `gmm_em`, PCA/SVD, anomaly scores, and t-SNE (`NOT_IMPLEMENTED = ("umap",)`)
- `vision.py`: 2D convolution (`conv2d`), pooling, receptive fields, Sobel/blur kernels, tiny CNN traces, `iou`, `non_max_suppression`, segmentation, ViT patch embeddings
- `text.py`: regex/BPE tokenization, TF-IDF, Skip-gram/CBOW embeddings, RNN/LSTM/GRU cells, beam/top-k/nucleus sampling
- `attention.py`: scaled dot-product attention, multi-head/causal attention, positional encodings, RoPE, KV cache complexity, sparse MoE routing
- `generative.py`: linear autoencoders, VAEs (ELBO/reparameterization), toy GANs, forward/reverse DDPM diffusion steps, Bayes classifier risk
- `retrieval.py`: BM25 ranking, dense/hybrid RRF retrieval, RAG token-budget packing, LoRA/QLoRA memory, int8/int4 quantization, tool routing, distillation

## Must Not Do
- Never duplicate canonical activations (`sigmoid`, `softmax`, `gelu`, `layer_norm` live only in `neural.py`); never call external APIs or implement teaching copy.
