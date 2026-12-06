# Transformers and Attention

The transformer architecture was introduced in the 2017 paper "Attention Is All You Need". It replaced recurrence with self-attention, which allows every token in a sequence to look at every other token in a single step. This makes training highly parallel on GPUs.

Scaled dot-product attention computes queries, keys and values from the input. The attention weights are the softmax of the query-key dot products divided by the square root of the key dimension. Dividing by the square root keeps the dot products from growing too large, which would push the softmax into regions with tiny gradients.

Multi-head attention runs several attention operations in parallel with different learned projections, so each head can focus on a different kind of relationship such as syntax or coreference. The outputs of the heads are concatenated and projected back to the model dimension.

Because attention has no built-in notion of order, transformers add positional information. The original paper used fixed sinusoidal positional encodings, while GPT models learn a positional embedding table. Newer models often use rotary position embeddings, known as RoPE.

Decoder-only models such as GPT use a causal mask so that a token can only attend to earlier tokens. This makes them suitable for next-token prediction. Encoder-only models such as BERT see the whole sentence and are trained with masked language modelling, which makes them strong for classification and named entity recognition.
