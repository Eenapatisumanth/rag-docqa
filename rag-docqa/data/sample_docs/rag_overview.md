# Retrieval-Augmented Generation

Retrieval-augmented generation, usually shortened to RAG, combines a search system with a language model. Instead of relying only on what the model memorised during training, the system first looks up relevant passages from an external knowledge base and then passes them to the model as context. This reduces hallucination and lets the system answer questions about private or recent documents.

A typical RAG pipeline has an offline indexing stage and an online query stage. During indexing, documents are split into chunks, each chunk is converted into a dense vector by an embedding model, and the vectors are stored in a vector database such as FAISS, Chroma or pgvector. During querying, the user question is embedded with the same model and the nearest chunks are retrieved by cosine similarity.

Chunk size is an important hyperparameter. Small chunks give precise matches but can lose surrounding context, while large chunks keep context but dilute the embedding. A common starting point is 300 to 800 characters with an overlap of 10 to 20 percent between neighbouring chunks.

Dense retrieval struggles with exact keywords such as product codes, error messages and rare names. Sparse retrieval with BM25 handles these well. Hybrid search runs both retrievers and merges the ranked lists, most often with Reciprocal Rank Fusion, which adds one over sixty plus the rank for every list a document appears in.

A reranker is a second, slower model applied only to the top candidates. Cross-encoders read the question and the passage together, so they judge relevance more accurately than bi-encoders, at the cost of higher latency.
