# MiniLM encoder

The [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) tokenizer and ONNX model_quint8_avx2.onnx are unmodified upstream files under the [Apache 2.0 license](LICENSE.txt). The revision file pins the source. The 384-dimensional normalized vectors in catalog.npy and the ordering in order.json are generated locally from the repository's 377 individual test solutions.

After a catalog change run `python -m shl_service.semantic` from the project root and commit both generated files. No model hub or embedding service request is made during inference.
