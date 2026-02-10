# PyTorch Notes

PyTorch is a deep learning framework that provides tensors, autograd, and neural network modules.
A common approach for fast text retrieval is a bi-encoder.

A bi-encoder embeds a query and a passage independently into the same vector space.
Retrieval is done by nearest neighbor search using cosine similarity or dot product.

InfoNCE is a contrastive objective that pushes matching query-passage pairs together
and pushes mismatched pairs apart, often using in-batch negatives.

