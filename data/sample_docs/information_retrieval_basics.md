# Information Retrieval Basics

Information retrieval (IR) is the systematic process of finding relevant unstructured material—usually text documents—that satisfies an information need within a large collection.

## Lexical vs. Semantic Retrieval
Lexical retrieval methods such as **BM25** match exact tokens and weigh terms by frequency and inverse document frequency. They excel when users search for identifiers, product codes, acronyms, or exact phrases.

Semantic retrieval maps text into dense vector embeddings so that conceptually similar passages sit close together in vector space. It handles paraphrases, synonyms, and natural-language questions even when exact keywords do not overlap.

## Hybrid Retrieval
Combining lexical BM25 scores with semantic cosine similarity reduces blind spots in either approach. A practical baseline normalizes both score distributions and computes a weighted linear combination or applies Reciprocal Rank Fusion (RRF).

## Evaluation Metrics
Core offline metrics include:
- **Hit@k:** Whether at least one relevant document appears in the top `k` results.
- **Precision@k:** Fraction of the top `k` retrieved documents that are relevant.
- **MRR (Mean Reciprocal Rank):** Average of `1 / rank` of the first relevant result across queries.
