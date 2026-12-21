# Metadata Governance and Provenance

Reliable knowledge systems depend on structured metadata to explain where each document came from, when it was last modified, and whether its contents have changed.

## Essential Document Metadata
Every ingested record should capture:
- A stable identifier derived from content hashing (`SHA-256`) or a canonical URI.
- The source path and document format (`.md`, `.txt`, `.pdf`).
- Modification timestamps stored in ISO-8601 UTC format.
- Basic quantitative stats such as byte size and word count.

## Deduplication
When multiple copies of the same document live in different folders, hashing normalized text lets the ingestion pipeline skip exact duplicates before generating embeddings. This reduces storage overhead and prevents redundant passages from crowding out diverse results in top-k retrieval.

## Auditability
Preserving source paths and chunk offsets ensures every answer returned by a retrieval-augmented generation (RAG) pipeline can be traced back to its exact originating passage.
