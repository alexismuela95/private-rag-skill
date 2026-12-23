# Technical detail

This document explains how each part works and why it was chosen. The [front page](../README.md) explains what the system is for.

## Steps

![The documents of each level have their own index. A search of the team opens the public and team indexes, but not the one of the engineers](../images/how-it-works.png)

1. **Chunking.** The documents are divided into chunks by heading or by page, so that each one contains a single subject and can be cited.
2. **Embeddings.** A language model turns each chunk into 768 numbers that represent its meaning. Texts with a similar meaning have similar numbers, even in different languages.
3. **Access control.** Each level has its own index. The permissions are applied before the search, not to its results.
4. **Hybrid search.** The question is compared by meaning (embeddings) and by words (BM25), and the two lists are combined.
5. **Generation.** The best chunks are given to the language model, with the instruction to answer only with them and to cite them.

## What an embedding does

![A question in Spanish about the speed in the pit lane is compared with the chunks in English. The most similar one, with 0.50, is the rule of the pit lane speed](../images/embeddings.png)

The question and the rule do not share any word, so a search by words finds nothing, while the search by meaning places the rule first. However, the difference with the second chunk is small, 0.50 and 0.47. For this reason, three chunks are given to the language model and not only one.

## Text and numbers are stored separately

![A document is divided in two layers: the text, searched by meaning and words, and a table with the exact values. The language model receives both, with the source](../images/text-and-numbers.png)

For the embeddings, "24.5 degrees" and "25.4 degrees" are almost the same text, with a similarity of 0.94, although the difference is important in a technical document. For this reason, only the text is searched by meaning, while the key numbers are stored in a table with their unit and their source, and are read with an exact query. The table is a file in the simple version, and a PostgreSQL table when there are several users:

```bash
python skills/private-rag/scripts/rag.py facts examples/f1 "front wing" --as engineer
```

```text
angle, front wing: 24.5 degrees   <- engineer/car-setup.md#Wings
```

When a search finds a chunk, its exact values are added and given to the language model. The index is not built if a value is not written in its source. The table has the same permissions as the text, also in PostgreSQL.

## Technical decisions

The similarities of this page can be repeated with [`experiments/embedding_checks.py`](../experiments/embedding_checks.py).

| Decision | Choice | Reason |
|---|---|---|
| **Size of the chunks** | One section or page. If it has more than 220 words, it is divided with an overlap of 40 | The model reads up to 512 tokens. The overlap keeps an idea that falls on the cut |
| **Context of the chunk** | The heading is included in the embedding | A short text such as "It loses 0.05 seconds per lap" does not say which tyre it is. With its title, the similarity with the question went from 0.35 to 0.63 |
| **Embedding model** | `paraphrase-multilingual-mpnet-base-v2`, run locally | It works in several languages, and the documents do not leave the computer |
| **Vector search** | Exact cosine similarity, without an approximate index | It is fast enough for some tens of thousands of chunks and does not lose results. The [test](vector-index.md) shows what happened with HNSW and permissions |
| **Combination** | Reciprocal Rank Fusion | The scores of BM25 and the embeddings have different scales. The positions can be added, the scores cannot |
| **Permissions** | Filter before the search | If the results are filtered afterwards, a restricted chunk can already have influenced the order |
| **Instructions inside a document** | The prompt declares that the sources are data | It reduces the risk of prompt injection, but does not eliminate it |

## Golden questions

A golden question has a known answer and the exact place where it is found. The questions are written before the first measurement and are not changed to improve the result. In this way, each change in the system can be compared with the previous one.

I learned their value in an earlier project, a search system for a report of 22 pages on the mining sector. With the first five questions, the combined search was always right. However, with ten questions it found the right page in seven, compared with four by words and three by meaning, which shows that five questions were not enough to evaluate it.

The set also includes questions that the documents do not answer, where the right answer is to say so. The measure is the recall at 3: how many times the right chunk is among the first three results.

## Results

![Each square is a question. By words: 5 of 15 with different words, 0 of 6 in Spanish and 5 of 5 codes. By meaning: 13, 6 and 3. Both together: 11, 6 and 5](../images/search-results.png)

- **Each method fails in a different place.** The documents are in English, so the search by words does not find the questions in Spanish. The search by meaning loses two of the five codes.
- **The combination is not better in everything.** It has the same total as the search by meaning, 22 of 26. It was chosen because it finds all the codes, which are common in technical documents.
- **No restricted content was found.** The 16 questions about restricted documents were asked by readers without permission, 24 attempts in total. All the chunks that they received belonged to their levels.

## Limitations

- **The example is small.** It has 44 chunks, and its questions were written for this project. The results do not predict the quality with other documents.
- **With files, `--as` does not verify who is asking.** Each person should receive only the folders of their levels. PostgreSQL verifies the user.
- **It does not know which version is in force.** If two versions of a document are in the folder, both are found. The old one should be removed.
- **The chunks found are given to a language model.** If it is an external service, they leave the computer.
- **There is no reranking.** A second model that orders the results again could improve them, but it has not been tested here.
- **Scanned PDF files** need OCR before they are added.
- **Reciprocal Rank Fusion has a cost.** If only one method finds the right chunk, the other can lower its position. In one question it went from 14 to 28.
- **Large tables of numbers** can be partly left out of the search by meaning. The search by words covers them.
