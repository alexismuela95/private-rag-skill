# Effect of a vector index on permissions

In PostgreSQL, an approximate index (HNSW) makes the search by meaning faster. However, it selects the nearest vectors first, and the permissions are applied afterwards. If the nearest ones are restricted, they are removed and the reader receives fewer results, without any warning.

![Average results received when 10 are requested: 10 with the exact search, 0.5 with the HNSW index and 10 with the iterative scan](../images/vector-index.png)

In a test with 20,000 random vectors, the reader could see 1 % of them and requested 10 results. With the index, the average was 0.5. No restricted content was shown, but almost all the permitted results were lost.

Since version 0.8, pgvector has an option that continues the search until it has enough results:

```sql
SET hnsw.iterative_scan = strict_order;
```

This project uses the exact search, which is sufficient for some tens of thousands of chunks. The test can be repeated with [`experiments/filtered_index.py`](../experiments/filtered_index.py), and its results are in [`experiments/filtered_index.csv`](../experiments/filtered_index.csv).
