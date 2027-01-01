# Storing chunks in Qdrant

For developers who build Looma's search index. After reading this, you can start Qdrant, store an embedding run in it,
and look at the result. The steps before this one are in [chunk-index-pipeline.md](chunk-index-pipeline.md).

Last verified: 2026-11-30 on branch `feature/qdrant-chunk-index` (based on 773a5928)

## Why Qdrant

The embedding step only writes files. Qdrant is a vector database: it keeps each vector together with its chunk, and
finds the vectors closest in meaning to a question.

```text
dataset.jsonl / pages.jsonl ─► chunk ─► embed ─► index_chunks ─► Qdrant
                                                 (this page)
```

## Set up Qdrant

Qdrant runs in Docker; there is nothing else to install on the server side. You need Docker with Compose. The Python
client (`qdrant-client`) is in `requirements.txt`; `make setup-host` installs it into `env`.

1. Start Looma-II. Its compose file creates the `loomanet` network that Qdrant joins. (Without Looma-II on the machine,
   run `docker network create loomanet` instead. Don't do that if you use Looma-II: Compose may refuse a network it did
   not create.)

2. Start Qdrant, from the Looma-AI folder. A warning that `OPENAI_API_KEY` is not set can be ignored:

   ```bash
   docker compose up -d looma-qdrant
   ```

3. Check it. This should print a title and a version:

   ```bash
   curl http://localhost:46333/
   ```

| | |
|---|---|
| URL from your machine | `http://localhost:46333` |
| URL from another container | `http://looma-qdrant:6333` |
| Dashboard | `http://localhost:46333/dashboard` |
| Data on disk | `data/qdrant` (gitignored; it survives a restart) |
| Stop, start | `docker compose stop looma-qdrant`, `docker compose start looma-qdrant` |

The port has no password and is open on every network interface. Use it on a trusted network only.

## Store a run

Dry run (checks the run and the collection, writes nothing):

```bash
env/bin/python -m appai.cli.index_chunks --vectors data/vectors/<run>
```

Add `--write` to store it.

| Option | Default | Meaning |
|---|---|---|
| `--vectors` | required | Run folder of `appai.cli.embed_chunks`. |
| `--store` | `qdrant` | The vector database to write to: `qdrant`, or one under test ([vector-stores.md](vector-stores.md)). |
| `--url` | the store's own; for Qdrant `QDRANT_URL`, else `http://localhost:46333` | The address of the database. For the ones under test, a folder: `.data/vector-stores/<store>`. |
| `--write` | off | Store the points, then read every one back and compare it. |
| `--delete-stale` | off | With `--write`: also delete old points of the same items that this run no longer has. |

Exit codes: `0` done; `1` the run or the stored points failed a check; `2` a setting is wrong or Qdrant can't be
reached.

## What is stored

One collection per kind and exact model: `chunks-<kind>-<model>-<revision>`, for example
`chunks-video-mpnet-e8c3b32e`. Vectors of different models can't be compared, so they never share a collection. The
distance is cosine. The prototype's `activities` collection is not used.

One point per chunk:

```json
{
  "id": "bafaa673-9a94-5e0e-b717-6e705c50268b",
  "vector": [-0.026, 0.022, "... 768 numbers for mpnet, 384 for e5-small"],
  "payload": {"title": "What Is Epigenetics", "chunk_no": 2, "ch_id": ["10S04"], "text": "So how does that work? ..."}
}
```

`id` is the `chunk_id`, `vector` is the chunk's row of `vectors.npy`, and `payload` is the whole chunk, unchanged (the
example is shortened and its numbers are only an illustration).

## Running it again

- **Same run:** points are replaced, not duplicated.
- **Only metadata changed** (grade, chapter): text and `chunk_id` stay the same. Chunk, embed and store again; the new
  payload replaces the old one, including fields that were removed.
- **Text or splitting changed:** the new chunks get new ids, so the old ones stay and would show up in search. The
  command warns about them; add `--delete-stale` to remove them.
- **An item was removed from the dataset:** its points are not found by `--delete-stale`, which only looks at items in
  the run. Delete them by `item_id` yourself.

## Look at the result

Open the dashboard and choose the collection, or:

```bash
C=http://localhost:46333/collections/chunks-video-mpnet-e8c3b32e
curl -s $C | python3 -m json.tool                                    # settings and points_count
curl -s -X POST $C/points/scroll -H 'Content-Type: application/json' \
  -d '{"limit": 1, "with_payload": true, "with_vector": true}' | python3 -m json.tool --no-ensure-ascii   # one chunk
```

## Checked results (2026-11-30, dev machine)

Qdrant 1.20.0, qdrant-client 1.12.1. 216 video chunks (Class 10 heredity captions, mpnet) were stored and read back
equal. Storing them twice left 216 points. Replacing metadata, deleting stale points, a changed stored payload or
vector, a wrong vector size, and changed run files were each tried on a throwaway collection or a copy.

## Using another database

Indexing, search and the golden evaluation don't call Qdrant directly. They call a `VectorStore`
(`appai/common/stores/base.py`), and Qdrant is one version of it:

```text
index_chunks, search, eval_golden ─► VectorStore ─► QdrantStore ─► Qdrant
```

Zvec, LanceDB and SQLite are being compared with Qdrant this way: [vector-stores.md](vector-stores.md).

To add a database:

1. Write its `VectorStore` class in a new file in `appai/common/stores/`. Python refuses a class that misses an
   operation. Scores must be cosine similarity (higher is closer), so convert them if the database returns a distance.
   `default_url()` is the address used without `--url`.
2. Add one line to `STORES` in `appai/common/stores/__init__.py`: the name, and the module and class as text. The
   database's package is then imported only when `--store <name>` picks it, in `index_chunks` and `eval_golden`.
3. Store the same embedding runs in it with `index_chunks`. Nothing is chunked or embedded again.

The Search page, `search_chunks`, `eval_trust` and `publish_index` always use Qdrant.

## Known limits

- PDF runs and e5-small were not tried here.
- The Streamlit search page still reads `activities`; nothing searches these collections yet. Search must embed its
  question with `load_embeddings()` and the same model.
- No payload indexes yet. Add them with the filters that need them.
- `indexed_vectors_count` is 0 for a small collection; Qdrant then compares every vector, so search still works.
- If writing stops halfway, some points are old and some new. Run the same command again.
- The compose file uses `qdrant/qdrant:latest`, so the server version can change when the image is pulled.
