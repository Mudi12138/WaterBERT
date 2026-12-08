# WaterBERT

Language models, a knowledge graph and a hybrid retrieval system for water- and
wastewater-treatment research literature.

## Public resources

The retrieval code, model weights and WaterKG data can be accessed without an account.

| Component | What it provides | Download or documentation |
|---|---|---|
| **WaterBERT** | SciBERT further pretrained on water-treatment literature | [Model weights](https://huggingface.co/Mudi12137/WaterBERT) · [Model card](models/WaterBERT) |
| **WaterBERT-NER** | Named-entity recognition for six entity types | [Model weights](https://huggingface.co/Mudi12137/WaterBERT-NER) · [Model card](models/WaterBERT-NER) |
| **WaterBERT-RE** | Relation classification for `removes`, `removal_rate` and `has`, used to build WaterKG | [Model weights](https://huggingface.co/Mudi12137/WaterBERT-RE) · [Model card](models/WaterBERT-RE) |
| **WaterBERT-RE-v1** | First-generation model for five finer-grained relation types | [Model weights](https://huggingface.co/Mudi12137/WaterBERT-RE-v1) · [Model card](models/WaterBERT-RE-v1) |
| **WaterKG** | 118,131 entities, 672,380 papers, 4.1 M entity–paper links and 0.9 M relation-evidence records | [Full dataset](https://huggingface.co/datasets/Mudi12137/WaterKG) · [Browse entities](https://huggingface.co/datasets/Mudi12137/WaterKG/viewer/entities/train) · [Graph schema](graph/README.md) |
| **WaterKERS** | Hybrid literature retrieval using the entity graph and dense BGE embeddings | [Source code and setup](retrieval/) |

Entity types: `Pollutant`, `Wastewater_Treatment_Process`, `Reactor`, `Treatment_Parameter`,
`Microorganism`, `Dosed_Material`.

## Quick start

### Run WaterBERT-NER and WaterBERT-RE locally

These examples run on a CPU with no API key. The checkpoints are downloaded on first use.

```bash
python -m pip install torch transformers
```

```python
from transformers import pipeline

ner = pipeline(
    "token-classification",
    model="Mudi12137/WaterBERT-NER",
    aggregation_strategy="simple",
    device=-1,
)
text = "Ozonation effectively removed carbamazepine from secondary effluent."
for entity in ner(text):
    span = text[entity["start"]:entity["end"]]
    print(span, entity["entity_group"])

re = pipeline("text-classification", model="Mudi12137/WaterBERT-RE", device=-1)
marked = "[E1_WTP]Ozonation[/E1_WTP] effectively removed [E2_POL]carbamazepine[/E2_POL] from secondary effluent."
print(re(marked)[0]["label"])
```

The output shows two entity spans and the predicted relation between them.

```text
Ozonation Wastewater_Treatment_Process
carbamazepine Pollutant
removes
```

See the [WaterBERT-RE model card](models/WaterBERT-RE) for the entity markers and supported pairs.

### Inspect WaterKG

Browse the [entity table](https://huggingface.co/datasets/Mudi12137/WaterKG/viewer/entities/train)
and [relation table](https://huggingface.co/datasets/Mudi12137/WaterKG/viewer/relations/train)
in your browser, or open the [small CSV samples](graph/sample/) on GitHub.

The following steps download and load the complete entity and relation tables locally.

```bash
python -m pip install huggingface_hub pandas pyarrow
```

```python
import pandas as pd
from huggingface_hub import hf_hub_download

dataset = "Mudi12137/WaterKG"
entities = pd.read_parquet(hf_hub_download(dataset, "parquet/entities.parquet", repo_type="dataset"))
relations = pd.read_parquet(hf_hub_download(dataset, "parquet/relations.parquet", repo_type="dataset"))
print(entities[["entity_id", "name", "entity_type"]].head())
print(relations[["head_entity_id", "relation_type", "tail_entity_id", "n_papers"]].head())
```

See the [graph documentation](graph/README.md) for the table schema, the complete data
release and Neo4j import instructions.

### Run WaterKERS locally

WaterKERS is available as a command-line application. It uses Python, SQLite with FTS5,
the released WaterKG Parquet tables and paper embeddings, and the `BAAI/bge-large-en-v1.5`
query encoder. It runs on a CPU or a CUDA-capable GPU. Allow disk space for the graph files,
the query encoder and the SQLite store.

```bash
git clone https://github.com/Mudi12138/WaterBERT.git
cd WaterBERT
python -m pip install -e retrieval/ huggingface_hub
python -c "from huggingface_hub import snapshot_download; snapshot_download('Mudi12137/WaterKG', repo_type='dataset', local_dir='WaterKG/graph', allow_patterns=['parquet/*', 'vectors/*'])"
python -m waterkg_retrieval build --graph-dir WaterKG/graph --out waterkg.sqlite
```

For a new query, set `WATERKG_LLM_API_KEY` to your OpenAI-compatible API key. The default
query planner is `gpt-5-mini`. The search returns ranked paper IDs with DOI, year and journal.

```bash
python -m waterkg_retrieval search "Which studies removed both nitrate and phosphate in a single biological reactor?" --store waterkg.sqlite --vectors WaterKG/graph/vectors --device cpu
```

A previously saved query plan can be replayed without API calls using `--plan plan.json`.
See the [retrieval documentation](retrieval/README.md) for API configuration and plan replay.

### Update WaterKG with new literature

1. Collect new water-treatment abstracts and check their DOIs against the existing `papers`
   table to avoid adding duplicate records. Use WaterBERT-NER to extract mentions and
   WaterBERT-RE to classify marked entity pairs.
2. Link extracted entities to existing canonical IDs using the entity and alias tables. Assign
   IDs and taxonomy categories to new entities as applicable. Add the new papers, mentions,
   entity–paper links and relation evidence, then recompute affected edge counts using the
   [WaterKG schema](graph/README.md).
3. To search the updated graph with WaterKERS, encode the new titles and abstracts using the
   same BGE model, update the vector-to-paper row mapping, and run the `build` command above on
   the updated Parquet tables with a new SQLite output path.

## Repository layout

```
models/      model cards (weights are on Hugging Face)
graph/       graph documentation, Neo4j scripts and small CSV samples
retrieval/   the waterkg-retrieval Python package
```

## Data and licenses

- Code and models: Apache-2.0 ([LICENSE](LICENSE)); the models inherit SciBERT's Apache-2.0.
- Graph data and embeddings: CC BY 4.0.
- No titles, abstracts or author lists are redistributed. Papers are identified by an
  anonymous release id plus DOI, year and journal. The paper embeddings were computed from
  titles and abstracts; they cannot be decoded back into the text, but embedding-inversion
  research shows that partial reconstruction is possible in principle.

## Citation

If you use these resources, please cite the paper (see [CITATION.cff](CITATION.cff)).
