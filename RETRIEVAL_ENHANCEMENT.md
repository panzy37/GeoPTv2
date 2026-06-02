# GeoPT Retrieval Enhancement

This repository now supports geometry retrieval enhancement adapted from the external GeoPT variant.

Two optional components are available:

- `retrieval prior`
  - build a train-set retrieval index from geometry statistics or frozen hidden embeddings
  - retrieve top-k similar cases for each query case
  - bias either `cond` or the prompt field `v(x)` before the normal GeoPT forward pass

- `retrieval adapter`
  - encode retrieved demo cases into compact demo tokens
  - cross-attend the first hidden field to those demo tokens inside `Transolver`

## Recommended First Pass

The remote experiment note was stronger for `Topk=1 retrieval prior` than for the retrieval adapter itself.
For that reason, the four default scripts added in this local repo enable:

- `--use_retrieval_prior 1`
- `--retrieval_topk 1`
- `--retrieval_embed geom_stat`
- `--retrieval_fuse cond_bias`

## Main Files

- [utils/retrieval_index.py](/Users/pan/Desktop/GeoPT/utils/retrieval_index.py)
- [utils/retrieval_prior.py](/Users/pan/Desktop/GeoPT/utils/retrieval_prior.py)
- [models/retrieval_adapter.py](/Users/pan/Desktop/GeoPT/models/retrieval_adapter.py)
- [models/Transolver.py](/Users/pan/Desktop/GeoPT/models/Transolver.py)
- [exp/GeoPT_finetune.py](/Users/pan/Desktop/GeoPT/exp/GeoPT_finetune.py)

## Added Scripts

- [GeoPT_nasa_retrieval.sh](/Users/pan/Desktop/GeoPT/scripts/finetune/GeoPT_nasa_retrieval.sh)
- [GeoPT_dtchull_retrieval.sh](/Users/pan/Desktop/GeoPT/scripts/finetune/GeoPT_dtchull_retrieval.sh)
- [GeoPT_craft_surface_retrieval.sh](/Users/pan/Desktop/GeoPT/scripts/finetune/GeoPT_craft_surface_retrieval.sh)
- [GeoPT_crash_retrieval.sh](/Users/pan/Desktop/GeoPT/scripts/finetune/GeoPT_crash_retrieval.sh)

## Notes

- Pretraining is unchanged.
- Existing fine-tuning scripts remain valid when retrieval flags stay off.
- Retrieval index files are cached under `./retrieval_index/*.pt` when `retrieval_index_path` is set.
- The first local implementation supports `retrieval_adapter_mode=point_hidden` only.
