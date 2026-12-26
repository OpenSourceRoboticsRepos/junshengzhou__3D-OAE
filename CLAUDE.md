# CLAUDE.md

Guidance for Claude Code (claude.ai/code) in this repository.

## What it is

Official PyTorch code of *3D-OAE: Occlusion Auto-Encoders for Self-Supervised Learning on Point
Clouds* (ICRA 2024). A Transformer auto-encoder is trained on ShapeNet with most patches occluded;
the encoder is then used for linear SVM, classification (ModelNet40, ScanObjectNN), few-shot
learning, part segmentation (ShapeNetPart) and completion (PCN). The code derives from Point-BERT.

## Entry points

| Script | Task | Test mode |
| --- | --- | --- |
| `main_OAE.py` | pretraining; classification with `--finetune_model` | `--test --ckpts FILE` (classification only) |
| `main_OAE_seg.py` | ShapeNetPart | `--test --ckpts FILE` |
| `main_OAE_pcn.py` | PCN completion | `--test --ckpts FILE` |

Runners are in `tools/runner_OAE_*.py`, models in `models/Point_OAE*.py`, data sets in `datasets/`,
configurations in `cfgs/`. Extensions: `extensions/chamfer_dist`, `extensions/emd`,
`pointnet2_ops`, `knn_cuda`.

Things to know:

- The linear SVM (`runner_OAE_pretrain.validate`) is reached only from the training loop.
- `test()` for classification prints the plain accuracy and then the best of nine votings, chosen
  on the test set.
- `main_OAE_seg.py --test` loads the checkpoint with `strict=False` and needs a `visuals_seg/`
  folder; the data path in `datasets/ShapeNetPart.py` is the literal `PATH/shapenetpart/...`.
- `compute_overall_iou` skips parts that are absent from the ground truth, also when they were
  predicted. This differs from the usual ShapeNetPart mIoU.

## Docker

`Dockerfile`: Ubuntu 20.04, Python 3.8, PyTorch 1.10.2 + CUDA 11.3 (last release with `THC/THC.h`),
extensions built in a separate stage for Pascal to Ampere. Build and run commands are in its header.

- `docker/run_demo.sh [prepare|cls|svm|seg|summary]`: steps; works in a temporary copy of the repository
- `docker/eval/fetch_data.py`: checkpoints and data
- `docker/eval/make_modelnet_train.py`: rebuilds the 8192-point ModelNet40 training file
- `docker/eval/run_authors.py`: runs the authors' test code and saves predictions and features
- `docker/eval/summary.py`: recomputes the scores independently, prints `[demo] RESULT`
- `docker/knn_cuda/`: exact search that replaces the KNN_CUDA wheel, which is no longer online

No network is trained by the demo.
