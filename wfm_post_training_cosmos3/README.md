# WFM Post-Training (Cosmos 3 Transfer-Auto)

Training-side code for Cosmos 3 Transfer-Auto post-training on Lilypad. The
applied3 workload config is
`adp/services/wfm/lilypad_workload_configs/cosmos3_transfer_auto_post_training.yaml`.
It uses the same config keys as the Cosmos 2.5 workload
(`cosmos-transfer2.5/wfm_post_training/`).

## Bundle builder (`build_bundle.py`)

`build_training_bundle(BuildRequest(...))` runs on the training worker before
training. It:

1. Reads the conditioning batch's mapping file
   `finetuning_datasets/<flyte_job_id>/<conditioning_batch_id>.txt` (two lines
   per segment: the `SDS_COSMOS3` WSM bundle and the
   `SDS_COSMOS3_TRAINING_INPUTS` bundle) and both bundles' `manifest.json`.
2. Takes the shared camera fps and LiDAR fps and each clip's frame count from
   the training-inputs manifests. Clips can have different frame counts.
3. Downloads, per segment, the 7 RGB mp4 (`rgb/sds/<segment_id>/<SDS camera>.mp4`,
   used as stored), the 7 WSM mp4, the 2 LiDAR range-map tars and the 7 captions
   at the run's `caption_version`, into `<work_dir>/inputs/`.
4. Wraps each caption as `caption_structured` with one chunk
   `chunk_0_<frame_count>` for that clip, and writes `index.jsonl`.
5. Runs NVIDIA's `auto_bundle` with `--hardlink` and `--resize-mode <mode>`
   into `<work_dir>/bundle/`.
6. Writes `contract.json` into the bundle and uploads `index.jsonl`,
   `contract.json`, `manifest.json` and `samples.json` to
   `<output_prefix>/bundle/`. Uniform bundles record `frames_per_clip` as an
   integer; mixed bundles set it to `null` and record `frames_by_segment`.

A missing file or a failed check raises `BundleCheckError` (`check <name> failed
for segment <id>: <reason>`) and stops the run. No segment is skipped.

| Check                    | Rule                                                                                                         |
| ------------------------ | ------------------------------------------------------------------------------------------------------------ |
| `files_present`          | every file of every segment in the mapping file downloads                                                    |
| `captions_present`       | each caption JSON has a non-empty `caption`                                                                  |
| `caption_camera_matches` | each caption's `camera` equals its SDS camera folder                                                         |
| `mp4_rate`               | each RGB and WSM mp4 stores the contract's camera fps                                                        |
| `stratum`                | the 7 RGB heights are equal and 480 or 720 (auto_bundle's resolution groups)                                 |
| `same_rates_in_dataset`  | all training-inputs manifests have the same positive integer camera and LiDAR rates                          |
| `frame_count`            | each training-inputs manifest has a positive integer frame count                                             |
| `manifest_lidar_fps`     | `lidar_fps` in the bundle `manifest.json` equals the contract's LiDAR fps                                    |
| `manifest_resize_mode`   | `resize_mode` in the bundle `manifest.json` equals the contract's resize mode (`center_crop` when omitted)   |
| `recipe_lidar_fps`       | the training recipe's `lidar_fps` equals the contract's (`check_recipe_lidar_fps`, called by the entrypoint) |

Retry: if `<work_dir>/bundle/contract.json` equals the contract this run would
write, the bundle is reused (nothing is downloaded or rebuilt; the checks run
again). Otherwise `inputs/` and `bundle/` are deleted and rebuilt. Files in
`inputs/` are never changed after `auto_bundle` runs, because the bundle files
are hard links to them.

`auto_bundle` is in `cosmos_framework.data.generator.local_simulation`, which is
in NVIDIA's release after 2026-07-20. The training image must be built from a
framework version that has it.

## Training entrypoint (`lilypad_post_training_entrypoint.py`)

`run(config)` is the workload's `entrypoint_fn`. On the GPU worker it:

1. Downloads the model assets (`checkpoint_bucket`/`checkpoint_key`) to
   `/tmp/wfm_worker_cache/checkpoints/<bucket>/<key>/`, once per worker.
2. Builds the training bundle (`build_training_bundle`) in
   `/tmp/wfm_worker_cache/post_training/<run>/dataset/`, with the assets'
   `text_tokenizer/`.
3. Runs `check_recipe_lidar_fps` against NVIDIA's phase-4 `model.config.lidar_fps`.
4. Runs `torchrun -m cosmos_framework.scripts.train_experiment` with
   `experiment=transfer_auto_phase4` as a direct fine-tune from the released
   weights: `checkpoint.load_path=<assets>/dcp`, `load_training_state=False`,
   `keys_not_to_resume=[]`, `keys_to_skip_loading=[net_ema.]`,
   `ema.iteration_shift=0`, synchronous checkpoint saves.
5. Uploads each saved checkpoint to `<output_prefix>/checkpoints/iter_*/`,
   deletes older local ones, and writes `succeed.txt`. On failure it uploads
   `_debug/console.log` and writes `failed.txt`.

| Config key                                                      | Training setting                                                                                                                                   |
| --------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| `num_gpus`                                                      | total GPUs across all nodes (default 8); when `num_gpus > gpus_per_node`, launches multi-node `torchrun` via a `STRICT_SPREAD` Ray placement group |
| `gpus_per_node`                                                 | GPUs per node (default 8); sets `torchrun --nproc-per-node` for multi-node runs                                                                    |
| `master_port`                                                   | rendezvous port on node 0 (default 12341)                                                                                                          |
| `context_parallel_size`                                         | `model_parallel.context_parallel_size` and `model.config.parallelism.context_parallel_shard_degree` (default `nproc_per_node`)                     |
| `fsdp_shard_size`                                               | `model.config.parallelism.data_parallel_shard_degree` (default `nproc_per_node`, giving HSDP across nodes unless explicitly set to `num_gpus`)     |
| `max_iter`, `save_iter`                                         | `trainer.max_iter`, `checkpoint.save_iter`                                                                                                         |
| `grad_accum_iter`, `warmup_steps`, `learning_rate`, `clip_norm` | `trainer.grad_accum_iter`, `scheduler.warm_up_steps=[N]`, `optimizer.lr`, `trainer.callbacks.grad_clip.clip_norm`; the recipe value when unset     |
| `resume_from_oci`                                               | download the newest `checkpoints/iter_*` of this `output_prefix`; the trainer resumes its full state                                               |
| `dcp_async_save`                                                | `checkpoint.dcp_async_mode_enabled` (default false)                                                                                                |
| `extra_overrides`                                               | optional list of raw Hydra override strings appended to `train_experiment`                                                                         |
| `resize_mode`                                                   | spatial resize rule passed to `auto_bundle --resize-mode` (`center_crop` default, or `direct_resize` to keep full camera FOV without cropping)     |
| `sample_every_n`                                                | not used; the recipe has no validation sampling                                                                                                    |

The bundle's resolution groups decide the data streams. Phase 4 mixes
`joint_480` (0.6) and `joint_720` (0.4); a bundle with only one group keeps
that stream at ratio 1.0 and removes the other.

Not done here: export to Hugging Face format and model registration.

## Training model assets (`model_assets.py`)

Training loads a DCP checkpoint, not the Hugging Face snapshot inference uses.
`model_assets` builds one folder per checkpoint revision and uploads it to
`checkpoints/cosmos3-transfer-auto-dcp/<revision>/` (the workload config's
`checkpoint_key`):

| Path                                            | Used as                          | Source                                                                              |
| ----------------------------------------------- | -------------------------------- | ----------------------------------------------------------------------------------- |
| `dcp/model/`                                    | `checkpoint.load_path`           | `convert_model_to_dcp` over the HF snapshot; regular weights only (`net.*`), no EMA |
| `lidar_vae/diffusion_pytorch_model.safetensors` | `COSMOS_TRANSFER_AUTO_LIDAR_VAE` | the same HF snapshot                                                                |
| `text_tokenizer/`                               | `auto_bundle --tokenizer`        | the same HF snapshot                                                                |
| `wan2.2_vae/Wan2.2_VAE.pth`                     | `COSMOS_TRANSFER_AUTO_VIDEO_VAE` | `Wan-AI/Wan2.2-TI2V-5B`                                                             |
| `assets.json`                                   | completion marker, uploaded last | where each part came from                                                           |

Run it once per revision on a machine with about 40 GB of free RAM (CPU only):

```bash
python -m wfm_post_training_cosmos3.model_assets \
  --hf-snapshot <hf cache>/models--nvidia--Cosmos3-Nano-Transfer-Auto/snapshots/<revision> \
  --wan-vae <hf cache>/models--Wan-AI--Wan2.2-TI2V-5B/snapshots/<revision>/Wan2.2_VAE.pth \
  --work-dir <local folder> --bucket sensor-sim-wfm
```

For revision `ac871d0981046cfd3e7bf99e57c449520b1f28c3` the conversion took 45 s
and 36 GB of RAM; the folder is 32 GB (DCP 29 GB in bfloat16).

## Tests

```bash
python -m pytest wfm_post_training_cosmos3
```

## Building the post-training image

Build from the repository root with CUDA 12.8 (`cu128-train`, supports both
A100 and B200) and `INSTALL_APEX=0` (apex is optional):

```bash
COMMIT=$(git rev-parse HEAD)
TREE=$(git rev-parse HEAD^{tree})
TS=$(date -u +%Y-%m-%dT%H:%M:%SZ)
docker build \
  --build-arg CUDA_VERSION=12.8.1 \
  --build-arg BASE_IMAGE=nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04 \
  --build-arg INSTALL_APEX=0 \
  --build-arg SOURCE_COMMIT="$COMMIT" \
  --build-arg SOURCE_TREE="$TREE" \
  --build-arg SOURCE_DIRTY=0 \
  --build-arg BUILD_TIMESTAMP="$TS" \
  -t us-phoenix-1.ocir.io/idskhu5vqvtl/lilypad/sds:cosmos3_transfer_auto_post_training_v0.0.3 \
  .
```
