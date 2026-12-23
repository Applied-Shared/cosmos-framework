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
