# vlfm+gs Reproduction Status

This repository is an isolated experiment copy of `project/vlfm`.

## Repository Layout

- Python imports intentionally remain under the `vlfm` package name so Hydra, Habitat policy registration, and existing checkpoints keep working.
- `data/` and `yolov7/` are symlinks to `../vlfm/data` and `../vlfm/yolov7`.
- `outputs/`, `video_dir/`, `tb/`, and `eval_logs/` are local experiment output directories.
- `nav_3dgs` is not used as an implementation source. It is only a reference for renderer/proxy ideas.
- Docker reuses the VLFM image but mounts the parent `project/` directory at `/workspace/project` so the symlinks above resolve correctly inside the container. `VLFM_WORKDIR` is `/workspace/project/vlfm_gs`.

## Baseline Smoke

```bash
cd /home/sjm/Habitat/project/vlfm_gs
bash docker/run_vlm_servers_host.sh
bash docker/run_smoke_test.sh
```

## GS Active Proxy Smoke

```bash
cd /home/sjm/Habitat/project/vlfm_gs
python -m vlfm.run --config-name=experiments/vlfm_gs_active_perception \
  gs_active_perception.enabled=true \
  gs_active_perception.backend=proxy \
  habitat_baselines.test_episode_count=1

High-quality GS preview presets:

```bash
python -m vlfm.run --config-name=experiments/vlfm_gs_active_perception_hq \
  gs_active_perception.enabled=true \
  gs_active_perception.backend=rpc \
  gs_active_perception.remote_backend=gsplat \
  gs_active_perception.remote_url=http://127.0.0.1:18080 \
  habitat_baselines.test_episode_count=1

python -m vlfm.run --config-name=experiments/vlfm_gs_active_perception_ultra \
  gs_active_perception.enabled=true \
  gs_active_perception.backend=rpc \
  gs_active_perception.remote_backend=gsplat \
  gs_active_perception.remote_url=http://127.0.0.1:18080 \
  habitat_baselines.test_episode_count=1
```
```

## Paper Evaluation Commands

Full HM3D v0.1/v1 paper evaluation has not been run automatically from this setup step.
Use the original VLFM evaluation scripts for baseline reproduction, then switch only the config name and GS overrides for active perception experiments.

Baseline:

```bash
cd /home/sjm/Habitat/project/vlfm_gs
python -m vlfm.run --config-name=experiments/vlfm_objectnav_hm3d
```

vlfm+gs active perception:

```bash
cd /home/sjm/Habitat/project/vlfm_gs
python -m vlfm.run --config-name=experiments/vlfm_gs_active_perception \
  gs_active_perception.enabled=true
```
