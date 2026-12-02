# Reproducibility Checklist — HealthcareSLM

**Phase:** Phase 16 — Final Documentation, Research Report and Model Card

| # | Item | Status | Evidence / Notes |
|---|---|---|---|
| 1 | Environment & dependency versions | **PASS** | `configs/environment.yaml`, `requirements.txt`, `results/metrics/hardware_report.json` |
| 2 | Random seeds | **PASS** | `seed: 42` configured in `create_dataset_splits.py`, `baseline_config.yaml`, `training_task1.yaml`, `training_task2.yaml` |
| 3 | Dataset manifests | **PASS** | `data/processed/dataset_manifest.json`, `data/splits/split_manifest.json`, `data/dataset_inventory.csv` |
| 4 | Model revisions | **PASS** | `Qwen/Qwen2.5-1.5B-Instruct` (`revision: main`, Apache 2.0) in `configs/quantization_config.yaml` |
| 5 | Training configurations | **PASS** | `configs/quantization_config.yaml`, `configs/lora_task1.yaml`, `configs/lora_task2.yaml`, `configs/training_task1.yaml`, `configs/training_task2.yaml` |
| 6 | Evaluation scripts | **PASS** | `evaluation/evaluate_task1.py`, `evaluation/analyze_task1_errors.py`, `evaluation/evaluate_task2.py`, `evaluation/safety_tests.py`, `evaluation/final_benchmark.py` |
| 7 | Checkpoints & trained adapters | **NOT VERIFIED** | `models/task1_adapter/` and `models/task2_adapter/` are empty (Colab GPU training not yet executed) |
| 8 | Hardware & 8 GB GPU logs | **NOT VERIFIED** | Local machine is CPU-only (`cuda_available: false`); `deployment_8gb_report.json` marks GPU checks `NOT TESTED` |
| 9 | Automated test commands | **PASS** | `python -m unittest discover -s tests -v` (`Ran 41 tests — OK (skipped=1)`) |
| 10 | Offline inference procedure | **PASS** | `src/offline_inference.py` (`HF_HUB_OFFLINE=1`, `local_files_only=True`) verified in `tests/test_offline_app.py` |


