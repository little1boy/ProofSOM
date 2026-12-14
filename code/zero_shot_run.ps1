# zero_shot_run.ps1 — P1 零样本 SOM 基线（无参考示例，仅类别描述）
# 前置条件：llama-server(8081) 与 startlux-decide(8090) 已启动
# 运行: powershell -ExecutionPolicy Bypass -File zero_shot_run.ps1
# 产出: preds_iot_{edge,medsec,ton}_zs_2q.jsonl
$ErrorActionPreference = "Stop"
$VENV = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $VENV)) { $VENV = "python" }

Write-Host "[zs] edge ..."
& $VENV sweep_iot.py --ds edge --k 1 --n 200 --seed 7 --tag zs `
  --examples-file examples_iot_zs_empty.json --inline --test-only --no-ev `
  --out preds_iot_edge_zs_2q.jsonl

Write-Host "[zs] medsec ..."
& $VENV sweep_iot.py --ds medsec --k 1 --n 200 --seed 7 --tag zs `
  --examples-file examples_iot_zs_empty.json --inline --test-only --no-ev `
  --out preds_iot_medsec_zs_2q.jsonl

Write-Host "[zs] ton ..."
& $VENV sweep_iot.py --ds ton --k 1 --n 200 --seed 7 --tag zs `
  --examples-file examples_iot_zs_empty.json --inline --test-only --no-ev `
  --out preds_iot_ton_zs_2q.jsonl

Write-Host "[zs] done. 计算指标:"
& $VENV -c "import json; [print(f, len(json.loads(l) for _ in [0]) ) for f in []]"
