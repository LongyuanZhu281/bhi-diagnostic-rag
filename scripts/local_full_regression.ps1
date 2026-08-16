param(
    [string]$Config = "config/rag_config.yaml",
    [string]$EvalSet = "data/eval/retrieval_eval_set.jsonl",
    [string]$DenseBackend = "milvus",
    [int]$CandidateK = 40,
    [int]$TopK = 8,
    [switch]$RunAnswerEval
)

$ErrorActionPreference = "Stop"

Write-Host "==========================================" -ForegroundColor Cyan
Write-Host "BHI Diagnostic RAG Local Full Regression" -ForegroundColor Cyan
Write-Host "==========================================" -ForegroundColor Cyan
Write-Host "Config: $Config"
Write-Host "Eval set: $EvalSet"
Write-Host "Dense backend: $DenseBackend"
Write-Host "CandidateK: $CandidateK"
Write-Host "TopK: $TopK"
Write-Host "RunAnswerEval: $RunAnswerEval"

Write-Host "`n[Step 1] Compile source files" -ForegroundColor Yellow
python -m compileall src scripts

Write-Host "`n[Step 2] Lightweight smoke check" -ForegroundColor Yellow
python scripts/ci_smoke_check.py `
  --config $Config `
  --eval-set $EvalSet

Write-Host "`n[Step 3] Retrieval evaluation" -ForegroundColor Yellow
python -m src.evaluation.evaluate_retrieval `
  --config $Config `
  --dense-backend $DenseBackend `
  --candidate-k $CandidateK `
  --top-k $TopK `
  --no-fail-exit

if ($LASTEXITCODE -ne 0) {
    throw "Retrieval evaluation command failed."
}

if ($RunAnswerEval) {
    Write-Host "`n[Step 4] Answer evaluation full run" -ForegroundColor Yellow
    python -m src.evaluation.evaluate_answer `
      --run-cases `
      --config $Config `
      --dense-backend $DenseBackend `
      --candidate-k $CandidateK `
      --top-k $TopK `
      --no-fail-exit

    if ($LASTEXITCODE -ne 0) {
        throw "Answer evaluation command failed."
    }
}
else {
    Write-Host "`n[Step 4] Answer evaluation skipped" -ForegroundColor Yellow
    Write-Host "Use -RunAnswerEval to run full answer evaluation."
}

Write-Host "`n==========================================" -ForegroundColor Green
Write-Host "Local full regression finished." -ForegroundColor Green
Write-Host "==========================================" -ForegroundColor Green