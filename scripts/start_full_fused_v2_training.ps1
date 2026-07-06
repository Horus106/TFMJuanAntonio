param(
    [int]$Epochs = 10,
    [int]$BatchSize = 32,
    [int]$ImgSize = 160,
    [int]$LogInterval = 500,
    [int]$CheckpointIntervalBatches = 500
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $ProjectRoot

$OutputDir = "results\classification_baseline_full_fused_v2_cache160_pretrained_lr1e4_ls01_epochs10"
$LogDir = Join-Path $OutputDir "logs"
New-Item -ItemType Directory -Path $LogDir -Force | Out-Null

$Stdout = Join-Path $LogDir "train_stdout.log"
$Stderr = Join-Path $LogDir "train_stderr.log"
$PidFile = Join-Path $OutputDir "train.pid"
$CmdFile = Join-Path $OutputDir "train_command.cmd"

$Command = ".\ent_virt310\Scripts\python.exe -u scripts\train_classifier_baseline.py " +
    "--manifest datasets\incidents_cls_v1_full_fused_v2_cache_160\manifest.csv " +
    "--classes datasets\incidents_cls_v1_full_fused_v2_cache_160\classes.txt " +
    "--epochs $Epochs " +
    "--batch-size $BatchSize " +
    "--img-size $ImgSize " +
    "--device cuda " +
    "--pretrained " +
    "--lr 1e-4 " +
    "--label-smoothing 0.1 " +
    "--log-interval $LogInterval " +
    "--checkpoint-interval-batches $CheckpointIntervalBatches " +
    "--output-dir $OutputDir " +
    "1> `"$Stdout`" 2> `"$Stderr`""

$Command | Set-Content -Path $CmdFile -Encoding ascii

$Process = Start-Process `
    -FilePath "cmd.exe" `
    -ArgumentList @("/c", $Command) `
    -PassThru `
    -WindowStyle Hidden

$Process.Id | Set-Content -Path $PidFile -Encoding ascii

Write-Host "Started training process."
Write-Host "PID: $($Process.Id)"
Write-Host "Output dir: $OutputDir"
Write-Host "Stdout: $Stdout"
Write-Host "Stderr: $Stderr"
Write-Host "PID file: $PidFile"
Write-Host "Command file: $CmdFile"
