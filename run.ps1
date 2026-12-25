[CmdletBinding()]
param(
  [ValidateSet('Demo','Compare','Mic','Wave','Check','Stats')][string]$Mode='Demo',
  [ValidateRange(0,47)][int]$Layout=0,
  [string]$WavePath='',
  [string]$Interpreter='',
  [switch]$NoOpen
)
$ErrorActionPreference='Stop'
$oldNoWrite=$env:PYTHONDONTWRITEBYTECODE
if ($Interpreter) { $Interpreter=(Resolve-Path -LiteralPath $Interpreter).Path }
if ($Mode -eq 'Wave') { $WavePath=(Resolve-Path -LiteralPath $WavePath).Path }
Push-Location -LiteralPath $PSScriptRoot
try {
    if (-not $Interpreter) {
        $Interpreter=Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    }
    if (-not (Test-Path -LiteralPath $Interpreter)) {throw 'Pass -Interpreter with the full path of the prepared Python binary, or see README.md.'}
    $env:PYTHONDONTWRITEBYTECODE='1'
    if ($Mode -eq 'Stats') {
        & $Interpreter stats.py matched
    } elseif ($Mode -eq 'Check') {
        & $Interpreter test_physics.py
        if ($LASTEXITCODE -ne 0) {throw 'Dynamics test failed.'}
        foreach ($file in 'lit','dark') {
            & powershell.exe -NoProfile -NonInteractive -File .\voice\voice.ps1 -Wav ".\voice\$file.wav"
            if ($LASTEXITCODE -ne 0) {throw 'Voice test failed.'}
        }
    } else {
        $opts=@('fly.py','--device','cpu')
        if ($Mode -eq 'Compare') {
            if (-not $PSBoundParameters.ContainsKey('Layout')) { $Layout=3 }
            $opts+=@('--condition','shift','--compare','matched/bc-11.pt')
        } elseif ($Mode -eq 'Mic') {
            Write-Host 'One offline Chinese command will be recorded. No audio file is saved. Press Ctrl+C to cancel.'
            $opts+='--mic'
        } elseif ($Mode -eq 'Wave') {
            $opts+=@('--wav',$WavePath)
        }
        $opts+=@('--layout',"$Layout",'--output',"local-$Mode.html")
        if (-not $NoOpen) { $opts+='--open' }
        & $Interpreter @opts
    }
    if ($LASTEXITCODE -ne 0) {throw "Failed. Exit code $LASTEXITCODE"}
} finally {
    Pop-Location
    $env:PYTHONDONTWRITEBYTECODE=$oldNoWrite
}
