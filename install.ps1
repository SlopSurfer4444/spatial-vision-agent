[CmdletBinding()]
param(
    [string]$Root = $(if ($env:SPATIAL_VISION_ROOT) { $env:SPATIAL_VISION_ROOT } else { Join-Path $HOME 'spatial-vision' }),
    [switch]$Giant,
    [switch]$SkipWeights,
    [switch]$InstallSkill,
    [switch]$CheckOnly
)
$ErrorActionPreference = 'Stop'
$Root = [IO.Path]::GetFullPath($Root)
$requirements = Join-Path $PSScriptRoot 'requirements'
$env:SPATIAL_VISION_ROOT = $Root

function Invoke-VerifiedCommand {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program exited with code $LASTEXITCODE" }
}

$specs = @(
    @{ Folder='moge-env'; Source='MoGe'; Revision='7ff472ddecc2f05fa2efc5396337b3e0de5f7247'; Url='https://github.com/microsoft/MoGe.git'; Import='from moge.model.v3 import MoGeModel' },
    @{ Folder='da3'; Source='Depth-Anything-3'; Revision='3d835ec1a5802d64a8b8b15f817a1ab54809bfe4'; Url='https://github.com/ByteDance-Seed/Depth-Anything-3.git'; Import='from depth_anything_3.api import DepthAnything3' }
)
foreach ($item in $specs) {
    $source = Join-Path $Root $item.Source
    $venv = Join-Path $Root $item.Folder
    $python = Join-Path $venv 'Scripts/python.exe'
    if (!$CheckOnly) {
        if (!(Test-Path -LiteralPath $source)) {
            Invoke-VerifiedCommand git @('clone','--no-checkout','--filter=blob:none',$item.Url,$source)
            Invoke-VerifiedCommand git @('-C',$source,'checkout','--detach',$item.Revision)
        }
        $revision = git -C $source rev-parse HEAD
        if ($LASTEXITCODE -ne 0 -or $revision -ne $item.Revision) { throw "Wrong source revision in $source. Use a fresh -Root." }
        $changes = git -C $source status --porcelain
        if ($LASTEXITCODE -ne 0 -or $changes) { throw "Source tree is not clean in $source" }
        if (!(Test-Path -LiteralPath $venv)) {
            Invoke-VerifiedCommand uv @('venv','--python','3.12.13',$venv)
        }
        if (!(Test-Path -LiteralPath "$venv/pyvenv.cfg")) { throw "Expected a venv at $venv" }
        $pipArgs = @('pip','install','--python',$python,'--no-deps')
        Invoke-VerifiedCommand uv ($pipArgs + @('--index-url','https://download.pytorch.org/whl/cu130','-r',"$requirements/cuda.txt"))
        if ($item.Folder -eq 'da3') {
            # PyPI mslk 0.0.0 is a placeholder without the xFormers kernels.
            Invoke-VerifiedCommand uv ($pipArgs + @('--index-url','https://download.pytorch.org/whl/cu130','mslk==1.3.0+cu130'))
        }
        Invoke-VerifiedCommand uv ($pipArgs + @('-r',"$requirements/$($item.Folder).txt"))
        Invoke-VerifiedCommand uv ($pipArgs + @($source))
    }
    Invoke-VerifiedCommand uv @('pip','check','--python',$python)
    $probe = "import torch, sys; assert sys.version_info[:2] == (3,12); assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.__version__, torch.cuda.get_device_name(0)); $($item.Import)"
    Invoke-VerifiedCommand $python @('-B','-c',$probe)
}
if (!$SkipWeights) {
    $weights = @('-B',"$PSScriptRoot/weights.py",'--root',$Root,'--models','ml','dl')
    if ($Giant) { $weights += @('mg','dg') }
    if ($CheckOnly) { $weights += '--check' }
    Invoke-VerifiedCommand "$Root/moge-env/Scripts/python.exe" $weights
}
if ($InstallSkill -and !$CheckOnly) {
    $dest = Join-Path $HOME '.codex/skills/spatial-vision'
    if (Test-Path -LiteralPath $dest) { throw "Skill already present. Review changes manually at $dest" }
    New-Item -ItemType Directory -Force -Path (Split-Path $dest) | Out-Null
    Copy-Item -LiteralPath "$PSScriptRoot/spatial-vision" -Destination $dest -Recurse
}
Write-Output "SPATIAL_VISION_ROOT=$Root"
