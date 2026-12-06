# Aperture (Open). Build the helper using the installed x64 llama.cpp DLLs.
[CmdletBinding()]
param(
    [Parameter(Mandatory)] [string] $Source,
    [Parameter(Mandatory)] [string] $Runtime,
    [Parameter(Mandatory)] [string] $Build
)
$ErrorActionPreference = 'Stop'
$Source = (Resolve-Path -LiteralPath $Source).Path
$Runtime = (Resolve-Path -LiteralPath $Runtime).Path
$revision = git -C $Source rev-parse HEAD
if ($LASTEXITCODE -or $revision -ne '1579b02545274244eb159d204218d8dfab37baf0') {
    throw 'Aperture requires a llama.cpp Git checkout at b12977 (1579b0254) and matching runtime libraries.'
}
$dlls = 'llama', 'ggml', 'ggml-base'
foreach ($dll in $dlls) {
    if (!(Test-Path -LiteralPath "$Runtime\$dll.dll" -PathType Leaf)) {
        throw "Missing runtime library: $Runtime\$dll.dll"
    }
}

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (!(Test-Path -LiteralPath $vswhere)) { throw 'Install Visual Studio Build Tools with Desktop development with C++ and the Windows SDK.' }
$vc = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$vc) { throw 'MSVC x64 tools not found. Install Desktop development with C++ and the Windows SDK.' }
Import-Module "$vc\Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
Enter-VsDevShell -VsInstallPath $vc -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64' | Out-Null

$destination = [System.IO.Directory]::CreateDirectory($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Build))
Push-Location -LiteralPath $destination.FullName
try {
    # Release distributions often ship DLLs without the corresponding import libraries.
    foreach ($dll in $dlls) {
        $exports = dumpbin.exe /nologo /exports "$Runtime\$dll.dll" | ForEach-Object {
            if ($_ -match '^\s+\d+\s+[A-F0-9]+\s+[A-F0-9]+\s+((?:ggml|llama)_\w+)\s*$') { $Matches[1] }
        }
        if ($LASTEXITCODE -or !$exports) { throw "Could not read C exports from $Runtime\$dll.dll" }
        @("LIBRARY $dll.dll", "EXPORTS") + $exports | Set-Content -Encoding ascii -LiteralPath "$dll.def"
        lib.exe /nologo "/def:$dll.def" /machine:x64 "/out:$dll.lib"
        if ($LASTEXITCODE) { throw "Failed to create the import library for $dll.dll" }
    }
    $flags = @('/nologo', '/EHsc', '/O2', '/std:c++17', '/MD', '/utf-8',
               '/DNOMINMAX', '/DLLAMA_SHARED', '/DGGML_SHARED',
               "/I$Source\include", "/I$Source\ggml\include", "/I$Source\vendor")
    cl.exe @flags "$PSScriptRoot\capture.cpp" llama.lib ggml.lib ggml-base.lib /Fe:capture.exe
    if ($LASTEXITCODE) { throw "Aperture compilation failed with exit code $LASTEXITCODE" }
} finally { Pop-Location }
