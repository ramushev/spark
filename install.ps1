# Build and install Spark from this checkout on Windows x86_64.
# Adds the installation to the user PATH and creates a Start menu shortcut.
$ErrorActionPreference = 'Stop'

$dir = Join-Path $env:LOCALAPPDATA 'Programs\Spark'
$exe = Join-Path $dir 'spark.exe'
$manifest = Join-Path $PSScriptRoot 'Cargo.toml'
$target = Join-Path $PSScriptRoot 'target'
& cargo build --manifest-path $manifest --target-dir $target --release --locked
if ($LASTEXITCODE -ne 0) { throw 'Spark build failed' }
New-Item -ItemType Directory -Force $dir | Out-Null
Copy-Item (Join-Path $target 'release\spark.exe') "$exe.new"
try { Move-Item -Force "$exe.new" $exe }
catch { throw "could not replace $exe (is spark running? close it and run this again)" }
Write-Host "installed $(& $exe --version) to $exe"

$path = [Environment]::GetEnvironmentVariable('Path', 'User')
if (($path -split ';') -notcontains $dir) {
    [Environment]::SetEnvironmentVariable('Path', (($path, $dir) | Where-Object { $_ }) -join ';', 'User')
    $env:Path += ";$dir"
    Write-Host "added $dir to your PATH (new terminals see it)"
}

$lnk = Join-Path ([Environment]::GetFolderPath('Programs')) 'Spark.lnk'
$s = (New-Object -ComObject WScript.Shell).CreateShortcut($lnk)
$s.TargetPath = $exe
$s.Arguments = 'serve --no-auth --open --addr 127.0.0.1:8080'
$s.WorkingDirectory = $dir
$s.Description = 'Spark chat page on localhost without a key'
$s.Save()
Write-Host "Start menu: Spark (opens the local chat page without a key)"
Write-Host ''
Write-Host 'Start:  spark serve --no-auth --gpu --open   (local chat page in the browser)'
Write-Host '   or:  spark interface            (a few questions in the terminal)'
Write-Host 'Update: update this checkout and run this installer again.'
