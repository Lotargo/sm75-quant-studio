$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
Set-Location $PSScriptRoot
$py='.venv/Scripts/python.exe'
$env:PYINSTALLER_CONFIG_DIR="$PWD\work\cache"
$name='SM75 Quant Studio'
$dest="dist/$name"
if ((Test-Path "$dest/work/runtime") -or (Test-Path "$dest/vendor") -or (Get-ChildItem -LiteralPath $dest -Recurse -File -ErrorAction SilentlyContinue | Where-Object Extension -In '.gguf','.safetensors')) {
    throw 'Keep installed runtimes and model files outside the distribution build directory.'
}
& $py ui/icon.py
& $py -m PyInstaller --onedir --noconfirm --windowed --noupx --icon "$PWD/work/studio.ico" --name $name --workpath work/pyi --specpath work studio.py
New-Item -ItemType Directory -Force "$dest/work/static/bin","$dest/engines","$dest/profiles","$dest/licenses"|Out-Null
Copy-Item work/static/bin/llama-quantize.exe "$dest/work/static/bin"
Copy-Item work/ggml-base.dll "$dest/work"
Copy-Item engines/*.py "$dest/engines"
Copy-Item profiles/*.json "$dest/profiles"
Copy-Item licenses/* "$dest/licenses"
Copy-Item setup.ps1,build-*.ps1,LICENSE,README.md,README.ru.md,VALIDATION.md,NOTICE.md,studio.png $dest
$base=& $py -c "import sys;print(sys.base_prefix)"
Copy-Item "$base/LICENSE.txt" "$dest/licenses/Python.txt"
$pyiLicense = Get-ChildItem ".venv/Lib/site-packages/pyinstaller-*.dist-info/licenses/COPYING.txt" | Select-Object -First 1 -ExpandProperty FullName
if (-not $pyiLicense) {
    throw 'PyInstaller license file (COPYING.txt) was not found in .venv.'
}
Copy-Item $pyiLicense "$dest/licenses/PyInstaller.txt"
