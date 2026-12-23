# Windows x64, PowerShell 7
param([switch]$Runtime,[switch]$Trellis,[switch]$OnlyRuntime,[string]$Python=(Get-Command python.exe).Source)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force work,vendor | Out-Null
function Get-PinnedSource($Dir,$Url,$Rev) {
    if (!(Test-Path "$Dir/.git")) {
        git init -q $Dir
        git -C $Dir remote add origin $Url
        git -C $Dir fetch -q --depth 1 origin $Rev
        git -C $Dir checkout -q --detach $Rev
    }
    if ((git -C $Dir rev-parse HEAD) -ne $Rev) { throw "Expected $Dir at $Rev" }
}
Get-PinnedSource vendor/llama.cpp https://github.com/ggml-org/llama.cpp.git a8c760a84ee9d7b03c67db474e3a5a96582e0760
if (!$OnlyRuntime) {
    if (!(Test-Path .venv/Scripts/python.exe)) {uv venv --python 3.12 .venv}
    uv pip install --python .venv/Scripts/python.exe PySide6-Essentials==6.9.3 pyinstaller==6.22.3 pillow
    & 'C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\Launch-VsDevShell.ps1' -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
    cmake -S vendor/llama.cpp -B work/dense -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_CUDA=OFF -DGGML_OPENMP=OFF -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF
    cmake --build work/dense -j 3 --target ggml-base
    Copy-Item work/dense/bin/ggml-base.dll work/ggml-base.dll
    cmake -S vendor/llama.cpp -B work/static -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_CUDA=OFF -DGGML_OPENMP=OFF -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=OFF -DLLAMA_OPENSSL=OFF
    cmake --build work/static -j 3 --target llama-quantize
}
if ($Runtime -or $OnlyRuntime -or $Trellis) {
    $py='work/runtime/Scripts/python.exe'
    if (!(Test-Path $py)) {uv venv --system-site-packages --python $Python work/runtime}
    & $py -c "import torch; print(torch.__version__, 'CUDA',torch.cuda.is_available())"
    uv pip install --python $py transformers==4.57.6 tokenizers==0.22.2 sentencepiece==0.2.3 protobuf==4.25.8 pyyaml tqdm requests packaging regex safetensors==0.8.0 numpy==2.2.6 ./vendor/llama.cpp/gguf-py
    uv pip install --python $py --no-deps comfy-kitchen==0.2.31
    & $py -c "import torch,comfy_kitchen,gguf,safetensors;print('Runtime OK')"
}
if ($Trellis) {
    Get-PinnedSource vendor/Strata https://github.com/Niko1221/Strata.git 715c2c3b1d19d4b87b1a930e20a3286d25765d11
    Get-PinnedSource vendor/agention-gyro https://gitlab.com/agentionai-group/agention-gyro.git 587a5269848eb07996c9c1433f9ad638604eb4d8
    pwsh -NoProfile -File build-trellis.ps1
    pwsh -NoProfile -File build-gyroref.ps1
    & $py engines/prepare_tq.py
}
