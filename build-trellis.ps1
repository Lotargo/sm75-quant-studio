# Adapt the pinned Strata wave32 research encoder to CUDA in the ignored build directory.
$ErrorActionPreference='Stop'
Set-Location "$PSScriptRoot\.."
& 'C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\Launch-VsDevShell.ps1' -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
$engine=(Resolve-Path vendor/Strata/engine).Path
$t=(Resolve-Path vendor/Strata/terminal/tools/trellis).Path
$s=Get-Content "$t\tqenc_hip.cpp" -Raw
$s=$s.Replace('hip/hip_runtime.h','cuda_runtime.h').Replace('hip/hip_fp16.h','cuda_fp16.h')
$s=$s.Replace('__shfl_xor(', '__shfl_xor_sync(0xffffffffu, ').Replace('__builtin_amdgcn_sched_barrier(0);','{}')
$s=$s.Replace('hipLaunchKernelGGL((pass_kernel<K, kSL, COMP>), dim3(grid), dim3(NT), 0, 0, P);','pass_kernel<K, kSL, COMP><<<grid, NT>>>(P);')
$s=$s -replace 'hipLaunchKernelGGL\((\w+), dim3\(gb\), dim3\(tb\), 0, 0, ', '$1<<<gb,tb>>>('
$s=$s -creplace '\bhip([A-Z])','cuda$1'
$s=$s.Replace('cudaDeviceProp_t','cudaDeviceProp').Replace('"+v"(x0s)','"+r"(x0s)')
# Instantiate only TQK6/7. The unrelated K4 variant exceeds the static shared memory limit.
$s=$s.Replace('if (K < 4 || K > 7)','if (K < 6 || K > 7)')
$begin=$s.IndexOf('    if (comp) {   // TQK5X')
$end=$s.IndexOf('        case 6: launch_pass')
if ($begin -lt 0 -or $end -lt $begin) { throw 'Unexpected Strata encoder version' }
$s=$s.Remove($begin,$end-$begin).Insert($begin,'    switch (K) {')
if ($s.Contains('cudaLaunchKernelGGL')) { throw 'unconverted launch' }
Push-Location work
try {
    Set-Content tqenc_cuda.cu $s -Encoding ascii
    cl /nologo /O2 /EHsc /std:c++17 /c /I "$engine\third_party\ggml" /I "$engine\src\kernels\cpu" /MT "$t\tqenc.cpp"
    if ($LASTEXITCODE) {throw 'host encoder'}
    nvcc -O3 -std=c++17 -arch=sm_75 --fmad=false --shared --cudart static -I "$t" tqenc_cuda.cu tqenc.obj -o trellis.dll
    if ($LASTEXITCODE) {throw 'CUDA encoder'}
} finally {Pop-Location}
