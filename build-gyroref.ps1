$ErrorActionPreference='Stop'
Set-Location "$PSScriptRoot\.."
& 'C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\Launch-VsDevShell.ps1' -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
Push-Location work
try {
 cl.exe /O2 /std:c11 /LD ..\vendor\agention-gyro\src\tq_ref.c ..\vendor\agention-gyro\src\tq_codebook.c /link /EXPORT:tq_quantize_row_ref /EXPORT:tq_dequantize_row /EXPORT:tq_hadamard_rotate /OUT:gyroref.dll
 if ($LASTEXITCODE) {throw "Agention build failed"}
} finally { Pop-Location }
