[CmdletBinding()]
param([int]$Jobs=4,[string]$VS='C:\Program Files\Microsoft Visual Studio\18\Community',
 [string]$Toolkit=$env:CUDA_PATH,[string]$Python="$PSScriptRoot\.venv\Scripts\python.exe",
 [string]$Archive='', [int]$SM=86, [switch]$AllowUnsupportedCompiler)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
if (!$Toolkit) { throw 'Pass -Toolkit with the CUDA 13 root.' }
$Toolkit=(Resolve-Path -LiteralPath $Toolkit).Path
$Python=(Resolve-Path -LiteralPath $Python).Path
& "$VS\Common7\Tools\Launch-VsDevShell.ps1" -Arch amd64 -HostArch amd64 -SkipAutomaticLocation | Out-Null
Set-Location -LiteralPath $PSScriptRoot
$env:CUDA_PATH=$Toolkit
$env:CUDACXX="$Toolkit\bin\nvcc.exe"
$env:Path="$Toolkit\bin;$Toolkit\bin\x64;$env:Path"
$env:CL='/utf-8'
if($AllowUnsupportedCompiler){$env:NVCC_PREPEND_FLAGS='-allow-unsupported-compiler -Xcompiler=-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH'}
$options=@()
if ($Archive) {$options=@('--archive',$Archive)}
& $Python -B .\scripts\prepare.py @options
if ($LASTEXITCODE) {throw 'Source generation failed'}
$common=@('-G','Ninja','-DCMAKE_BUILD_TYPE=Release',"-DCUDAToolkit_ROOT=$Toolkit","-DCMAKE_CUDA_COMPILER=$env:CUDACXX")
cmake -S runtime\strata\engine -B runtime\obj @common -DSTRATA_GEOMETRY=q4_lite -DSTRATA_BUILD_TESTS=OFF -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_PORTABLE=ON -DSTRATA_Q4S=ON -DSTRATA_Q6K_EXPERTS=ON "-DCMAKE_CUDA_ARCHITECTURES=$SM-real"
if ($LASTEXITCODE) {throw 'Configure failed'}
cmake --build runtime\obj --target strata --parallel $Jobs
if ($LASTEXITCODE) {throw 'Compile failed'}
cmake -S runtime\strata\terminal\tools\vision\own -B runtime\vit @common -DSTRATA_VIT_OWN_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=$SM"
if ($LASTEXITCODE) {throw 'Vision configure failed'}
cmake --build runtime\vit --target strata-vision-own --parallel $Jobs
if ($LASTEXITCODE) {throw 'Vision build failed'}
Copy-Item -LiteralPath .\runtime\obj\strata.exe -Destination .\runtime\qwen4-live.exe -Force
Copy-Item -LiteralPath .\runtime\vit\strata-vision-own.exe -Destination .\runtime\vision.exe -Force
$dll=Get-Item -LiteralPath "$Toolkit\bin\x64\cudart64_13.dll","$Toolkit\bin\cudart64_13.dll" -ErrorAction SilentlyContinue | Select-Object -First 1
if(!$dll){ throw 'Missing CUDA 13 runtime library.' }
Copy-Item -LiteralPath $dll.FullName -Destination .\runtime\ -Force
Write-Output 'LiveCU engine and vision runner built.'