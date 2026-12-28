# Windows PowerShell 5.1. Synthesize in memory only. Never access capture or playback.
[CmdletBinding()]
param([int]$Limit=0, [string]$Manifest='data\plan.json', [string]$Folder='winrt')
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$T=[Windows.Media.SpeechSynthesis.SpeechSynthesizer,Windows.Media.SpeechSynthesis,ContentType=WindowsRuntime]
$O=[Windows.Media.SpeechSynthesis.SpeechSynthesisStream,Windows.Media.SpeechSynthesis,ContentType=WindowsRuntime]
$handler=([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Length -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation' + [char]96 + '1' } |Select-Object -First 1).MakeGenericMethod($O)
if($Folder -notmatch '^[a-zA-Z0-9_]+$'){throw 'Invalid subfolder'}
$dir=Join-Path (Get-Location) ('data\'+$Folder)
if(!(Test-Path -LiteralPath $dir)){New-Item -Path $dir -ItemType Directory|Out-Null}
$items=(Get-Content -Raw -Encoding UTF8 -LiteralPath $Manifest | ConvertFrom-Json).utterances
foreach($v in @('Huihui','Kangkang','Yaoyao')) {
    if($v -notin $items.voice){continue}
    $voice=$T::AllVoices |Where-Object { $_.DisplayName -eq "Microsoft $v" }| Select-Object -First 1
    if(!$voice){throw "Voice unavailable $v"}
    $synth=New-Object Windows.Media.SpeechSynthesis.SpeechSynthesizer
    $synth.Voice=$voice
    Write-Output ($synth.Voice.DisplayName+' '+$synth.Voice.Gender)
    $j=0
    try{
      foreach($item in $items) {
        if ($item.voice -ne $v){continue}
        if ($Limit -and $j -ge $Limit){break}
        $j++
        $path=Join-Path $dir ([IO.Path]::GetFileName($item.file))
        if((Test-Path -LiteralPath $path) -and (Get-Item -LiteralPath $path).Length -gt 1000){continue}
        $synth.Options.SpeakingRate=1.0+[double]$item.rate*0.095
        $operation=$synth.SynthesizeTextToStreamAsync($item.text)
        $task=$handler.Invoke($null,@($operation))
        $stream=$task.GetAwaiter().GetResult()
        $reader=[System.IO.WindowsRuntimeStreamExtensions]::AsStreamForRead($stream)
        $file=[IO.File]::Open($path,'Create','Write')
        try{$reader.CopyTo($file)}finally{$file.Dispose();$reader.Dispose();$stream.Dispose()}
        if ($j%100 -eq 0){Write-Output "generated $v $j"}
      }
    }finally{$synth.Dispose()}
}
Write-Output 'done'
