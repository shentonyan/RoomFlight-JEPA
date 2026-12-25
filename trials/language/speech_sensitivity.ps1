#requires -Version 5.1
# Synthetic tests only. No microphone and no audio files.
param([Parameter(Mandatory=$true)][string]$GrammarPath,
      [ValidateRange(1,30)][int]$BabbleSeconds=4,
      [ValidateRange(-5,5)][int]$Rate=0)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$spec = Get-Content -Raw -Encoding utf8 -LiteralPath $GrammarPath | ConvertFrom-Json
# Compile before seeing any transcript. The two engines differ only in grammar.
function New-RoomEngine([string]$Mode) {
    $engine = [System.Speech.Recognition.SpeechRecognitionEngine]::new('MS-2052-80-DESK')
    $engine.BabbleTimeout = [TimeSpan]::FromSeconds($BabbleSeconds)
    $culture = $engine.RecognizerInfo.Culture
    if ($Mode -eq 'exact') {
        $builder = [System.Speech.Recognition.GrammarBuilder]::new()
        $builder.Culture = $culture
        $builder.Append([System.Speech.Recognition.Choices]::new([string[]]@($spec.exact.lit, $spec.exact.dark)))
        $engine.LoadGrammar([System.Speech.Recognition.Grammar]::new($builder))
    } else {
        foreach ($form in $spec.forms.PSObject.Properties) {
            $builder = [System.Speech.Recognition.GrammarBuilder]::new()
            $builder.Culture = $culture
            foreach ($name in $form.Value) {
                $key = $name.TrimEnd('?')
                if ($key -eq 'target') { $values = $spec.slots.lit + $spec.slots.dark }
                else { $values = $spec.slots.$key }
                $slot = [System.Speech.Recognition.GrammarBuilder]::new()
                $slot.Culture = $culture
                $slot.Append([System.Speech.Recognition.Choices]::new([string[]]$values))
                if ($name.EndsWith('?')) { $builder.Append($slot, 0, 1) }
                else { $builder.Append($slot) }
            }
            $engine.LoadGrammar([System.Speech.Recognition.Grammar]::new($builder))
        }
    }
    return $engine
}

function Get-RoomTranscript($Engine, $Stream) {
    $Stream.Position = 0
    $Engine.SetInputToAudioStream($Stream, $format)
    try {
        $watch = [Diagnostics.Stopwatch]::StartNew()
        $r = $Engine.Recognize([TimeSpan]::FromSeconds(6))
        $watch.Stop()
        $result = [ordered]@{transcript=''; confidence=0.0; accepted=$false; ms=[Math]::Round($watch.Elapsed.TotalMilliseconds, 3)}
        if ($null -ne $r) {
            $result.transcript = $r.Text -replace '\s',''
            $result.confidence = [Math]::Round([double]$r.Confidence, 6)
            $result.accepted = $r.Confidence -ge $spec.confidence
        }
        return $result
    } finally { $Engine.SetInputToNull() }
}

$oldEngine = New-RoomEngine 'exact'
$newEngine = New-RoomEngine 'rule'
$synth = [System.Speech.Synthesis.SpeechSynthesizer]::new()
try {
    $synth.SelectVoice('Microsoft Huihui Desktop')
    if ($Rate -ne 0) { $synth.Rate = $Rate }
    $format = [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(
        16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
        [System.Speech.AudioFormat.AudioChannel]::Mono)
    $inputBytes = [Console]::OpenStandardInput()
    $reader = [IO.StreamReader]::new($inputBytes,[Text.UTF8Encoding]::new($false))
    $records = $reader.ReadToEnd() | ConvertFrom-Json
    $utf8 = [Text.UTF8Encoding]::new($false)
    $out = [Console]::OpenStandardOutput()
    foreach ($record in $records) {
        $stream = [System.IO.MemoryStream]::new()
        try {
            $synth.SetOutputToAudioStream($stream, $format)
            $synth.Speak($record.text)
            $synth.SetOutputToNull()
            $row = [ordered]@{id=$record.id; exact=Get-RoomTranscript $oldEngine $stream; rule=Get-RoomTranscript $newEngine $stream}
            $bytes = $utf8.GetBytes((ConvertTo-Json -InputObject $row -Compress -Depth 5)+[Environment]::NewLine)
            $out.Write($bytes, 0, $bytes.Length)
            $out.Flush()
        } finally { $stream.Dispose() }
    }
} finally {
    $synth.Dispose()
    $oldEngine.Dispose()
    $newEngine.Dispose()
}
