#requires -Version 5.1
# Offline two-command test on Windows PowerShell 5.1 and the zh-CN desktop recognizer.
# -SelfTest regenerates two synthetic 16 kHz PCM fixtures beside this script.
# -Wav <file> reads a local WAV. Only -Mic can open the microphone, for one utterance.
# Exit 0 = recognized or both test cases passed, 2 = rejection, 1 = setup/input error.
[CmdletBinding(DefaultParameterSetName='Help')]
param(
    [Parameter(ParameterSetName='Test')][switch]$SelfTest,
    [Parameter(ParameterSetName='File')][string]$Wav,
    [Parameter(ParameterSetName='Microphone')][switch]$Mic
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$commands = [ordered]@{lit='飞进亮灯的房间'; dark='飞进关灯的房间'}
# Local demonstration threshold, not an estimate of recognition accuracy.
$minConfidence = 0.70

function Write-VoiceJson {
    param([object]$Record)
    $line = ConvertTo-Json -InputObject $Record -Depth 5 -Compress
    # Write UTF-8 bytes to a redirected caller without changing the system code page.
    if ([Console]::IsOutputRedirected) {
        $utf8 = [System.Text.UTF8Encoding]::new($false)
        $bytes = $utf8.GetBytes($line + [Environment]::NewLine)
        $stdout = [Console]::OpenStandardOutput()
        $stdout.Write($bytes, 0, $bytes.Length)
        $stdout.Flush()
    } else {
        Write-Output $line
    }
}

function New-VoiceFixture {
    param([string]$Path, [string]$Phrase)
    $synth = [System.Speech.Synthesis.SpeechSynthesizer]::new()
    try {
        $synth.SelectVoice('Microsoft Huihui Desktop')
        $format = [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(
            16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
            [System.Speech.AudioFormat.AudioChannel]::Mono)
        $synth.SetOutputToWaveFile($Path, $format)
        $synth.Speak($Phrase)
        $synth.SetOutputToNull()
    } finally {
        $synth.Dispose()
    }
}

function Read-IndoorCommand {
    param([string]$AudioFile, [switch]$UseMicrophone)
    $rec = [System.Speech.Recognition.SpeechRecognitionEngine]::new('MS-2052-80-DESK')
    try {
        $grammar = [System.Speech.Recognition.GrammarBuilder]::new()
        $grammar.Culture = $rec.RecognizerInfo.Culture
        $grammar.Append([System.Speech.Recognition.Choices]::new([string[]]$commands.Values))
        $rec.LoadGrammar([System.Speech.Recognition.Grammar]::new($grammar))
        $rec.BabbleTimeout = [TimeSpan]::FromSeconds(4)
        if ($UseMicrophone) {
            $rec.SetInputToDefaultAudioDevice()
        } else {
            $rec.SetInputToWaveFile($AudioFile)
            $fmt = $rec.AudioFormat
            if ($fmt.SamplesPerSecond -ne 16000 -or $fmt.ChannelCount -ne 1 -or
                $fmt.BitsPerSample -ne 16 -or $fmt.EncodingFormat.ToString() -ne 'Pcm') {
                throw 'Expected 16 kHz mono 16-bit PCM WAV.'
            }
        }
        $r = $rec.Recognize([TimeSpan]::FromSeconds(6))
        $record = [ordered]@{ok=$false; goal=$null; text=''; confidence=0.0; error='no_match_or_timeout'}
        if ($null -ne $r) {
            $record.text = $r.Text -replace '\s',''
            $record.confidence = [Math]::Round([double]$r.Confidence,6)
            if ($r.Confidence -lt $minConfidence) {
                $record.error = 'low_confidence'
            } else {
                foreach ($id in $commands.Keys) {
                    if ($record.text -ceq $commands[$id]) {
                        $record.goal = $id
                        $record.ok = $true
                        $record.error = $null
                        break
                    }
                }
            }
        }
        return [pscustomobject]$record
    } finally {
        $rec.Dispose()
    }
}

try {
    Add-Type -AssemblyName System.Speech
    if ($SelfTest) {
        $tests = @()
        $pass = $true
        foreach ($id in $commands.Keys) {
            $path = Join-Path $PSScriptRoot ($id + '.wav')
            New-VoiceFixture -Path $path -Phrase $commands[$id]
            $response = Read-IndoorCommand -AudioFile $path
            $match = $response.ok -and ($response.goal -ceq $id)
            if (-not $match) { $pass = $false }
            $tests += [ordered]@{file=($id+'.wav'); expected=$id; ok=$match; goal=$response.goal;
                text=$response.text; confidence=$response.confidence; error=$response.error}
        }
        $result = [ordered]@{ok=$pass; mode='synthesized_loopback'; tests=$tests}
    } elseif ($Mic) {
        $result = Read-IndoorCommand -UseMicrophone
    } elseif (-not [string]::IsNullOrWhiteSpace($Wav)) {
        $p = (Resolve-Path -LiteralPath $Wav).ProviderPath
        $result = Read-IndoorCommand -AudioFile $p
    } else {
        throw 'Choose -SelfTest, -Wav <path> or -Mic.'
    }
    Write-VoiceJson $result
    if (-not $result.ok) { exit 2 }
    exit 0
} catch {
    Write-VoiceJson ([ordered]@{ok=$false; goal=$null; text=''; confidence=0.0; error=$_.Exception.Message})
    exit 1
}
