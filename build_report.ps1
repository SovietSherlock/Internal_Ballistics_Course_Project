$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$inputFile = Join-Path $root "РПЗ ВБ Барышев С.А.md"
$template = Join-Path $root "report-template.tex"
$fallbackTemplate = Join-Path $root "report-template-pdftex.tex"
$outputFile = Join-Path $root "РПЗ ВБ Барышев С.А.pdf"
$texFile = Join-Path $root "rpz_build.tex"
$jobName = "rpz_build"
$pdfFile = Join-Path $root "$jobName.pdf"

function Find-Executable([string]$name, [string[]]$fallbacks) {
    $command = Get-Command $name -ErrorAction SilentlyContinue
    if ($null -ne $command) {
        return $command.Source
    }
    foreach ($fallback in $fallbacks) {
        if (Test-Path -LiteralPath $fallback) {
            return $fallback
        }
    }
    throw "Не найден исполняемый файл: $name"
}

$pandoc = Find-Executable "pandoc" @(
    (Join-Path $env:LOCALAPPDATA "Pandoc\pandoc.exe")
)
$xelatex = Find-Executable "xelatex" @(
    (Join-Path $env:LOCALAPPDATA "Programs\MiKTeX\miktex\bin\x64\xelatex.exe")
)
$pdflatex = Find-Executable "pdflatex" @(
    (Join-Path $env:LOCALAPPDATA "Programs\MiKTeX\miktex\bin\x64\pdflatex.exe")
)

function Remove-BuildFiles {
    Remove-Item -LiteralPath $texFile -Force -ErrorAction SilentlyContinue
    Get-ChildItem -LiteralPath $root -Filter "$jobName.*" -File -ErrorAction SilentlyContinue |
        Remove-Item -Force -ErrorAction SilentlyContinue
}

function Write-Utf8File([string]$path, [string[]]$lines) {
    [System.IO.File]::WriteAllLines(
        $path,
        $lines,
        [System.Text.UTF8Encoding]::new($false)
    )
}

function Add-TableBorders([string]$path) {
    $source = [System.IO.File]::ReadAllLines(
        $path,
        [System.Text.UTF8Encoding]::new($false)
    )
    $insideTable = $false
    $result = foreach ($line in $source) {
        if ($line -match '\\begin\{longtable\}\[\]\{@\{\}lcr@\{\}\}') {
            $insideTable = $true
            $line = $line -replace (
                '\\begin\{longtable\}\[\]\{@\{\}lcr@\{\}\}',
                '\begin{longtable}[]{|l|c|r|}'
            )
        }
        elseif ($line -match '\\begin\{longtable\}\[\]\{@\{\}$') {
            $insideTable = $true
            $line = '\begin{longtable}[]{|@{}'
        }

        if ($insideTable -and $line -match '^\s*>.*p\{') {
            if ($line -match '@\{\}\}$') {
                $line = $line -replace '@\{\}\}$', '|@{}}'
            }
            elseif ($line -notmatch '\|\s*$') {
                $line = "$line|"
            }
        }

        if ($insideTable) {
            $line = $line -replace '\\(toprule|midrule|bottomrule)\\noalign\{\}', '\hline'
            if ($line -match '\\\\\s*$') {
                $line = "$line\hline"
            }
        }

        $isEnd = $line -match '\\end\{longtable\}'
        $line
        if ($isEnd) {
            $insideTable = $false
        }
    }
    Write-Utf8File $path $result
}

function Add-EquationNumbers([string]$path) {
    $source = [System.IO.File]::ReadAllText(
        $path,
        [System.Text.UTF8Encoding]::new($false)
    )
    $equationNumber = 0
    $matches = [regex]::Matches(
        $source,
        '\\\[(?<body>.*?)\\\]',
        [System.Text.RegularExpressions.RegexOptions]::Singleline
    )
    $builder = [System.Text.StringBuilder]::new()
    $position = 0
    foreach ($match in $matches) {
        [void]$builder.Append($source.Substring($position, $match.Index - $position))
        $equationNumber++
        $body = $match.Groups["body"].Value
        if ($body -match '\\tag\{[^}]+\}') {
            $body = [regex]::Replace($body, '\\tag\{[^}]+\}', "\tag{$equationNumber}")
        }
        else {
            $body = $body.TrimEnd() + "`n\tag{$equationNumber}`n"
        }
        [void]$builder.Append('\[')
        [void]$builder.Append($body)
        [void]$builder.Append('\]')
        $position = $match.Index + $match.Length
    }
    [void]$builder.Append($source.Substring($position))
    Write-Utf8File $path ($builder.ToString() -split "`r?`n")
}

function Invoke-PdfEngine([string]$engine, [string]$selectedTemplate) {
    & $pandoc `
        --from markdown+raw_tex+pipe_tables+tex_math_dollars `
        --to latex `
        --standalone `
        --template $selectedTemplate `
        --resource-path $root `
        --output $texFile `
        $inputFile
    if ($LASTEXITCODE -ne 0) {
        throw "Pandoc завершился с кодом $LASTEXITCODE"
    }
    Add-TableBorders $texFile
    Add-EquationNumbers $texFile

    for ($pass = 1; $pass -le 3; $pass++) {
        & $engine `
            -interaction=nonstopmode `
            -halt-on-error `
            -disable-installer `
            -file-line-error `
            "-jobname=$jobName" `
            $texFile
        if ($LASTEXITCODE -ne 0) {
            throw "PDF-движок завершился с кодом $LASTEXITCODE на проходе $pass"
        }
    }
}

try {
    try {
        Invoke-PdfEngine $xelatex $template
    }
    catch {
        Write-Warning "XeLaTeX недоступен в текущей конфигурации; используется PDFLaTeX: $($_.Exception.Message)"
        Remove-BuildFiles
        Invoke-PdfEngine $pdflatex $fallbackTemplate
    }

    Move-Item -LiteralPath $pdfFile -Destination $outputFile -Force
    Write-Output $outputFile
}
finally {
    Remove-BuildFiles
}
