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
    function Get-TableWeights([int]$tableIndex, [int]$columnCount) {
        $weights = switch ($tableIndex) {
            1 { @(0.42, 0.20, 0.38) }
            2 { @(0.48, 0.18, 0.17, 0.17) }
            3 { @(0.15, 0.28, 0.13, 0.09, 0.12, 0.17, 0.06) }
            4 { @(0.17, 0.10, 0.11, 0.12, 0.20, 0.18, 0.12) }
            5 { @(0.14, 0.25, 0.10, 0.09, 0.10, 0.12, 0.10, 0.10) }
            6 { @(0.15, 0.08, 0.10, 0.10, 0.18, 0.16, 0.12, 0.11) }
            default { @(1.0 / $columnCount) * $columnCount }
        }
        if ($weights.Count -ne $columnCount) {
            throw "Не задана схема ширин для таблицы $tableIndex с $columnCount столбцами"
        }
        return [double[]]$weights
    }

    function New-CenteredTableSpec([int]$columnCount, [double[]]$weights) {
        # Дополнительные 2\tabcolsep учитывают межколоночные интервалы,
        # которые сохраняются array-пакетом рядом с вертикальными линиями.
        $gapCount = 2 * $columnCount
        $ruleCount = $columnCount + 1
        $columns = for ($column = 1; $column -le $columnCount; $column++) {
            $share = $weights[$column - 1].ToString(
                "0.0000000000",
                [System.Globalization.CultureInfo]::InvariantCulture
            )
            $width = (
                "(\linewidth - ${gapCount}\tabcolsep - " +
                "${ruleCount}\arrayrulewidth) * \real{$share}"
            )
            ">{\centering\arraybackslash}m{$width}"
        }
        "\begin{longtable}{@{}|" + ($columns -join "|") + "|@{}}"
    }

    $insideTable = $false
    $tableIndex = 0
    $result = [System.Collections.Generic.List[string]]::new()
    for ($index = 0; $index -lt $source.Count; $index++) {
        $line = $source[$index]
        if ($line -match '^\\begin\{longtable\}') {
            $specLines = [System.Collections.Generic.List[string]]::new()
            [void]$specLines.Add($line)
            if ($line -notmatch '@\{\}\}\s*$') {
                do {
                    $index++
                    [void]$specLines.Add($source[$index])
                } while ($source[$index] -notmatch '@\{\}\}\s*$')
            }
            $joinedSpec = $specLines -join "`n"
            $columnCount = ([regex]::Matches($joinedSpec, 'p\{')).Count
            if ($columnCount -eq 0) {
                $plainSpec = $joinedSpec -replace '^.*\\begin\{longtable\}\[\]\{', ''
                $plainSpec = $plainSpec -replace '@\{\}', ''
                $columnCount = ([regex]::Matches($plainSpec, '[lcr]')).Count
            }
            if ($columnCount -le 0) {
                throw "Не удалось определить число столбцов таблицы в $path"
            }
            $tableIndex++
            $weights = Get-TableWeights $tableIndex $columnCount
            [void]$result.Add((New-CenteredTableSpec $columnCount $weights))
            $insideTable = $true
            continue
        }

        if ($insideTable -and $line -match '^\s*>.*p\{') {
            $line = $line -replace 'p\{', 'm\{'
        }

        if ($insideTable) {
            $line = $line -replace '\\begin\{minipage\}\[b\]', '\begin{minipage}[c]'
            $line = $line -replace '\\ragged(right|left)', '\centering'
            $line = $line -replace '\\(toprule|midrule|bottomrule)\\noalign\{\}', '\hline'
            if ($line -match '\\\\\s*$' -and $line -notmatch '\\hline\s*$') {
                $line = "$line\hline"
            }
        }

        $isEnd = $line -match '\\end\{longtable\}'
        [void]$result.Add($line)
        if ($isEnd) {
            $insideTable = $false
        }
    }
    Write-Utf8File $path ([string[]]$result)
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
