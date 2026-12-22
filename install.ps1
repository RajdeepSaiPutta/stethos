#Requires -Version 5.1
# Stethos - one-command install for Windows (PowerShell 5.1 or newer).
#
#   irm https://raw.githubusercontent.com/RajdeepSaiPutta/stethos/main/install.ps1 | iex
#
# From cmd.exe instead:
#   powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://raw.githubusercontent.com/RajdeepSaiPutta/stethos/main/install.ps1 | iex"
#
# Linux/macOS: use install.sh instead:
#   curl -fsSL https://raw.githubusercontent.com/RajdeepSaiPutta/stethos/main/install.sh | bash
#
# The script detects the CPU architecture and the GPU, downloads the
# matching installer from the latest GitHub release (the -cuda build on a
# machine with a supported NVIDIA card, the CPU build otherwise), verifies
# it against the published SHA-256, installs it silently, and then
# downloads the Stethos test data into %USERPROFILE%\Downloads\stethos-test-data\
# (override with STETHOS_TEST_DATA_DIR).
#
# Optional environment variables:
#   $env:STETHOS_VERSION = 'v0.4.0'   install that release instead of the latest
#   $env:STETHOS_SKIP_TEST_DATA = '1' do not download the test data
#   $env:STETHOS_TEST_DATA_ONLY = '1' only (re)download the test data
#   $env:STETHOS_TEST_DATA_DIR = 'D:\data'  where the test data goes
#   $env:STETHOS_DRY_RUN = '1'        print what would be installed, then stop
#
# This file is meant to be invoked with irm | iex, so it never calls
# `exit`: every way out is a `return`, which ends the script without
# closing the PowerShell session it was pasted into.

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
try { [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12 } catch {}

$Repo = 'RajdeepSaiPutta/stethos'
$ReleasesUrl = "https://github.com/$Repo/releases"
$TestDataZip = 'stethos-test-data.zip'
$TestDataSums = 'SHA256SUMS-test-data.txt'

function Test-Flag {
    param([string]$Value)
    return ($Value -in @('1', 'true', 'TRUE', 'yes', 'YES'))
}

function Get-TestDataDir {
    if ($env:STETHOS_TEST_DATA_DIR) { return $env:STETHOS_TEST_DATA_DIR }
    $profileDir = $env:USERPROFILE
    if (-not $profileDir) { $profileDir = [Environment]::GetFolderPath('UserProfile') }
    return (Join-Path $profileDir 'Downloads\stethos-test-data')
}

function Get-AssetUrl {
    param($Assets, [string]$Name)
    foreach ($asset in $Assets) {
        if ($asset.name -eq $Name) { return $asset.browser_download_url }
    }
    return ''
}

function Select-InstallerAssets {
    # Assets whose name matches $Pattern, skipping names containing
    # $Exclude. A plain asset wins; when the file only exists as .partNN
    # pieces (GitHub's 2 GiB asset limit) every part is returned, in order.
    param($Assets, [string]$Pattern, [string]$Exclude)
    $candidates = @($Assets | Where-Object {
        $_.name -match $Pattern -and ($Exclude -eq '' -or $_.name -notlike "*$Exclude*")
    })
    if ($candidates.Count -eq 0) { return , @() }
    $plain = @($candidates | Where-Object { $_.name -notmatch '\.part[0-9]' })
    if ($plain.Count -gt 0) { return , @($plain | Select-Object -First 1) }
    return , @($candidates | Sort-Object name)
}

function Download-File {
    param([string]$Url, [string]$Destination)
    try {
        Invoke-WebRequest -Uri $Url -OutFile $Destination -UseBasicParsing
    } catch {
        throw "Downloading $Url failed: $($_.Exception.Message)"
    }
}

function Join-PartFiles {
    param([string[]]$Paths, [string]$Destination)
    $out = [IO.File]::Open($Destination, [IO.FileMode]::Create, [IO.FileAccess]::Write, [IO.FileShare]::None)
    try {
        foreach ($path in $Paths) {
            $inputStream = [IO.File]::OpenRead($path)
            try { $inputStream.CopyTo($out) } finally { $inputStream.Dispose() }
        }
    } finally { $out.Dispose() }
}

function Test-DownloadAgainstSums {
    # $true when the checksum matches (or no checksum is published for the
    # file), $false on a mismatch.
    param($Assets, [string]$SumsName, [string]$FileName, [string]$Path, [string]$WorkDir)
    $sumsUrl = Get-AssetUrl $Assets $SumsName
    if (-not $sumsUrl) {
        Write-Host "No $SumsName in this release - skipping the checksum check."
        return $true
    }
    $sumsPath = Join-Path $WorkDir $SumsName
    Download-File $sumsUrl $sumsPath
    $expected = ''
    foreach ($line in (Get-Content -LiteralPath $sumsPath)) {
        $parts = @($line.Trim() -split '\s+')
        if ($parts.Count -ge 2 -and $parts[1].TrimStart('*') -eq $FileName) {
            $expected = $parts[0]
            break
        }
    }
    if (-not $expected) {
        Write-Host "No checksum line for $FileName in $SumsName - skipping the checksum check."
        return $true
    }
    $actual = (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $expected.ToLowerInvariant()) {
        Write-Host "Checksum mismatch for ${FileName}:"
        Write-Host "  expected $expected"
        Write-Host "  got      $actual"
        return $false
    }
    Write-Host "Checksum verified for $FileName."
    return $true
}

function Fetch-TestData {
    param($Assets, [string]$Tag, [string]$WorkDir)
    $destination = Get-TestDataDir
    $extract = Join-Path $WorkDir 'testdata'
    New-Item -ItemType Directory -Path $extract -Force | Out-Null

    $zipUrl = Get-AssetUrl $Assets $TestDataZip
    if ($zipUrl) {
        Write-Host "Downloading the Stethos test data ($TestDataZip)..."
        $zipPath = Join-Path $extract $TestDataZip
        Download-File $zipUrl $zipPath
        if (-not (Test-DownloadAgainstSums $Assets $TestDataSums $TestDataZip $zipPath $WorkDir)) {
            throw "The test data download did not match its published checksum."
        }
        Expand-Archive -LiteralPath $zipPath -DestinationPath (Join-Path $extract 'out') -Force
    } else {
        # Releases before stethos-test-data.zip existed: take the test-data
        # folder out of the source archive of the same tag instead.
        if ($Tag) {
            $archiveUrl = "https://github.com/$Repo/archive/refs/tags/$Tag.zip"
        } else {
            $archiveUrl = "https://github.com/$Repo/archive/refs/heads/main.zip"
        }
        Write-Host "Downloading the Stethos test data (source archive)..."
        $archivePath = Join-Path $extract 'repo.zip'
        Download-File $archiveUrl $archivePath
        Expand-Archive -LiteralPath $archivePath -DestinationPath $extract -Force
    }

    $src = ''
    $outDir = Join-Path $extract 'out\test-data'
    if (Test-Path -LiteralPath $outDir) {
        $src = $outDir
    } else {
        $found = Get-ChildItem -LiteralPath $extract -Directory -Recurse -Filter 'test-data' -ErrorAction SilentlyContinue |
            Select-Object -First 1
        if ($found) { $src = $found.FullName }
    }
    if (-not $src -or -not (Test-Path -LiteralPath $src)) {
        throw "The downloaded archive does not contain a test-data folder."
    }

    New-Item -ItemType Directory -Path $destination -Force | Out-Null
    Copy-Item -Path (Join-Path $src '*') -Destination $destination -Recurse -Force
    $count = (Get-ChildItem -LiteralPath $destination -Recurse -File | Measure-Object).Count
    Write-Host "Test data installed: $destination ($count files)"
    Write-Host "  Start with: $(Join-Path $destination 'README.md')"
}

# --------------------------------------------------------------------- main

$workDir = Join-Path $env:TEMP ("stethos-install-" + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $workDir -Force | Out-Null

try {
    $tag = ''
    if ($env:STETHOS_VERSION) {
        if ($env:STETHOS_VERSION.StartsWith('v')) { $tag = $env:STETHOS_VERSION }
        else { $tag = 'v' + $env:STETHOS_VERSION }
        $apiUrl = "https://api.github.com/repos/$Repo/releases/tags/$tag"
    } else {
        $apiUrl = "https://api.github.com/repos/$Repo/releases/latest"
    }

    Write-Host "Looking up the Stethos release$(if ($tag) { ' ' + $tag })..."
    try {
        $release = Invoke-RestMethod -Uri $apiUrl -Headers @{ 'User-Agent' = 'stethos-installer' } -UseBasicParsing
    } catch {
        throw "Could not reach the GitHub Releases API: $($_.Exception.Message)`nRetry, or download manually: $ReleasesUrl"
    }
    if (-not $tag) { $tag = $release.tag_name }
    $assets = @($release.assets)

    if (Test-Flag $env:STETHOS_TEST_DATA_ONLY) {
        Fetch-TestData $assets $tag $workDir
        return
    }

    # ---- detect the best build for this machine -------------------------------
    $osArch = ''
    try { $osArch = (Get-CimInstance Win32_OperatingSystem -ErrorAction Stop).OSArchitecture } catch {}
    $procArch = $env:PROCESSOR_ARCHITECTURE
    if ($env:PROCESSOR_ARCHITEW6432) { $procArch = $env:PROCESSOR_ARCHITEW6432 }
    if ($osArch -match 'ARM' -or $procArch -eq 'ARM64') {
        throw "No Windows build is shipped for ARM64 (the installers are x64).`nManual download: $ReleasesUrl"
    }
    if ($procArch -notin @('AMD64', 'x86_64')) {
        throw "No Windows build is shipped for architecture '$procArch' (the installers are x64).`nManual download: $ReleasesUrl"
    }

    $gpuName = ''
    $driverVersion = ''
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        try { $gpuName = ((& nvidia-smi --query-gpu=name --format=csv,noheader | Select-Object -First 1) -join '').Trim() } catch {}
        try { $driverVersion = ((& nvidia-smi --query-gpu=driver_version --format=csv,noheader | Select-Object -First 1) -join '').Trim() } catch {}
    }
    if (-not $gpuName) {
        try {
            $gpu = Get-CimInstance Win32_VideoController -ErrorAction Stop |
                Where-Object { $_.Name -match 'NVIDIA' } | Select-Object -First 1
            if ($gpu) { $gpuName = $gpu.Name }
        } catch {}
    }

    $useCuda = $false
    if ($gpuName -match 'NVIDIA') {
        $useCuda = $true
        if ($driverVersion) {
            try {
                if ([version]$driverVersion -lt [version]'527.41') {
                    $useCuda = $false
                    Write-Host "Detected graphics: $gpuName (driver $driverVersion)"
                    Write-Host "That driver predates CUDA 12 support (527.41 or newer), so the CPU build is the right one."
                }
            } catch {}
        }
    }

    if ($useCuda) {
        $exePattern = '^Stethos_.*_x64-setup-cuda\.exe(\.part[0-9][0-9]*)?$'
        $msiPattern = '^Stethos_.*_x64_en-US-cuda\.msi(\.part[0-9][0-9]*)?$'
        $sumsName = 'SHA256SUMS-windows-cuda.txt'
        $exclude = ''
    } else {
        $exePattern = '^Stethos_.*_x64-setup\.exe(\.part[0-9][0-9]*)?$'
        $msiPattern = '^Stethos_.*_x64_en-US\.msi(\.part[0-9][0-9]*)?$'
        $sumsName = 'SHA256SUMS-windows.txt'
        $exclude = '-cuda'
    }

    $selected = @(Select-InstallerAssets $assets $exePattern $exclude)
    $format = 'exe'
    if ($selected.Count -eq 0) {
        $selected = @(Select-InstallerAssets $assets $msiPattern $exclude)
        $format = 'msi'
    }
    if ($selected.Count -eq 0) {
        throw "No Windows installer for this machine in release $tag.`nManual download: $ReleasesUrl"
    }

    Write-Host "Detected: Windows x64$(if ($gpuName) { ', graphics: ' + $gpuName }); build: $(if ($useCuda) { 'CPU + NVIDIA CUDA' } else { 'CPU' })"

    if (Test-Flag $env:STETHOS_DRY_RUN) {
        Write-Host "Dry run - nothing will be downloaded or installed."
        Write-Host "Release: $tag"
        foreach ($asset in $selected) { Write-Host "Asset: $($asset.name)" }
        Write-Host "Checksum file: $sumsName"
        if (Test-Flag $env:STETHOS_SKIP_TEST_DATA) {
            Write-Host "Test data: skipped (STETHOS_SKIP_TEST_DATA)"
        } elseif (Get-AssetUrl $assets $TestDataZip) {
            Write-Host "Test data: $TestDataZip from the release -> $(Get-TestDataDir)"
        } else {
            Write-Host "Test data: test-data/ from the source archive -> $(Get-TestDataDir)"
        }
        return
    }

    # ---- download (joining split parts when the release split the file) -------
    Write-Host "Downloading Stethos $tag..."
    $paths = @()
    foreach ($asset in $selected) {
        $dest = Join-Path $workDir $asset.name
        Write-Host "  $($asset.name)"
        Download-File $asset.browser_download_url $dest
        $paths += $dest
    }

    $firstName = [IO.Path]::GetFileName($paths[0])
    if ($paths.Count -gt 1 -or $firstName -match '\.part[0-9]+$') {
        $pkgName = $firstName -replace '\.part[0-9]+$', ''
        $pkgPath = Join-Path $workDir $pkgName
        Join-PartFiles $paths $pkgPath
        Write-Host "Joined the split installer into $pkgName"
    } else {
        $pkgName = $firstName
        $pkgPath = $paths[0]
    }

    if (-not (Test-DownloadAgainstSums $assets $sumsName $pkgName $pkgPath $workDir)) {
        throw "The download did not match the published checksum ($sumsName). Nothing was installed."
    }

    # ---- install ----------------------------------------------------------------
    Write-Host "Installing $pkgName..."
    if ($format -eq 'exe') {
        $proc = Start-Process -FilePath $pkgPath -ArgumentList '/S' -Wait -PassThru
        if ($proc.ExitCode -ne 0) {
            throw "The installer exited with code $($proc.ExitCode). Run $pkgPath interactively to see why."
        }
    } else {
        $proc = Start-Process -FilePath 'msiexec.exe' -ArgumentList @('/i', "`"$pkgPath`"", '/qn', '/norestart') -Wait -PassThru
        if ($proc.ExitCode -notin @(0, 3010, 1641)) {
            throw "msiexec exited with code $($proc.ExitCode). Run $pkgPath interactively to see why."
        }
    }
    Write-Host "Stethos installed."

    # ---- test data ------------------------------------------------------------
    if (Test-Flag $env:STETHOS_SKIP_TEST_DATA) {
        Write-Host "Skipping the test data (STETHOS_SKIP_TEST_DATA is set)."
        Write-Host "Get it later from $ReleasesUrl (asset: $TestDataZip)."
    } else {
        try {
            Fetch-TestData $assets $tag $workDir
        } catch {
            Write-Host "Stethos is installed, but downloading the test data failed: $($_.Exception.Message)"
            Write-Host "Get it manually: $ReleasesUrl (asset: $TestDataZip)"
            Write-Host "or unpack test-data/ from https://github.com/$Repo/archive/refs/tags/$tag.zip"
            throw "Test data download failed (see above). Stethos itself is installed."
        }
    }

    Write-Host "Launch it:  Start menu -> Stethos"
    Write-Host "Done."
} finally {
    if (Test-Path -LiteralPath $workDir) {
        Remove-Item -LiteralPath $workDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
