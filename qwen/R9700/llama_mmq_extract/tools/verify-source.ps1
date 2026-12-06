$ErrorActionPreference = 'Stop'
$root = Join-Path $PSScriptRoot '..\upstream'
$manifest = Join-Path $root 'FILE_SHA256.txt'
$failed = 0
Get-Content -LiteralPath $manifest | ForEach-Object {
    $hash, $relative = $_ -split '  ', 2
    $actual = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $root $relative)).Hash.ToLowerInvariant()
    if ($actual -ne $hash) {
        Write-Error "hash mismatch: $relative" -ErrorAction Continue
        $failed++
    }
}
if ($failed) { exit 1 }
Write-Output 'upstream source hashes verified'
