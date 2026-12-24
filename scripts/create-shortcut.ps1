<#
.SYNOPSIS
    Creates a Windows Desktop shortcut for Scanlate (Tkinter desktop app).
#>
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Target = Join-Path $RepoRoot "Launch Scanlate.bat"
if (-not (Test-Path $Target)) {
    throw "Launcher not found: $Target"
}
$Desktop = [Environment]::GetFolderPath("Desktop")
$ShortcutPath = Join-Path $Desktop "Scanlate.lnk"
$Shell = New-Object -ComObject WScript.Shell
$Shortcut = $Shell.CreateShortcut($ShortcutPath)
$Shortcut.TargetPath = $Target
$Shortcut.WorkingDirectory = $RepoRoot
$Shortcut.Description = "Scanlate - Local Multi-Agent Manga & Comic Translation"
$Shortcut.Save()
Write-Host "Created shortcut: $ShortcutPath" -ForegroundColor Green
