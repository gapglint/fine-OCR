# Build the Windows desktop app into dist\fine_ocr\ and zip it. Run from the repo root.
# No UPX: compressed PyInstaller exes trigger Defender ML false positives.
$ErrorActionPreference = "Continue"  # PyInstaller logs to stderr; check exit codes instead
python tools\make_icon.py
python -m PyInstaller run_app.py --name fine_ocr --onedir --windowed --noconfirm --clean --noupx `
  --icon assets\icon.ico `
  --add-data "fine_ocr\static;fine_ocr\static" `
  --add-data "fine_ocr\models;fine_ocr\models" `
  --exclude-module tkinter --exclude-module matplotlib --exclude-module scipy --exclude-module pymupdf --exclude-module fitz `
  --exclude-module pandas --exclude-module jedi --exclude-module IPython --exclude-module pydantic --exclude-module pydantic_core `
  --exclude-module lxml --exclude-module sqlite3 --exclude-module PIL.ImageQt --exclude-module PyQt5 --exclude-module PySide6
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }
$ver = (python -c "import fine_ocr; print(getattr(fine_ocr, '__version__', '0.0.0'))").Trim()
Compress-Archive -Path dist\fine_ocr -DestinationPath "dist\fine_ocr-$ver-windows-x64.zip" -Force

# Installer (Inno Setup 6: winget install JRSoftware.InnoSetup)
$iscc = @("$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe", "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe", "$env:ProgramFiles\Inno Setup 6\ISCC.exe") |
  Where-Object { Test-Path $_ } | Select-Object -First 1
if ($iscc) {
  & $iscc /Q "/DMyAppVersion=$ver" installer\fine_ocr.iss
  if ($LASTEXITCODE -ne 0) { throw "Inno Setup failed" }
} else {
  Write-Warning "Inno Setup not found: setup.exe skipped (zip only)"
}
Get-ChildItem dist\fine_ocr-$ver-* | Select-Object Name, @{n="MB"; e={[math]::Round($_.Length / 1MB, 1)}}
