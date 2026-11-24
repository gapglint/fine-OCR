; Windows installer for the PyInstaller build in dist\fine_ocr. Built by tools\build_exe.ps1:
;   ISCC.exe /DMyAppVersion=<version> installer\fine_ocr.iss
; Per-user install (no admin rights): %LOCALAPPDATA%\Programs\fine_ocr

#ifndef MyAppVersion
  #define MyAppVersion "0.0.0"
#endif

[Setup]
AppId={{6F3C2A1E-8B4D-4E5A-9C7F-2D1B0A9E8F31}
AppName=fine_ocr
AppVersion={#MyAppVersion}
AppPublisher=gapglint
AppPublisherURL=https://github.com/gapglint/fine-ocr
DefaultDirName={autopf}\fine_ocr
DefaultGroupName=fine_ocr
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=..\dist
OutputBaseFilename=fine_ocr-{#MyAppVersion}-setup
SetupIconFile=..\assets\icon.ico
UninstallDisplayIcon={app}\fine_ocr.exe
LicenseFile=..\LICENSE
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

[Languages]
Name: "korean"; MessagesFile: "compiler:Languages\Korean.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "..\dist\fine_ocr\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\fine_ocr"; Filename: "{app}\fine_ocr.exe"
Name: "{group}\{cm:UninstallProgram,fine_ocr}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\fine_ocr"; Filename: "{app}\fine_ocr.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\fine_ocr.exe"; Description: "{cm:LaunchProgram,fine_ocr}"; Flags: nowait postinstall skipifsilent

; User data (%LOCALAPPDATA%\fine_ocr: added fonts, Hangul glyph cache, log) is kept on uninstall on purpose:
; it holds font files the user added.
