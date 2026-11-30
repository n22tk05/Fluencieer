; Fluencieer Windows Installer & 1-Click Complete Uninstaller (Inno Setup 6)
;
; Build steps:
;   1. Build Fluencieer.exe via PyInstaller:
;        cd local-server
;        .venv\Scripts\pyinstaller.exe packaging\Fluencieer.spec --noconfirm
;   2. Compile installer with Inno Setup (ISCC.exe):
;        iscc local-server\packaging\Fluencieer-Setup.iss
;
; Uninstall guarantee:
;   Clicking "Uninstall" in Windows Settings / Apps & Features automatically:
;   - Stops running Fluencieer.exe and llama-server.exe processes
;   - Removes HKCU Run autostart registry key
;   - Deletes GEMINI_API_KEY from Windows Credential Manager
;   - Deletes %LOCALAPPDATA%\Fluencieer (all models, binaries, caches, logs)
;   - Deletes the entire installation folder {app} (0 leftover files)

#define MyAppName "Fluencieer"
#define MyAppVersion "0.1.0"
#define MyAppPublisher "Fluencieer"
#define MyAppExeName "Fluencieer.exe"

[Setup]
AppId={{8F6C3E1A-4D2B-4B9E-9A1C-5E7D2F8B1C40}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={localappdata}\Programs\{#MyAppName}
DefaultGroupName={#MyAppName}
PrivilegesRequired=lowest
DisableProgramGroupPage=yes
OutputDir=..\dist-installer
OutputBaseFilename=Fluencieer-Setup-{#MyAppVersion}
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
UninstallDisplayIcon={app}\{#MyAppExeName}
UninstallDisplayName={#MyAppName} (Local Teleprompter Server)

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a &Desktop shortcut"; GroupDescription: "Additional icons:"
Name: "autostart"; Description: "Start Fluencieer automatically when Windows starts"; GroupDescription: "Startup:"

[Files]
Source: "..\dist\Fluencieer\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\Uninstall {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Registry]
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "{#MyAppName}"; ValueData: """{app}\{#MyAppExeName}"""; Flags: uninsdeletevalue; Tasks: autostart

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "Launch {#MyAppName} in System Tray"; Flags: nowait postinstall skipifsilent

[UninstallRun]
; Automatically kill running Fluencieer/llama-server, wipe Windows Credential Manager key,
; remove Startup key, and delete %LOCALAPPDATA%\Fluencieer before uninstalling program files
Filename: "{app}\{#MyAppExeName}"; Parameters: "--cleanup-all"; Flags: runhidden waituntilterminated; RunOnceId: "FluencieerCompleteCleanup"

[UninstallDelete]
; Guarantee 100% clean removal of all downloaded models, logs, caches, and program directory
Type: filesandordirs; Name: "{localappdata}\{#MyAppName}"
Type: filesandordirs; Name: "{app}"
