; installer/app.iss
; ─── Instalador do Portugal Narrator Pro (Inno Setup 6/7) ────────────────────
;
; Este script não é corrido à mão: installer/build_installer.py prepara a pasta
; de staging (runtime Python embutido + app + sons) e chama o ISCC com
;   /DStageDir=... /DOutputDir=... /DAppVersion=... /DIconFile=...
;
; Instalação por utilizador em %LOCALAPPDATA% porque a app escreve análises,
; vozes e audiolivros dentro da própria pasta (Program Files seria só leitura).

#define AppName "Portugal Narrator Pro"
; AppVersion vem do build_installer.py (/DAppVersion=...): não há aqui um
; segundo valor que possa ficar dessincronizado.
#define AppPublisher "Portugal Narrator"
#ifndef StageDir
  #define StageDir "build\stage"
#endif
#ifndef OutputDir
  #define OutputDir "dist"
#endif
#ifndef IconFile
  #define IconFile ""
#endif

[Setup]
AppId={{8F2C1B54-6E1D-4E2A-9C3B-7D5A1B0C9E44}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher={#AppPublisher}
VersionInfoVersion={#AppVersion}
DefaultDirName={localappdata}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
DisableWelcomePage=no
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir={#OutputDir}
OutputBaseFilename=PortugalNarratorPro_Setup_{#AppVersion}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
SetupIconFile={#IconFile}
UninstallDisplayName={#AppName}
UninstallDisplayIcon={app}\Portugal Narrator Pro.exe
CloseApplications=yes
RestartApplications=no
AllowNoIcons=yes

[Languages]
Name: "portuguese"; MessagesFile: "compiler:Languages\Portuguese.isl"

[Tasks]
Name: "desktopicon"; Description: "Criar um atalho no ambiente de trabalho"; \
    GroupDescription: "Atalhos:"; Flags: unchecked

[Files]
Source: "{#StageDir}\*"; DestDir: "{app}"; \
    Flags: ignoreversion recursesubdirs createallsubdirs

[Dirs]
; Pastas onde a app escreve em execução (por utilizador, sem admin).
Name: "{app}\analyses"; Permissions: users-modify
Name: "{app}\analyses\covers"; Permissions: users-modify
Name: "{app}\voices"; Permissions: users-modify
Name: "{app}\temp_audio_chunks"; Permissions: users-modify
Name: "{app}\models"; Permissions: users-modify

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\Portugal Narrator Pro.exe"; \
    WorkingDir: "{app}"; IconFilename: "{app}\app.ico"
Name: "{group}\{#AppName} (consola)"; Filename: "{app}\Portugal Narrator Pro (consola).exe"; \
    WorkingDir: "{app}"; IconFilename: "{app}\app.ico"
Name: "{group}\Descarregar pesos XTTS (se necessário)"; \
    Filename: "{app}\runtime\python.exe"; \
    Parameters: """{app}\tts\download_xtts.py"""; WorkingDir: "{app}"
Name: "{group}\LEIA-ME"; Filename: "{app}\LEIA-ME.txt"
Name: "{group}\Abrir pasta de dados"; Filename: "{app}"
Name: "{group}\Desinstalar {#AppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\Portugal Narrator Pro.exe"; \
    WorkingDir: "{app}"; IconFilename: "{app}\app.ico"; Tasks: desktopicon

[Run]
Filename: "{app}\LEIA-ME.txt"; Description: "Ver o LEIA-ME"; \
    Flags: postinstall shellexec skipifsilent unchecked
Filename: "{app}\Portugal Narrator Pro.exe"; Description: "Abrir {#AppName}"; \
    Flags: postinstall nowait skipifsilent shellexec

[UninstallDelete]
; Só o que o instalador criou; análises, vozes e audiolivros ficam guardados.
Type: filesandordirs; Name: "{app}\runtime"
Type: filesandordirs; Name: "{app}\__pycache__"

[Code]
function OllamaInstalado(): Boolean;
begin
  Result :=
    FileExists(ExpandConstant('{localappdata}\Programs\Ollama\ollama.exe')) or
    FileExists(ExpandConstant('{pf}\Ollama\ollama.exe')) or
    FileExists(ExpandConstant('{pf32}\Ollama\ollama.exe'));
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  Aviso: String;
begin
  if CurStep = ssPostInstall then
  begin
    if not OllamaInstalado() then
    begin
      Aviso :=
        'O Ollama não foi encontrado nesta máquina.' + #13#10#13#10 +
        'A app usa-o para analisar o livro (personagens, emoções, sons).' + #13#10 +
        'Instala-o em https://ollama.com e depois corre:' + #13#10 +
        '    ollama pull gemma4:26b' + #13#10#13#10 +
        'Também é necessária uma GPU NVIDIA com 12 GB+ de VRAM.' + #13#10 +
        'Podes abrir a app na mesma, mas a análise não funciona sem isto.';
      MsgBox(Aviso, mbInformation, MB_OK);
    end;
  end;
end;
