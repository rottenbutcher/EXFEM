; EXFEM Windows installer (Inno Setup 6.3 or newer).
; Build it with installer\build.ps1, which first downloads uv.exe and builds the gfem wheel
; into installer\build\. GitHub Actions (.github/workflows/installer.yml) does the same for
; every v* tag and attaches EXFEM-Setup.exe to the release.
;
; The installer copies EXFEM, then downloads a private Python and all libraries into the
; install folder (tools\install_runtime.ps1). Silent install:
;   EXFEM-Setup.exe /VERYSILENT /SUPPRESSMSGBOXES [/DIR="D:\EXFEM"] [/WORKDIR="D:\EXFEM projects"]
;                   [/TASKS="desktopicon,ai"] [/ALLUSERS]

#define AppName "EXFEM"
#ifndef AppVersion
  #define AppVersion "0.3.1"
#endif
#define AppURL "https://github.com/rottenbutcher/EXFEM"
#define HasKorean FileExists(AddBackslash(CompilerPath) + "Languages\Korean.isl")

[Setup]
AppId={{6B0E3C55-2F7A-4D1B-9C3E-5A8E1F0D7C21}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher=EXFEM
AppPublisherURL={#AppURL}
AppSupportURL={#AppURL}/issues
AppUpdatesURL={#AppURL}/releases
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
DisableWelcomePage=no
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=commandline
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
LicenseFile=..\LICENSE
OutputDir=build
OutputBaseFilename=EXFEM-Setup
SetupIconFile=exfem.ico
UninstallDisplayIcon={app}\exfem.ico
UninstallDisplayName={#AppName}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ShowLanguageDialog=auto
ExtraDiskSpaceRequired=2500000000
SetupLogging=yes
; Inno Setup 6.6+ enables Redirection Guard by default and child processes inherit it. uv links
; the managed Python with a directory junction, which Redirection Guard refuses to traverse
; ("untrusted mount point", os error 448), so the runtime setup could never create Python.
RedirectionGuard=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
#if HasKorean
Name: "korean"; MessagesFile: "compiler:Languages\Korean.isl"
#endif

[CustomMessages]
english.ModeTitle=Installation type
english.ModeDesc=Choose how EXFEM should be installed.
english.ModeSub=Quick install uses the recommended settings. Custom install lets you choose the folders and options.
english.ModeQuick=Quick install (recommended): install for this user with all features and a desktop shortcut
english.ModeCustom=Custom install: choose the install folder, the project folder and the options
english.WorkTitle=Project folder
english.WorkDesc=Where should EXFEM keep your projects and results?
english.WorkSub=EXFEM saves projects, imported CAD files and results in this folder. It is kept when EXFEM is uninstalled.
english.GroupOptions=Options:
english.TaskAI=AI CAD / AI simulation with an API key (Anthropic and OpenAI libraries)
english.ShellName=EXFEM Shell (command line)
english.RepairName=Repair EXFEM (download the libraries again)
english.ExamplesName=EXFEM Examples
english.Downloading=Downloading Python and the solver libraries (about 1-1.5 GB). The console window shows the progress; this usually takes 3-15 minutes...
english.RetryFail=Downloading the EXFEM libraries failed.
english.RetryHint=Check your internet connection and click Retry. Click Cancel to finish now; you can run "Repair EXFEM" from the Start menu later.
english.PartialMsg=EXFEM was installed, but its libraries are not complete yet. Run "Repair EXFEM" from the Start menu when you are online.
english.LaunchNow=Start EXFEM now
english.ReadyWork=Project folder:
english.ReadyNet=Python and the libraries will be downloaded during installation (internet connection required, about 1-1.5 GB).
#if HasKorean
korean.ModeTitle=설치 방식
korean.ModeDesc=EXFEM을 어떻게 설치할지 선택하세요.
korean.ModeSub=빠른 설치는 권장 설정을 그대로 사용합니다. 사용자 지정 설치에서는 폴더와 옵션을 직접 고를 수 있습니다.
korean.ModeQuick=빠른 설치 (권장): 현재 사용자용으로 모든 기능과 바탕화면 바로가기를 설치합니다
korean.ModeCustom=사용자 지정 설치: 설치 폴더, 프로젝트 폴더, 옵션을 직접 선택합니다
korean.WorkTitle=프로젝트 폴더
korean.WorkDesc=EXFEM 프로젝트와 해석 결과를 어디에 저장할까요?
korean.WorkSub=프로젝트, 가져온 CAD 파일, 해석 결과가 이 폴더에 저장됩니다. EXFEM을 제거해도 이 폴더는 남습니다.
korean.GroupOptions=옵션:
korean.TaskAI=API 키로 쓰는 AI CAD / AI 해석 (Anthropic, OpenAI 라이브러리)
korean.ShellName=EXFEM Shell (명령줄)
korean.RepairName=EXFEM 복구 (라이브러리 다시 받기)
korean.ExamplesName=EXFEM 예제
korean.Downloading=Python과 해석 라이브러리를 내려받는 중입니다 (약 1~1.5 GB). 진행 상황은 콘솔 창에 표시되며 보통 3~15분 걸립니다...
korean.RetryFail=EXFEM 라이브러리를 내려받지 못했습니다.
korean.RetryHint=인터넷 연결을 확인한 뒤 [다시 시도]를 누르세요. [취소]를 누르면 지금 설치를 마치고, 나중에 시작 메뉴의 "EXFEM 복구"로 다시 받을 수 있습니다.
korean.PartialMsg=EXFEM은 설치되었지만 라이브러리가 아직 다 받아지지 않았습니다. 인터넷에 연결된 상태에서 시작 메뉴의 "EXFEM 복구"를 실행하세요.
korean.LaunchNow=지금 EXFEM 실행
korean.ReadyWork=프로젝트 폴더:
korean.ReadyNet=설치 중에 Python과 라이브러리를 내려받습니다 (인터넷 연결 필요, 약 1~1.5 GB).
#endif

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"
Name: "ai"; Description: "{cm:TaskAI}"; GroupDescription: "{cm:GroupOptions}"

[InstallDelete]
Type: files; Name: "{app}\packages\gfem-*.whl"

[Files]
Source: "build\uv\uv.exe"; DestDir: "{app}\tools"; Flags: ignoreversion
Source: "install_runtime.ps1"; DestDir: "{app}\tools"; Flags: ignoreversion
Source: "build\wheel\gfem-*.whl"; DestDir: "{app}\packages"; Flags: ignoreversion
Source: "exfem_launcher.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "exfem_shell.cmd"; DestDir: "{app}"; Flags: ignoreversion
Source: "exfem.ico"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\examples\*"; DestDir: "{app}\examples"; Excludes: "out,__pycache__,*.pyc"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\README.md"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\runtime\Scripts\python.exe"; Parameters: """{app}\exfem_launcher.py"""; WorkingDir: "{app}"; IconFilename: "{app}\exfem.ico"; Comment: "Start EXFEM"
Name: "{group}\{cm:ShellName}"; Filename: "{cmd}"; Parameters: "/k ""{app}\exfem_shell.cmd"""; WorkingDir: "{app}"; IconFilename: "{app}\exfem.ico"
Name: "{group}\{cm:ExamplesName}"; Filename: "{app}\examples"
Name: "{group}\{cm:RepairName}"; Filename: "{sys}\WindowsPowerShell\v1.0\powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\tools\install_runtime.ps1"" -AppDir ""{app}"" -Extras ""{code:GetExtras}"" -Pause"; IconFilename: "{app}\exfem.ico"
Name: "{group}\{cm:UninstallProgram,{#AppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\runtime\Scripts\python.exe"; Parameters: """{app}\exfem_launcher.py"""; WorkingDir: "{app}"; IconFilename: "{app}\exfem.ico"; Comment: "Start EXFEM"; Tasks: desktopicon

[Run]
Filename: "{app}\runtime\Scripts\python.exe"; Parameters: """{app}\exfem_launcher.py"""; WorkingDir: "{app}"; Description: "{cm:LaunchNow}"; Flags: postinstall nowait skipifsilent; Check: RuntimeReady

[UninstallDelete]
Type: filesandordirs; Name: "{app}\runtime"
Type: filesandordirs; Name: "{app}\python"
Type: files; Name: "{app}\install.log"
Type: files; Name: "{app}\exfem.ini"
Type: dirifempty; Name: "{app}"

[Code]
var
  ModePage: TInputOptionWizardPage;
  WorkDirPage: TInputDirWizardPage;
  RuntimeOK: Boolean;

function IsQuick: Boolean;
begin
  Result := ModePage.Values[0];
end;

function GetExtras(Param: String): String;
begin
  if WizardIsTaskSelected('ai') then
    Result := 'all,ai'
  else
    Result := 'all';
end;

function RuntimeReady: Boolean;
begin
  Result := RuntimeOK;
end;

function DefaultWorkDir: String;
begin
  Result := ExpandConstant('{param:WORKDIR|}');
  if Result = '' then
  begin
    if IsAdminInstallMode then
      Result := '%USERPROFILE%\Documents\EXFEM'   { expanded per user by the launcher }
    else
      Result := ExpandConstant('{userdocs}') + '\EXFEM';
  end;
end;

procedure InitializeWizard;
begin
  ModePage := CreateInputOptionPage(wpLicense, CustomMessage('ModeTitle'), CustomMessage('ModeDesc'),
    CustomMessage('ModeSub'), True, False);
  ModePage.Add(CustomMessage('ModeQuick'));
  ModePage.Add(CustomMessage('ModeCustom'));
  ModePage.Values[0] := True;

  WorkDirPage := CreateInputDirPage(wpSelectDir, CustomMessage('WorkTitle'), CustomMessage('WorkDesc'),
    CustomMessage('WorkSub'), False, '');
  WorkDirPage.Add('');
  WorkDirPage.Values[0] := GetPreviousData('WorkDir', DefaultWorkDir);
end;

procedure RegisterPreviousData(PreviousDataKey: Integer);
begin
  SetPreviousData(PreviousDataKey, 'WorkDir', WorkDirPage.Values[0]);
end;

function ShouldSkipPage(PageID: Integer): Boolean;
begin
  Result := False;
  if IsQuick then
    if (PageID = wpSelectDir) or (PageID = WorkDirPage.ID) or (PageID = wpSelectTasks) or
       (PageID = wpSelectProgramGroup) then
      Result := True;
end;

function UpdateReadyMemo(Space, NewLine, MemoUserInfoInfo, MemoDirInfo, MemoTypeInfo,
  MemoComponentsInfo, MemoGroupInfo, MemoTasksInfo: String): String;
begin
  Result := MemoDirInfo + NewLine + NewLine +
    CustomMessage('ReadyWork') + NewLine + Space + WorkDirPage.Values[0] + NewLine + NewLine;
  if MemoTasksInfo <> '' then
    Result := Result + MemoTasksInfo + NewLine + NewLine;
  Result := Result + CustomMessage('ReadyNet');
end;

procedure WriteSettings;
var
  Lines: TArrayOfString;
begin
  SetArrayLength(Lines, 4);
  Lines[0] := '[launcher]';
  Lines[1] := 'workdir = ' + WorkDirPage.Values[0];
  Lines[2] := 'port = 8765';
  Lines[3] := 'extras = ' + GetExtras('');
  SaveStringsToUTF8File(ExpandConstant('{app}\exfem.ini'), Lines, False);
end;

function RunRuntimeSetup: Boolean;
var
  ResultCode, ShowCmd: Integer;
  Params: String;
begin
  Params := '-NoProfile -ExecutionPolicy Bypass -File "' + ExpandConstant('{app}\tools\install_runtime.ps1') +
    '" -AppDir "' + ExpandConstant('{app}') + '" -Extras "' + GetExtras('') + '"';
  if WizardSilent then
    ShowCmd := SW_HIDE
  else
    ShowCmd := SW_SHOWNORMAL;
  Log('Runtime setup: powershell.exe ' + Params);
  Result := Exec(ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe'), Params,
    ExpandConstant('{app}'), ShowCmd, ewWaitUntilTerminated, ResultCode) and (ResultCode = 0);
  Log(Format('Runtime setup exit code: %d', [ResultCode]));
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  Msg: String;
begin
  if CurStep = ssPostInstall then
  begin
    WriteSettings;
    WizardForm.StatusLabel.Caption := CustomMessage('Downloading');
    WizardForm.ProgressGauge.Style := npbstMarquee;
    RuntimeOK := RunRuntimeSetup;
    while not RuntimeOK do
    begin
      { no line may start with '#': the preprocessor would read it as a directive }
      Msg := CustomMessage('RetryFail') + #13#10#13#10 + ExpandConstant('{app}\install.log') + #13#10#13#10 +
        CustomMessage('RetryHint');
      if SuppressibleMsgBox(Msg, mbError, MB_RETRYCANCEL, IDCANCEL) = IDRETRY then
        RuntimeOK := RunRuntimeSetup
      else
        Break;
    end;
    WizardForm.ProgressGauge.Style := npbstNormal;
    if not RuntimeOK then
      SuppressibleMsgBox(CustomMessage('PartialMsg'), mbInformation, MB_OK, IDOK);
  end;
end;
