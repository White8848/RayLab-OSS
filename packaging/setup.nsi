Unicode true
RequestExecutionLevel user
ManifestDPIAware true
SetCompressor /FINAL zlib

!include "MUI2.nsh"
!include "FileFunc.nsh"
!include "x64.nsh"

!ifndef STAGE
  !error "Pass /DSTAGE=<absolute application directory>"
!endif
!ifndef OUTPUT
  !error "Pass /DOUTPUT=<absolute installer path>"
!endif

!define APP_NAME "RayLab Beta"
!define VERSION "0.1.0-beta.7"
!define UNINSTALL_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\RayLabBeta"
!define TEST_MARKER ".raylab-testmode"

Name "${APP_NAME} ${VERSION}"
OutFile "${OUTPUT}"
InstallDir "$LOCALAPPDATA\Programs\${APP_NAME}"
BrandingText "RayLab  ·  Windows x64"
VIProductVersion "0.1.0.7"
VIAddVersionKey /LANG=2052 "ProductName" "${APP_NAME}"
VIAddVersionKey /LANG=2052 "ProductVersion" "${VERSION}"
VIAddVersionKey /LANG=2052 "FileVersion" "${VERSION}"
VIAddVersionKey /LANG=2052 "FileDescription" "RayLab 光学仿真工作台安装程序"
VIAddVersionKey /LANG=2052 "LegalCopyright" "RayLab"

!define MUI_ICON "${STAGE}\native\raylab.ico"
!define MUI_UNICON "${STAGE}\native\raylab.ico"
!define MUI_ABORTWARNING
!define MUI_WELCOMEPAGE_TITLE "安装 RayLab 光学仿真工作台"
!define MUI_WELCOMEPAGE_TEXT "此向导将为当前用户安装 RayLab ${VERSION} 测试版。$\r$\n$\r$\n安装包包含运行环境。安装前请关闭已打开的 RayLab 窗口。$\r$\n$\r$\n点击“下一步”继续。"
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!define MUI_FINISHPAGE_RUN "$INSTDIR\RayLab.exe"
!define MUI_FINISHPAGE_RUN_TEXT "启动 RayLab"
!define MUI_FINISHPAGE_RUN_NOTCHECKED
!define MUI_FINISHPAGE_SHOWREADME
!define MUI_FINISHPAGE_SHOWREADME_TEXT "创建桌面快捷方式"
!define MUI_FINISHPAGE_SHOWREADME_FUNCTION AddDesktopShortcut
!define MUI_FINISHPAGE_SHOWREADME_NOTCHECKED
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_UNPAGE_FINISH
!insertmacro MUI_LANGUAGE "SimpChinese"

Var TestMode

Function .onInit
  ${IfNot} ${IsNativeAMD64}
    MessageBox MB_ICONSTOP|MB_OK "请在 Windows x64 系统上安装 RayLab。" /SD IDOK
    SetErrorLevel 2
    Abort
  ${EndIf}
  SetShellVarContext current
  SetRegView 64
  StrCpy $TestMode 0
  ${GetParameters} $0
  ClearErrors
  ${GetOptions} $0 "/TESTMODE" $1
  ${IfNot} ${Errors}
    StrCpy $TestMode 1
  ${EndIf}
  ClearErrors
FunctionEnd

Function AddDesktopShortcut
  ${If} $TestMode == 0
    SetOutPath "$INSTDIR"
    CreateShortcut "$DESKTOP\${APP_NAME}.lnk" "$INSTDIR\RayLab.exe"
    ${IfNot} ${Errors}
      WriteRegDWORD HKCU "${UNINSTALL_KEY}" "DesktopShortcut" 1
    ${EndIf}
  ${EndIf}
FunctionEnd

Section "RayLab"
  ${If} ${FileExists} "$INSTDIR\*.*"
    ${IfNot} ${FileExists} "$INSTDIR\Uninstall.exe"
    ${OrIfNot} ${FileExists} "$INSTDIR\runtime\wheels.lock"
      MessageBox MB_ICONSTOP|MB_OK "该目录已有其他文件。请为 RayLab 选择空目录。" /SD IDOK
      SetErrorLevel 3
      Abort
    ${EndIf}
  ${EndIf}
  ; Keep disposable smoke tests isolated from the registered installation.
  ${If} $TestMode == 1
    ReadRegStr $0 HKCU "${UNINSTALL_KEY}" "InstallLocation"
    ${If} $0 == $INSTDIR
      SetErrorLevel 3
      Abort "请使用单独的测试安装目录。"
    ${EndIf}
    ClearErrors
  ${ElseIf} ${FileExists} "$INSTDIR\${TEST_MARKER}"
    SetErrorLevel 3
    Abort "该目录用于安装测试，请选择其他目录。"
  ${EndIf}

  SetOutPath "$INSTDIR"
  SetOverwrite on
  File /r "${STAGE}\*"
  ${If} ${Errors}
    SetErrorLevel 4
    Abort "无法写入程序文件。请检查安装目录和可用空间。"
  ${EndIf}

  ${If} $TestMode == 1
    FileOpen $0 "$INSTDIR\${TEST_MARKER}" w
    ${If} ${Errors}
      SetErrorLevel 5
      Abort "无法创建测试安装标记。"
    ${EndIf}
    FileWrite $0 "${VERSION}"
    FileClose $0
  ${EndIf}
  WriteUninstaller "$INSTDIR\Uninstall.exe"
  ${If} ${Errors}
    SetErrorLevel 6
    Abort "无法创建卸载程序。"
  ${EndIf}

  ${If} $TestMode == 0
    CreateDirectory "$SMPROGRAMS\${APP_NAME}"
    CreateShortcut "$SMPROGRAMS\${APP_NAME}\${APP_NAME}.lnk" "$INSTDIR\RayLab.exe"
    CreateShortcut "$SMPROGRAMS\${APP_NAME}\卸载 ${APP_NAME}.lnk" "$INSTDIR\Uninstall.exe"
    WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayName" "${APP_NAME} (x64)"
    WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayVersion" "${VERSION}"
    WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayIcon" "$INSTDIR\RayLab.exe,0"
    WriteRegStr HKCU "${UNINSTALL_KEY}" "InstallLocation" "$INSTDIR"
    WriteRegStr HKCU "${UNINSTALL_KEY}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
    WriteRegStr HKCU "${UNINSTALL_KEY}" "QuietUninstallString" '"$INSTDIR\Uninstall.exe" /S'
    WriteRegDWORD HKCU "${UNINSTALL_KEY}" "NoModify" 1
    WriteRegDWORD HKCU "${UNINSTALL_KEY}" "NoRepair" 1
  ${EndIf}
SectionEnd

Section "Uninstall"
  SetShellVarContext current
  SetRegView 64
  SetOutPath "$TEMP"
  ${IfNot} ${FileExists} "$INSTDIR\${TEST_MARKER}"
    ; If another copy is now registered, its shortcuts belong to that copy.
    ReadRegStr $0 HKCU "${UNINSTALL_KEY}" "InstallLocation"
    ${If} $0 == $INSTDIR
      ReadRegDWORD $1 HKCU "${UNINSTALL_KEY}" "DesktopShortcut"
      ${If} $1 == 1
        Delete "$DESKTOP\${APP_NAME}.lnk"
      ${EndIf}
      Delete "$SMPROGRAMS\${APP_NAME}\${APP_NAME}.lnk"
      Delete "$SMPROGRAMS\${APP_NAME}\卸载 ${APP_NAME}.lnk"
      RMDir "$SMPROGRAMS\${APP_NAME}"
      DeleteRegKey HKCU "${UNINSTALL_KEY}"
    ${EndIf}
  ${EndIf}
  ; The manifest removes only packaged files, then empty directories.
  !include "${STAGE}\..\remove-files.nsh"
  Delete "$INSTDIR\${TEST_MARKER}"
  Delete "$INSTDIR\Uninstall.exe"
  RMDir "$INSTDIR"
SectionEnd
