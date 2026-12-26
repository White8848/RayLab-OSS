#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <wchar.h>

// Prefer the private runtime shipped by the Windows installer.
// No shell, network access, registry changes or package installation.
int WINAPI WinMain(HINSTANCE instance, HINSTANCE prev, LPSTR args, int show) {
    static wchar_t dir[32768], python[32768], command[32768];
    int test = strcmp(args, "--self-test") == 0;
    DWORD len = GetModuleFileNameW(NULL, dir, 32768);
    if (!len || len >= 32768) return 2;
    wchar_t* sep = wcsrchr(dir, L'\\');
    if (!sep) return 2;
    *sep = 0;
    if (!SetCurrentDirectoryW(dir) || GetFileAttributesW(L"boot.py") == INVALID_FILE_ATTRIBUTES) {
        if (!test) MessageBoxW(NULL, L"Keep RayLab.exe in the same folder as boot.py.", L"RayLab", MB_ICONERROR);
        return 3;
    }
    if (wcslen(dir) > 32000) return 4;
    wcscpy(python, dir);
    wcscat(python, L"\\runtime\\pythonw.exe");
    if (GetFileAttributesW(python) == INVALID_FILE_ATTRIBUTES &&
        GetFileAttributesW(L"runtime") == INVALID_FILE_ATTRIBUTES) {
        len = GetEnvironmentVariableW(L"USERPROFILE", python, 32768);
        if (len == 0 || len > 32000) return 4;
        wcscat(python, L"\\anaconda3\\pythonw.exe");
    }
    if (GetFileAttributesW(python) == INVALID_FILE_ATTRIBUTES) {
        if (!test) MessageBoxW(NULL, L"Python runtime missing. Please reinstall RayLab.", L"RayLab", MB_ICONERROR);
        return 5;
    }
    swprintf(command,32768,L"\"%ls\" -B -X utf8 boot.py%ls",python,test ? L" --self-test" : L"");
    STARTUPINFOW si={0};
    PROCESS_INFORMATION pi={0};
    si.cb=sizeof(si);
    if (!CreateProcessW(python, command, NULL,NULL,FALSE,0,NULL,dir,&si,&pi)) {
        if (!test) MessageBoxW(NULL, L"Cannot start pythonw.exe.", L"RayLab", MB_ICONERROR);
        return 6;
    }
    CloseHandle(pi.hThread);
    DWORD exitCode=0;
    if (test) {
        WaitForSingleObject(pi.hProcess,INFINITE);
        GetExitCodeProcess(pi.hProcess,&exitCode);
    }
    CloseHandle(pi.hProcess);
    return (int)exitCode;
}
