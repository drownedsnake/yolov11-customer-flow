/* Windows x64 portable launcher. Build with a MinGW-compatible C compiler.
   zig cc -target x86_64-windows-gnu -Os -s -municode -Wl,--subsystem,windows windows/launcher.c -o Flow26.exe */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <wchar.h>

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE previous, PWSTR args, int show) {
    WCHAR path[32768], folder[32768], tcl[32768], tk[32768];
    DWORD n = GetModuleFileNameW(NULL, folder, 32768);
    if (!n || n > 32600 || !wcsrchr(folder, L'\\')) goto failure;
    *wcsrchr(folder, L'\\') = 0;
    if (!SetCurrentDirectoryW(folder)) goto failure;
    swprintf(path, 32768, L"%ls\\python\\pythonw.exe", folder);
    swprintf(tcl, 32768, L"%ls\\python\\tcl\\tcl8.6", folder);
    swprintf(tk, 32768, L"%ls\\python\\tcl\\tk8.6", folder);
    SetEnvironmentVariableW(L"TCL_LIBRARY", tcl);
    SetEnvironmentVariableW(L"TK_LIBRARY", tk);
    SetEnvironmentVariableW(L"PYTHONHOME", NULL);
    SetEnvironmentVariableW(L"PYTHONPATH", NULL);
    SetEnvironmentVariableW(L"PYTHONUTF8", L"1");
    WCHAR command[] = L"\"python\\pythonw.exe\" -s -B local_app.py";
    STARTUPINFOW info = {0};
    PROCESS_INFORMATION app = {0};
    info.cb = sizeof(info);
    if (!CreateProcessW(path, command, NULL, NULL, FALSE, 0, NULL, folder, &info, &app)) goto failure;
    CloseHandle(app.hThread);
    WaitForSingleObject(app.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(app.hProcess, &code);
    CloseHandle(app.hProcess);
    if (code == 0) return 0;
failure:
    MessageBoxW(NULL, L"请完整解压到本地文件夹。如仍无法启动，请双击 start.cmd 查看报错。",
                L"Flow26", MB_ICONERROR | MB_OK);
    return 1;
}
