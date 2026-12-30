@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "BASE=https://github.com/drownedsnake/yolov11-customer-flow/releases/download/flow26-v1.0.0"
set "ZIP=Flow26-GPU-Windows-x64.zip"
set "SHA=75d795f3391cf6c9162889ee4a0bb3072cc324b237d3fa1d6b8489bdde7b3800"
set "PS=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
set "WORK=.Flow26-%RANDOM%-%RANDOM%.partial"
pushd "%~dp0" || goto unavailable

echo Flow26 for Windows x64
echo Keep both parts and this script in the same writable folder.
echo If downloading both parts, allow 7 GB free before extraction.
if exist "%ZIP%" goto existing
mkdir "%WORK%" || goto failed

echo [1/3] Checking part 1...
call :part 001 1600000000 || goto incomplete
echo [2/3] Checking part 2...
call :part 002 1593175095 || goto incomplete
echo [3/3] Joining the two parts...
copy /b "%ZIP%.001"+"%ZIP%.002" "%WORK%\%ZIP%" >nul || goto incomplete
call :verify "%WORK%\%ZIP%" || goto incomplete
call :publish "%ZIP%" || goto incomplete
rd "%WORK%"
goto success

:existing
echo Found an existing ZIP. Checking it without changing it.
call :verify "%ZIP%" || goto failed

:success
echo.
echo Verified: %ZIP%
echo Right-click the ZIP next to this script and choose Extract All.
popd
pause
exit /b 0

:part
set "FILE=%ZIP%.%~1"
if exist "%FILE%" (
    echo Reusing %FILE%
    call :length "%FILE%" %~2 || exit /b 1
    exit /b 0
)
echo Downloading %FILE% ...
"%SystemRoot%\System32\curl.exe" -q -fL --retry 5 --retry-all-errors --retry-delay 3 --connect-timeout 30 --proto "=https" --proto-redir "=https" --progress-bar -o "%WORK%\%FILE%" "%BASE%/%FILE%" || exit /b 1
call :length "%WORK%\%FILE%" %~2 || exit /b 1
call :publish "%FILE%" || exit /b 1
exit /b 0

:length
for %%F in ("%~1") do if not "%%~zF"=="%~2" (
    echo Invalid size for %%~nxF. Expected %~2 bytes, found %%~zF.
    exit /b 1
)
exit /b 0

:verify
call :length "%~1" 3193175095 || exit /b 1
echo Checking SHA-256. This may take a minute...
"%PS%" -NoProfile -NonInteractive -Command "$ErrorActionPreference='Stop'; $stream=[IO.File]::OpenRead([IO.Path]::Combine($PWD.Path,'%~1')); $hasher=[Security.Cryptography.SHA256]::Create(); try { $actual=[BitConverter]::ToString($hasher.ComputeHash($stream)).Replace('-','') } finally { $stream.Dispose(); $hasher.Dispose() }; if ($actual -ne '%SHA%') { throw 'SHA-256 mismatch. Do not extract this file.' }" || exit /b 1
exit /b 0

:publish
rem File.Move fails if the destination appeared while we were working.
"%PS%" -NoProfile -NonInteractive -Command "$ErrorActionPreference='Stop'; [IO.File]::Move((Join-Path $PWD '%WORK%\%~1'), (Join-Path $PWD '%~1'))" || exit /b 1
exit /b 0

:incomplete
rd "%WORK%" 2>nul
if exist "%WORK%\" echo Incomplete files are in %WORK%. Do not extract them.
:failed
popd
:unavailable
echo Download or verification failed. Existing files were not replaced.
echo Check disk space and the connection. Move any invalid files aside and retry.
pause
exit /b 1
