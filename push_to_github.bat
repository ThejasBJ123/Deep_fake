@echo off
SETLOCAL EnableDelayedExpansion

echo ===================================================
echo 🚀 DeepFake Project GitHub Push Utility
echo ===================================================

:: 1. Check if Git is installed
where git >nul 2>nul
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Git is not installed or not in your system PATH.
    echo Please install Git from https://git-scm.com/ and try again.
    pause
    exit /b 1
)

:: 2. Check if .git exists, if not initialize
if not exist .git (
    echo [INFO] Git repository not detected. Initializing...
    git init
    if %ERRORLEVEL% neq 0 (
        echo [ERROR] Failed to initialize git repository.
        pause
        exit /b 1
    )
)

:: 3. Configure/Check remote origin
git remote get-url origin >nul 2>nul
if %ERRORLEVEL% neq 0 (
    echo [INFO] No remote origin repository configured.
    set /p REPO_URL="Enter your GitHub Repository URL (e.g., https://github.com/username/repo-name.git): "
    if "!REPO_URL!"=="" (
        echo [ERROR] Repository URL is required.
        pause
        exit /b 1
    )
    git remote add origin !REPO_URL!
    if %ERRORLEVEL% neq 0 (
        echo [ERROR] Failed to add remote origin.
        pause
        exit /b 1
    )
    echo [SUCCESS] Added remote origin.
) else (
    for /f "tokens=*" %%i in ('git remote get-url origin') do set CURRENT_URL=%%i
    echo [INFO] Current remote origin URL: !CURRENT_URL!
)

:: 4. Add files
echo [INFO] Staging all files...
git add .
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Failed to stage files.
    pause
    exit /b 1
)

:: 5. Commit changes
set /p COMMIT_MSG="Enter commit message [Default: Update DeepFake identification pipeline]: "
if "!COMMIT_MSG!"=="" (
    set COMMIT_MSG=Update DeepFake identification pipeline
)

echo [INFO] Committing changes...
git commit -m "!COMMIT_MSG!"
if %ERRORLEVEL% neq 0 (
    echo [WARNING] Nothing to commit or commit failed.
)

:: 6. Rename branch to main
echo [INFO] Ensuring branch is named 'main'...
git branch -M main

:: 7. Push to GitHub
echo [INFO] Pushing changes to GitHub 'main' branch...
git push -u origin main
if %ERRORLEVEL% neq 0 (
    echo.
    echo [ERROR] Push failed. 
    echo Common reasons:
    echo 1. The GitHub repository is empty and needs to be created first.
    echo 2. Authentication/permission issue with your GitHub credentials.
    echo 3. Conflict with existing remote changes. Try running: git pull origin main --rebase
    pause
    exit /b 1
)

echo.
echo ===================================================
echo [SUCCESS] All files successfully pushed to GitHub!
echo ===================================================
pause
