@echo off
echo Starting FastAPI Backend Server...
echo Server will be available at: http://localhost:8000
echo API docs at: http://localhost:8000/docs
echo.
echo Checking for processes on port 8000...
netstat -ano | findstr ":8000"
echo.
echo Starting server...
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
pause

