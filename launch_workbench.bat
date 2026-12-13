@echo off
title dj-setbox Board-First Transition Workbench
echo Starting dj-setbox Transition Workbench on http://127.0.0.1:8765 ...
start "" "http://127.0.0.1:8765"
"D:\dj-setbox\.venv\Scripts\python.exe" -m rekordbox_mcp.webapp.app
