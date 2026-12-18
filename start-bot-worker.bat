@echo off
cd /d C:\katago

set "SERVER_URL=https://sutaminaigo.onrender.com"
set "ROOM_ID=bot1"
set "WORKER_NAME=KataGoBot_v2"
set "KATAGO_BIN=C:\katago\katago.exe"
set "KATAGO_CFG=C:\katago\max1n.cfg"
set "KATAGO_MODEL=C:\katago\kata1-b18c384nbt-s9996604416-d4316597426.bin.gz"
set "MAX_VISITS=2"
set "BOT_PLAY=true"

node katago-worker.js
pause
