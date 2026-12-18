/**
 * katago-bot-worker.js (v25: GTP モード / 1 visit 専用ボットワーカー + 複数行応答対応 kata-raw-nn 評価取得)
 *
 * 使い方:
 *   set SERVER_URL=https://sutaminaigo.onrender.com
 *   set ROOM_ID=bot1
 *   set WORKER_NAME=KataGoBot_GTP
 *   set KATAGO_BIN=C:\katago\katago.exe
 *   set KATAGO_CFG=C:\katago\max1n.cfg
 *   set KATAGO_MODEL=C:\katago\kata1-b18c384nbt-s9996604416-d4316597426.bin.gz
 *   node katago-bot-worker.js
 */
const { io } = require('socket.io-client');
const { spawn } = require('child_process');
const readline = require('readline');

const SERVER_URL = process.env.SERVER_URL || 'http://localhost:3000';
const ROOM_ID = process.env.ROOM_ID || 'bot1';
const WORKER_NAME = process.env.WORKER_NAME || 'KataGoBot_GTP';

const KATAGO_BIN = process.env.KATAGO_BIN || 'C:\\katago\\katago.exe';
const KATAGO_CFG = process.env.KATAGO_CFG || 'C:\\katago\\max1n.cfg';
const KATAGO_MODEL = process.env.KATAGO_MODEL || 'C:\\katago\\kata1-b18c384nbt-s9996604416-d4316597426.bin.gz';

const COLS = 'ABCDEFGHJKLMNOPQRST'; // 'I' は飛ばす

function xyToGtp(x, y, size) {
  return `${COLS[x]}${size - y}`;
}

function gtpToXy(gtp, size) {
  if (!gtp) return null;
  const s = String(gtp).trim().toUpperCase();
  if (s === 'PASS' || s === 'RESIGN') return null;
  const x = COLS.indexOf(s[0]);
  const row = parseInt(s.slice(1), 10);
  if (x === -1 || Number.isNaN(row)) return null;
  return { x, y: size - row };
}

console.log(`[GTP] 起動中: ${KATAGO_BIN} gtp -model ${KATAGO_MODEL} -config ${KATAGO_CFG}`);
const katago = spawn(KATAGO_BIN, ['gtp', '-model', KATAGO_MODEL, '-config', KATAGO_CFG], {
  stdio: ['pipe', 'pipe', 'pipe']
});

katago.stderr.on('data', (chunk) => {
  process.stderr.write(`[KataGo stderr] ${chunk}`);
});

// 複数行GTP応答（kata-raw-nn 0 など）を空行までバッファして返す
let replyQueue = [];
let currentReply = null;

const rl = readline.createInterface({ input: katago.stdout });
rl.on('line', (line) => {
  if (currentReply === null) {
    if (line.startsWith('=') || line.startsWith('?')) {
      currentReply = {
        ok: line.startsWith('='),
        lines: [line.slice(1).trim()]
      };
    }
    return;
  }

  // GTP応答は空行で終端
  if (line.trim() === '') {
    const waiter = replyQueue.shift();
    const text = currentReply.lines.filter((l, i) => !(i === 0 && l === '')).join('\n').trim();
    const ok = currentReply.ok;
    currentReply = null;
    if (waiter) {
      if (ok) waiter.resolve(text);
      else waiter.reject(new Error(`GTP error: ${text}`));
    }
  } else {
    currentReply.lines.push(line);
  }
});

function sendGtp(cmd) {
  return new Promise((resolve, reject) => {
    replyQueue.push({ resolve, reject });
    katago.stdin.write(`${cmd}\n`);
  });
}

let lastSize = 0;
let lastKomi = null;
let syncedBoard = null;
let busy = false;

function boardsEqual(a, b) {
  if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return false;
  for (let y = 0; y < a.length; y++) {
    for (let x = 0; x < a.length; x++) {
      if ((a[y]?.[x] || 0) !== (b[y]?.[x] || 0)) return false;
    }
  }
  return true;
}

async function syncBoardToGtp(board, size, komi) {
  if (size !== lastSize) {
    await sendGtp(`boardsize ${size}`);
    await sendGtp('clear_board');
    lastSize = size;
    syncedBoard = Array.from({ length: size }, () => Array(size).fill(0));
  }
  if (komi !== lastKomi) {
    await sendGtp(`komi ${komi}`);
    lastKomi = komi;
  }
  if (boardsEqual(board, syncedBoard)) return;

  await sendGtp('clear_board');
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const c = board[y]?.[x] || 0;
      if (c === 1) await sendGtp(`play B ${xyToGtp(x, y, size)}`);
      else if (c === 2) await sendGtp(`play W ${xyToGtp(x, y, size)}`);
    }
  }
  syncedBoard = board.map((r) => [...r]);
}

async function evaluateCurrentPosition() {
  let winrateBlack = 0.5;
  let scoreLeadBlack = 0;
  try {
    const nnText = await sendGtp('kata-raw-nn 0');
    const wrMatch = nnText.match(/whiteWin\s+([0-9.eE+-]+)/);
    const leadMatch = nnText.match(/whiteLead\s+([0-9.eE+-]+)/);
    if (wrMatch) {
      winrateBlack = Math.max(0, Math.min(1, 1 - parseFloat(wrMatch[1])));
    }
    if (leadMatch) {
      scoreLeadBlack = -parseFloat(leadMatch[1]);
    }
  } catch (e) {
    console.warn('[kata-raw-nn 取得失敗]', e.message);
  }
  return { winrateBlack, scoreLeadBlack };
}

async function handleState(state) {
  if (busy || !state || !state.board) return;
  if (state.phase && state.phase !== 'playing') return;

  const size = state.settings?.size || state.board.length;
  const komi = state.settings?.komi ?? 6.5;
  const turn = state.currentTurn || 1;

  if (turn !== 2) return;

  busy = true;
  try {
    await syncBoardToGtp(state.board, size, komi);
    const gtpMove = (await sendGtp('genmove W')).trim();
    console.log(`[GTP genmove W] -> ${gtpMove}`);

    if (gtpMove.toUpperCase() === 'PASS') {
      const evalRes = await evaluateCurrentPosition();
      socket.emit('stdAiUpdate', {
        roomId: ROOM_ID,
        workerName: WORKER_NAME,
        winrateBlack: evalRes.winrateBlack,
        scoreLeadBlack: evalRes.scoreLeadBlack,
        visits: 1,
        candidates: []
      });
      socket.emit('stdBotPlayMove', { roomId: ROOM_ID, pass: true, color: 2 });
      return;
    }

    const pt = gtpToXy(gtpMove, size);
    if (pt) {
      syncedBoard[pt.y][pt.x] = 2;
      const evalRes = await evaluateCurrentPosition();
      console.log(
        `[AI評価送信] 黒勝率=${(evalRes.winrateBlack * 100).toFixed(1)}% 目数差=${evalRes.scoreLeadBlack.toFixed(1)}`
      );

      socket.emit('stdAiUpdate', {
        roomId: ROOM_ID,
        workerName: WORKER_NAME,
        winrateBlack: evalRes.winrateBlack,
        scoreLeadBlack: evalRes.scoreLeadBlack,
        visits: 1,
        candidates: [
          {
            x: pt.x,
            y: pt.y,
            winrate: evalRes.winrateBlack,
            scoreLead: evalRes.scoreLeadBlack,
            visits: 1,
            pv: [gtpMove]
          }
        ]
      });
      socket.emit('stdBotPlayMove', {
        roomId: ROOM_ID,
        x: pt.x,
        y: pt.y,
        color: 2
      });
    }
  } catch (err) {
    console.error('[GTP 進行エラー]', err.message);
  } finally {
    busy = false;
  }
}

const socket = io(SERVER_URL, { transports: ['websocket'] });

socket.on('connect', async () => {
  console.log(`[Bot Worker] サーバー接続完了: ${SERVER_URL} / room=${ROOM_ID}`);
  socket.emit('stdAiWorkerJoin', { roomId: ROOM_ID, workerName: WORKER_NAME });
  try {
    await sendGtp('name');
  } catch (_) {}
});

socket.on('stdState', (state) => {
  handleState(state);
});

socket.on('disconnect', () => {
  console.log('[Bot Worker] サーバーから切断されました');
});
