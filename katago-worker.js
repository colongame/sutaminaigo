/**
 * katago-worker.js (v21: KataGo analysis モード本番連携版)
 *
 * 使い方（Windows PowerShell / start-worker.bat）:
 *   SERVER_URL=https://sutaminaigo.onrender.com
 *   ROOM_ID=std1
 *   WORKER_NAME=KataGo18b
 *   KATAGO_BIN=C:\katago\katago.exe
 *   KATAGO_CFG=C:\katago\max1n.cfg
 *   KATAGO_MODEL=C:\katago\kata1-b18c384nbt-s9996604416-d4316597426.bin.gz
 *   MAX_VISITS=1
 *   node katago-worker.js
 */
const { io } = require('socket.io-client');
const { spawn } = require('child_process');
const readline = require('readline');

const SERVER_URL = process.env.SERVER_URL || 'http://localhost:3000';
const ROOM_ID = process.env.ROOM_ID || 'std1';
const WORKER_NAME = process.env.WORKER_NAME || 'KataGo18b';

const KATAGO_BIN = process.env.KATAGO_BIN || 'C:\\katago\\katago.exe';
const KATAGO_CFG = process.env.KATAGO_CFG || 'C:\\katago\\max1n.cfg';
const KATAGO_MODEL = process.env.KATAGO_MODEL || 'C:\\katago\\kata1-b18c384nbt-s9996604416-d4316597426.bin.gz';
const MAX_VISITS = Math.max(1, Number(process.env.MAX_VISITS) || 1);
const BOT_PLAY = process.env.BOT_PLAY === 'true';

const COLS = 'ABCDEFGHJKLMNOPQRST'; // 'I' は飛ばす

function xyToGtp(x, y, size) {
  return `${COLS[x]}${size - y}`;
}

function gtpToXy(gtp, size) {
  if (!gtp || String(gtp).toLowerCase() === 'pass') return null;
  const colChar = String(gtp)[0].toUpperCase();
  const x = COLS.indexOf(colChar);
  const rowNum = parseInt(String(gtp).slice(1), 10);
  if (x === -1 || Number.isNaN(rowNum)) return null;
  return { x, y: size - rowNum };
}

function boardToInitialStones(board, size) {
  const stones = [];
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const c = board[y]?.[x] || 0;
      if (c === 1) stones.push(['B', xyToGtp(x, y, size)]);
      else if (c === 2) stones.push(['W', xyToGtp(x, y, size)]);
    }
  }
  return stones;
}

function normalizeWinrate(val) {
  if (typeof val !== 'number' || Number.isNaN(val)) return 0.5;
  return val > 1 ? Math.max(0, Math.min(1, val / 100)) : Math.max(0, Math.min(1, val));
}

console.log(`[KataGo] 起動中: ${KATAGO_BIN} analysis -config ${KATAGO_CFG} -model ${KATAGO_MODEL}`);
const katago = spawn(KATAGO_BIN, ['analysis', '-config', KATAGO_CFG, '-model', KATAGO_MODEL], {
  stdio: ['pipe', 'pipe', 'pipe']
});

katago.stderr.on('data', (chunk) => {
  process.stderr.write(`[KataGo stderr] ${chunk}`);
});

katago.on('close', (code) => {
  console.log(`[KataGo] プロセスが終了しました (code=${code})`);
});

const pendingRequests = new Map();
let reqCounter = 0;
let lastBoardKey = '';

const rl = readline.createInterface({ input: katago.stdout });
rl.on('line', (line) => {
  const trimmed = line.trim();
  if (!trimmed.startsWith('{')) return;

  try {
    const res = JSON.parse(trimmed);
    const meta = pendingRequests.get(res.id) || { size: 19, currentTurn: 1 };
    pendingRequests.delete(res.id);

    const rootInfo = res.rootInfo || {};
    const moveInfos = Array.isArray(res.moveInfos) ? res.moveInfos : [];

    const rawWr = typeof rootInfo.winrate === 'number' ? rootInfo.winrate : 0.5;
    const winrateBlack = meta.currentTurn === 1 ? normalizeWinrate(rawWr) : 1 - normalizeWinrate(rawWr);

    const rawLead = typeof rootInfo.scoreLead === 'number' ? rootInfo.scoreLead : 0;
    const scoreLeadBlack = meta.currentTurn === 1 ? rawLead : -rawLead;

    const visits = Number(rootInfo.visits) || 0;

    const candidates = moveInfos
      .slice(0, 6)
      .map((m) => {
        const pt = gtpToXy(m.move, meta.size);
        if (!pt) return null;
        const candWr = typeof m.winrate === 'number' ? normalizeWinrate(m.winrate) : winrateBlack;
        const candWrBlack = meta.currentTurn === 1 ? candWr : 1 - candWr;
        return {
          x: pt.x,
          y: pt.y,
          winrate: candWrBlack,
          scoreLead: typeof m.scoreLead === 'number'
            ? (meta.currentTurn === 1 ? m.scoreLead : -m.scoreLead)
            : scoreLeadBlack,
          visits: Number(m.visits) || 0,
          pv: Array.isArray(m.pv) ? m.pv.slice(0, 8) : []
        };
      })
      .filter(Boolean);

    socket.emit('stdAiUpdate', {
      roomId: ROOM_ID,
      workerName: WORKER_NAME,
      winrateBlack,
      scoreLeadBlack,
      visits,
      candidates
    });

    // BOT_PLAY=true かつ白番(2)のときだけ、最善手(候補0番目)を自動で打つ
    if (BOT_PLAY && meta.currentTurn === 2 && candidates.length > 0) {
      const best = candidates[0];
      socket.emit('stdBotPlayMove', {
        roomId: ROOM_ID,
        x: best.x,
        y: best.y,
        color: 2
      });
    } else if (BOT_PLAY && meta.currentTurn === 2 && candidates.length === 0) {
      socket.emit('stdBotPlayMove', { roomId: ROOM_ID, pass: true, color: 2 });
    }

    console.log(
      `[AI送信] id=${res.id} 黒勝率=${(winrateBlack * 100).toFixed(1)}% 目数差=${scoreLeadBlack.toFixed(1)} visits=${visits} 候補=${candidates.length}手`
    );
  } catch (err) {
    console.error('[KataGo JSON解析エラー]', err.message);
  }
});

const socket = io(SERVER_URL, { transports: ['websocket'] });

socket.on('connect', () => {
  console.log(`[AI Worker] サーバー接続完了: ${SERVER_URL} / room=${ROOM_ID}`);
  socket.emit('stdAiWorkerJoin', { roomId: ROOM_ID, workerName: WORKER_NAME });
});

socket.on('stdAiRequestAnalysis', (payload) => {
  requestAnalysis(payload, true);
});

socket.on('stdState', (state) => {
  if (!state || !state.board) return;
  requestAnalysis({
    size: state.settings?.size || state.board.length,
    board: state.board,
    komi: state.settings?.komi ?? 6.5,
    currentTurn: state.currentTurn || 1
  }, false);
});

function requestAnalysis({ size, board, komi = 6.5, currentTurn = 1 }, force = false) {
  const boardKey = `${size}|${komi}|${currentTurn}|${JSON.stringify(board)}`;
  if (!force && boardKey === lastBoardKey) return;
  lastBoardKey = boardKey;

  const id = `req_${++reqCounter}`;
  pendingRequests.set(id, { size, currentTurn });

  const query = {
    id,
    initialStones: boardToInitialStones(board, size),
    moves: [],
    rules: 'japanese',
    komi: Number(komi),
    boardXSize: size,
    boardYSize: size,
    initialPlayer: currentTurn === 1 ? 'B' : 'W',
    maxVisits: MAX_VISITS
  };

  katago.stdin.write(JSON.stringify(query) + '\n');
}

socket.on('disconnect', () => {
  console.log('[AI Worker] サーバーから切断されました');
});
