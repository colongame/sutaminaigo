/**
 * katago-worker.js (KataGo analysisモード連携版)
 *
 * 使い方（Windows PowerShell の例）:
 *   $env:SERVER_URL="https://sutaminaigo.onrender.com"
 *   $env:ROOM_ID="std1"
 *   $env:WORKER_NAME="KataGo18b"
 *   $env:KATAGO_BIN="C:\katago\katago.exe"
 *   $env:KATAGO_CFG="C:\katago\analysis_example.cfg"
 *   $env:KATAGO_MODEL="C:\katago\kata1-b18c384nbt.bin.gz"
 *   $env:MAX_VISITS="1"
 *   node katago-worker.js
 */
const { io } = require('socket.io-client');
const { spawn } = require('child_process');
const readline = require('readline');

const SERVER_URL = process.env.SERVER_URL || 'http://localhost:3000';
const ROOM_ID = process.env.ROOM_ID || 'std1';
const WORKER_NAME = process.env.WORKER_NAME || 'KataGo Local Worker';

// KataGo 実行ファイルのパス設定（環境変数で指定）
const KATAGO_BIN = process.env.KATAGO_BIN || 'katago';
const KATAGO_CFG = process.env.KATAGO_CFG || './analysis_example.cfg';
const KATAGO_MODEL = process.env.KATAGO_MODEL || './model.bin.gz';
const MAX_VISITS = Number(process.env.MAX_VISITS) || 1; // プレイアウト1なら 1

const COLS = 'ABCDEFGHJKLMNOPQRST'; // 'I' は飛ばす

function xyToGtp(x, y, size) {
  return `${COLS[x]}${size - y}`;
}

function gtpToXy(gtp, size) {
  if (!gtp || gtp.toLowerCase() === 'pass') return null;
  const colChar = gtp[0].toUpperCase();
  const x = COLS.indexOf(colChar);
  const rowNum = parseInt(gtp.slice(1), 10);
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

// KataGo analysis プロセスを起動
console.log(`[KataGo] 起動中: ${KATAGO_BIN} analysis -config ${KATAGO_CFG} -model ${KATAGO_MODEL}`);
const katago = spawn(KATAGO_BIN, ['analysis', '-config', KATAGO_CFG, '-model', KATAGO_MODEL], {
  stdio: ['pipe', 'pipe', 'pipe']
});

katago.stderr.on('data', (chunk) => {
  // 起動ログやエラー確認用
  process.stderr.write(`[KataGo stderr] ${chunk}`);
});

katago.on('close', (code) => {
  console.log(`[KataGo] プロセスが終了しました (code=${code})`);
});

// 送信中のリクエストIDと盤面サイズを管理
const pendingSizes = new Map();
let reqCounter = 0;
let lastBoardKey = '';

const rl = readline.createInterface({ input: katago.stdout });
rl.on('line', (line) => {
  const trimmed = line.trim();
  if (!trimmed.startsWith('{')) return;

  try {
    const res = JSON.parse(trimmed);
    const size = pendingSizes.get(res.id) || 19;
    pendingSizes.delete(res.id);

    const rootInfo = res.rootInfo || {};
    const moveInfos = Array.isArray(res.moveInfos) ? res.moveInfos : [];

    // KataGo の reportAnalysisWinratesAs は通常 BLACK（設定で変更可能）
    // rootInfo.winrate / scoreLead を黒基準で取得
    const winrateBlack = typeof rootInfo.winrate === 'number' ? rootInfo.winrate : 0.5;
    const scoreLeadBlack = typeof rootInfo.scoreLead === 'number' ? rootInfo.scoreLead : 0;
    const visits = Number(rootInfo.visits) || 0;

    const candidates = moveInfos
      .slice(0, 6)
      .map((m) => {
        const pt = gtpToXy(m.move, size);
        if (!pt) return null;
        return {
          x: pt.x,
          y: pt.y,
          winrate: typeof m.winrate === 'number' ? m.winrate : winrateBlack,
          scoreLead: typeof m.scoreLead === 'number' ? m.scoreLead : scoreLeadBlack,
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

    console.log(
      `[AI送信] id=${res.id} 黒勝率=${(winrateBlack * 100).toFixed(1)}% 目数差=${scoreLeadBlack.toFixed(1)} visits=${visits} 候補=${candidates.length}手`
    );
  } catch (err) {
    console.error('[KataGo JSON解析エラー]', err.message);
  }
});

// Socket.IO で Render サーバーへ接続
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
  pendingSizes.set(id, size);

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