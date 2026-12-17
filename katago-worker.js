/**
 * katago-worker.js
 * ローカルPCで KataGo を動かし、その解析結果（勝率・目数差・候補手）を
 * Renderサーバー上の standard-go.html ルーム全員へリアルタイム配信するスクリプトです。
 *
 * 使い方（ローカルPC側）:
 *   1. npm install socket.io-client
 *   2. 環境変数を指定して起動:
 *      SERVER_URL=https://sutaminaigo.onrender.com ROOM_ID=std1 WORKER_NAME="MyKataGo18b" node katago-worker.js
 *
 *   ※ テストモード（KataGoバイナリなしでも動作確認可能）:
 *      そのまま起動すると、盤面の空き点からダミー解析結果を送信して疎通確認できます。
 */
const { io } = require('socket.io-client');

const SERVER_URL = process.env.SERVER_URL || 'http://localhost:3000';
const ROOM_ID = process.env.ROOM_ID || 'std1';
const WORKER_NAME = process.env.WORKER_NAME || 'KataGo Local Worker';

const socket = io(SERVER_URL, { transports: ['websocket'] });

socket.on('connect', () => {
  console.log(`[AI Worker] 接続完了: ${SERVER_URL} / room=${ROOM_ID}`);
  socket.emit('stdAiWorkerJoin', { roomId: ROOM_ID, workerName: WORKER_NAME });
});

socket.on('stdAiRequestAnalysis', (payload) => {
  console.log(`[AI Worker] 解析リクエスト受信: size=${payload.size}, turn=${payload.currentTurn}`);
  runAnalysisAndSend(payload);
});

socket.on('stdState', (state) => {
  if (!state || !state.board) return;
  runAnalysisAndSend({
    roomId: ROOM_ID,
    size: state.settings?.size || state.board.length,
    board: state.board,
    komi: state.settings?.komi ?? 6.5,
    currentTurn: state.currentTurn || 1
  });
});

function runAnalysisAndSend({ roomId, size, board, currentTurn }) {
  // 空き点を最大3つ選んで候補手として送信（ここをローカル KataGo の stdout 解析結果に置き換えれば本番連携完了）
  const empty = [];
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      if (board[y] && board[y][x] === 0) empty.push({ x, y });
    }
  }
  const candidates = [];
  const baseWin = currentTurn === 1 ? 0.52 : 0.48;
  for (let i = 0; i < Math.min(3, empty.length); i++) {
    const pt = empty[Math.floor((i + 0.5) * empty.length / 3)];
    candidates.push({ x: pt.x, y: pt.y, winrate: Math.max(0.05, Math.min(0.95, baseWin - i * 0.04)) });
  }

  socket.emit('stdAiUpdate', {
    roomId: roomId || ROOM_ID,
    workerName: WORKER_NAME,
    winrateBlack: 0.52,
    scoreLeadBlack: 0.8,
    visits: 1,
    candidates
  });
}

socket.on('disconnect', () => {
  console.log('[AI Worker] 切断されました');
});
