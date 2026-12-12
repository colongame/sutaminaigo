const express = require('express');
const http = require('http');
const { Server } = require('socket.io');
const path = require('path');

const app = express();
const server = http.createServer(app);
const io = new Server(server);

app.use(express.static(path.join(__dirname, 'public')));

const SIZE = 19;
const MAX_STAMINA = 10;
const NORMAL_INTERVAL = 5000; // 通常5秒
const GENKI_INTERVAL = 4000;  // 元気玉4秒
const GENKI_THRESHOLD = 6000; // 6秒経過で発動
const DIRS = [[1, 0], [-1, 0], [0, 1], [0, -1]];

const rooms = {};

function createRoomState() {
  const now = Date.now();
  return {
    board: Array.from({ length: SIZE }, () => Array(SIZE).fill(0)),
    captures: { 1: 0, 2: 0 },
    recentBoards: [],
    lastMoves: { 1: null, 2: null },
    players: {
      1: { id: null, stamina: 2, chargeProgress: 0, lastPlayTime: now, isGenki: false },
      2: { id: null, stamina: 2, chargeProgress: 0, lastPlayTime: now, isGenki: false }
    },
    lastTick: now
  };
}

function getGroupAndLiberties(targetBoard, startX, startY) {
  const color = targetBoard[startY][startX];
  const visited = Array.from({ length: SIZE }, () => Array(SIZE).fill(false));
  const stones = [];
  const liberties = new Set();
  const queue = [[startX, startY]];
  visited[startY][startX] = true;

  while (queue.length > 0) {
    const [cx, cy] = queue.shift();
    stones.push([cx, cy]);

    for (const [dx, dy] of DIRS) {
      const nx = cx + dx;
      const ny = cy + dy;
      if (nx < 0 || nx >= SIZE || ny < 0 || ny >= SIZE) continue;
      if (targetBoard[ny][nx] === 0) {
        liberties.add(`${nx},${ny}`);
      } else if (targetBoard[ny][nx] === color && !visited[ny][nx]) {
        visited[ny][nx] = true;
        queue.push([nx, ny]);
      }
    }
  }
  return { stones, liberties: liberties.size };
}

// サーバー側で全ルームのスタミナをリアルタイム更新（100msごと）
setInterval(() => {
  const now = Date.now();
  for (const roomId in rooms) {
    const room = rooms[roomId];
    const dt = now - room.lastTick;
    room.lastTick = now;

    // 2人揃っている時だけ時間を進める
    if (!room.players[1].id || !room.players[2].id) continue;

    for (const pId of [1, 2]) {
      const p = room.players[pId];
      p.isGenki = (now - p.lastPlayTime) >= GENKI_THRESHOLD;

      if (p.stamina < MAX_STAMINA) {
        const interval = p.isGenki ? GENKI_INTERVAL : NORMAL_INTERVAL;
        p.chargeProgress += dt;
        while (p.chargeProgress >= interval && p.stamina < MAX_STAMINA) {
          p.stamina++;
          p.chargeProgress -= interval;
        }
        if (p.stamina >= MAX_STAMINA) p.chargeProgress = 0;
      } else {
        p.chargeProgress = 0;
      }
    }

    // クライアントへ最新状態を同期
    io.to(roomId).emit('syncState', {
      players: room.players,
      captures: room.captures
    });
  }
}, 100);

io.on('connection', (socket) => {
  // ルーム参加
  socket.on('joinRoom', (roomId) => {
    if (!roomId) return;
    socket.join(roomId);
    socket.roomId = roomId;

    if (!rooms[roomId]) {
      rooms[roomId] = createRoomState();
    }
    const room = rooms[roomId];

    let assignedColor = 0; // 0は観戦
    if (!room.players[1].id) {
      room.players[1].id = socket.id;
      assignedColor = 1;
    } else if (!room.players[2].id) {
      room.players[2].id = socket.id;
      assignedColor = 2;
    }

    // 2人揃った瞬間にタイマーリセットして開始
    if (room.players[1].id && room.players[2].id) {
      const now = Date.now();
      room.lastTick = now;
      room.players[1].lastPlayTime = now;
      room.players[2].lastPlayTime = now;
    }

    socket.emit('assigned', { color: assignedColor, room });
    io.to(roomId).emit('playerStatus', {
      blackConnected: !!room.players[1].id,
      whiteConnected: !!room.players[2].id
    });
  });

  // 着手リクエスト（サーバー到着順＝早い者勝ちで処理）
  socket.on('playMove', ({ x, y }) => {
    const roomId = socket.roomId;
    const room = rooms[roomId];
    if (!room) return;

    // 2人揃っていない場合は打てない
    if (!room.players[1].id || !room.players[2].id) {
      socket.emit('errorMsg', '対戦相手の入室を待っています');
      return;
    }

    // プレイヤー判定
    let color = 0;
    if (room.players[1].id === socket.id) color = 1;
    else if (room.players[2].id === socket.id) color = 2;
    if (color === 0) return;

    const p = room.players[color];

    // すでに石がある（同時打ちで相手が先に着弾した場合など）
    if (room.board[y][x] !== 0) return;

    // スタミナ不足
    if (p.stamina < 1) {
      socket.emit('errorMsg', 'スタミナが足りません！');
      return;
    }

    const nextBoard = room.board.map(row => [...row]);
    nextBoard[y][x] = color;
    const opponent = color === 1 ? 2 : 1;
    let capturedCount = 0;

    // 相手の石を取る判定
    for (const [dx, dy] of DIRS) {
      const nx = x + dx;
      const ny = y + dy;
      if (nx < 0 || nx >= SIZE || ny < 0 || ny >= SIZE) continue;
      if (nextBoard[ny][nx] === opponent) {
        const group = getGroupAndLiberties(nextBoard, nx, ny);
        if (group.liberties === 0) {
          for (const [sx, sy] of group.stones) {
            nextBoard[sy][sx] = 0;
            capturedCount++;
          }
        }
      }
    }

    // 自殺手チェック
    const myGroup = getGroupAndLiberties(nextBoard, x, y);
    if (myGroup.liberties === 0) {
      socket.emit('errorMsg', '自殺手のため打てません');
      return;
    }

    // コウチェック
    const nextBoardStr = JSON.stringify(nextBoard);
    if (room.recentBoards.includes(nextBoardStr)) {
      socket.emit('errorMsg', 'コウのためすぐには取り返せません');
      return;
    }

    // 着手確定
    p.stamina -= 1;
    p.lastPlayTime = Date.now();
    p.isGenki = false;

    room.recentBoards.push(JSON.stringify(room.board));
    if (room.recentBoards.length > 2) room.recentBoards.shift();

    room.board = nextBoard;
    room.captures[color] += capturedCount;
    room.lastMoves[color] = { x, y };

    // 盤面更新を全員に即座にブロードキャスト
    io.to(roomId).emit('boardUpdated', {
      board: room.board,
      captures: room.captures,
      lastMoves: room.lastMoves,
      players: room.players,
      capturedCount
    });
  });

  // リセットリクエスト
  socket.on('resetGame', () => {
    const roomId = socket.roomId;
    const room = rooms[roomId];
    if (!room) return;

    const p1Id = room.players[1].id;
    const p2Id = room.players[2].id;
    rooms[roomId] = createRoomState();
    rooms[roomId].players[1].id = p1Id;
    rooms[roomId].players[2].id = p2Id;

    io.to(roomId).emit('boardUpdated', {
      board: rooms[roomId].board,
      captures: rooms[roomId].captures,
      lastMoves: rooms[roomId].lastMoves,
      players: rooms[roomId].players,
      capturedCount: 0
    });
  });

  // 切断処理
  socket.on('disconnect', () => {
    const roomId = socket.roomId;
    const room = rooms[roomId];
    if (!room) return;

    if (room.players[1].id === socket.id) room.players[1].id = null;
    if (room.players[2].id === socket.id) room.players[2].id = null;

    io.to(roomId).emit('playerStatus', {
      blackConnected: !!room.players[1].id,
      whiteConnected: !!room.players[2].id
    });

    // 誰もいなくなったらルーム削除
    if (!room.players[1].id && !room.players[2].id) {
      delete rooms[roomId];
    }
  });
});

const PORT = process.env.PORT || 3000;
server.listen(PORT, () => {
  console.log(`Server running on port ${PORT}`);
});
