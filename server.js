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
    spectators: new Set(),
    lastTick: now
  };
}

function broadcastRoomStatus(roomId) {
  const room = rooms[roomId];
  if (!room) return;
  io.to(roomId).emit('playerStatus', {
    blackConnected: !!room.players[1].id,
    whiteConnected: !!room.players[2].id,
    spectatorCount: room.spectators.size
  });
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

    // 対局者・観戦者全員へ最新状態を同期
    io.to(roomId).emit('syncState', {
      players: room.players,
      captures: room.captures
    });
  }
}, 100);

io.on('connection', (socket) => {
  // ルーム参加（preferSpectate: true なら空席があっても観戦者として入室）
  socket.on('joinRoom', ({ roomId, preferSpectate = false }) => {
    if (!roomId) return;
    socket.join(roomId);
    socket.roomId = roomId;

    if (!rooms[roomId]) {
      rooms[roomId] = createRoomState();
    }
    const room = rooms[roomId];

    let assignedColor = 0; // 0は観戦
    if (!preferSpectate) {
      if (!room.players[1].id) {
        room.players[1].id = socket.id;
        assignedColor = 1;
      } else if (!room.players[2].id) {
        room.players[2].id = socket.id;
        assignedColor = 2;
      }
    }

    if (assignedColor === 0) {
      room.spectators.add(socket.id);
    }

    // 2人揃った瞬間にタイマーリセットして開始
    if (assignedColor !== 0 && room.players[1].id && room.players[2].id) {
      const now = Date.now();
      room.lastTick = now;
      room.players[1].lastPlayTime = now;
      room.players[2].lastPlayTime = now;
    }

    socket.emit('assigned', {
      color: assignedColor,
      room: {
        board: room.board,
        captures: room.captures,
        lastMoves: room.lastMoves,
        players: room.players
      }
    });
    broadcastRoomStatus(roomId);
  });

  // 観戦者から空席（黒または白）への着席リクエスト
  socket.on('takeSeat', (seatColor) => {
    const roomId = socket.roomId;
    const room = rooms[roomId];
    if (!room) return;
    if (seatColor !== 1 && seatColor !== 2) return;

    // すでに対局者の場合は無視
    if (room.players[1].id === socket.id || room.players[2].id === socket.id) return;

    // 指定席が空いていれば着席
    if (!room.players[seatColor].id) {
      room.spectators.delete(socket.id);
      room.players[seatColor].id = socket.id;

      if (room.players[1].id && room.players[2].id) {
        const now = Date.now();
        room.lastTick = now;
        room.players[1].lastPlayTime = now;
        room.players[2].lastPlayTime = now;
      }

      socket.emit('assigned', {
        color: seatColor,
        room: {
          board: room.board,
          captures: room.captures,
          lastMoves: room.lastMoves,
          players: room.players
        }
      });
      broadcastRoomStatus(roomId);
    } else {
      socket.emit('errorMsg', 'すでに他のプレイヤーが着席しています');
    }
  });

  // 対局者から観戦へ席を譲るリクエスト
  socket.on('leaveSeat', () => {
    const roomId = socket.roomId;
    const room = rooms[roomId];
    if (!room) return;

    let changed = false;
    if (room.players[1].id === socket.id) {
      room.players[1].id = null;
      changed = true;
    } else if (room.players[2].id === socket.id) {
      room.players[2].id = null;
      changed = true;
    }

    if (changed) {
      room.spectators.add(socket.id);
      socket.emit('assigned', {
        color: 0,
        room: {
          board: room.board,
          captures: room.captures,
          lastMoves: room.lastMoves,
          players: room.players
        }
      });
      broadcastRoomStatus(roomId);
    }
  });

  // 着手リクエスト（対局者のみ有効・観戦者はブロック）
  socket.on('playMove', ({ x, y }) => {
    const roomId = socket.roomId;
    const room = rooms[roomId];
    if (!room) return;

    // プレイヤー判定（観戦者はここで弾かれる）
    let color = 0;
    if (room.players[1].id === socket.id) color = 1;
    else if (room.players[2].id === socket.id) color = 2;
    if (color === 0) return;

    // 2人揃っていない場合は打てない
    if (!room.players[1].id || !room.players[2].id) {
      socket.emit('errorMsg', '対戦相手の入室を待っています');
      return;
    }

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

    // 盤面更新を対局者・観戦者全員に即座にブロードキャスト
    io.to(roomId).emit('boardUpdated', {
      board: room.board,
      captures: room.captures,
      lastMoves: room.lastMoves,
      players: room.players,
      capturedCount
    });
  });

  // リセットリクエスト（対局者のみ許可）
  socket.on('resetGame', () => {
    const roomId = socket.roomId;
    const room = rooms[roomId];
    if (!room) return;
    if (room.players[1].id !== socket.id && room.players[2].id !== socket.id) {
      socket.emit('errorMsg', '観戦者は盤面リセットできません');
      return;
    }

    const p1Id = room.players[1].id;
    const p2Id = room.players[2].id;
    const currentSpectators = room.spectators;

    rooms[roomId] = createRoomState();
    rooms[roomId].players[1].id = p1Id;
    rooms[roomId].players[2].id = p2Id;
    rooms[roomId].spectators = currentSpectators;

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
    room.spectators.delete(socket.id);

    broadcastRoomStatus(roomId);

    // 対局者も観戦者もいなくなったらルーム削除
    if (!room.players[1].id && !room.players[2].id && room.spectators.size === 0) {
      delete rooms[roomId];
    }
  });
});

const PORT = process.env.PORT || 3000;
server.listen(PORT, () => {
  console.log(`Server running on port ${PORT}`);
});
