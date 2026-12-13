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
    teams: {
      1: { members: new Set(), stamina: 2, chargeProgress: 0, lastPlayTime: now, isGenki: false },
      2: { members: new Set(), stamina: 2, chargeProgress: 0, lastPlayTime: now, isGenki: false }
    },
    spectators: new Set(),
    lastTick: now
  };
}

function serializeTeams(teams) {
  return {
    1: {
      count: teams[1].members.size,
      stamina: teams[1].stamina,
      chargeProgress: teams[1].chargeProgress,
      isGenki: teams[1].isGenki
    },
    2: {
      count: teams[2].members.size,
      stamina: teams[2].stamina,
      chargeProgress: teams[2].chargeProgress,
      isGenki: teams[2].isGenki
    }
  };
}

function broadcastRoomStatus(roomId) {
  const room = rooms[roomId];
  if (!room) return;
  io.to(roomId).emit('playerStatus', {
    blackCount: room.teams[1].members.size,
    whiteCount: room.teams[2].members.size,
    spectatorCount: room.spectators.size
  });
}

function removeFromAllRoles(room, socketId) {
  room.teams[1].members.delete(socketId);
  room.teams[2].members.delete(socketId);
  room.spectators.delete(socketId);
}

function getSocketTeam(room, socketId) {
  if (room.teams[1].members.has(socketId)) return 1;
  if (room.teams[2].members.has(socketId)) return 2;
  return 0;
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

// サーバー側で全ルームのチーム共有スタミナをリアルタイム更新（100msごと）
setInterval(() => {
  const now = Date.now();
  for (const roomId in rooms) {
    const room = rooms[roomId];
    const dt = now - room.lastTick;
    room.lastTick = now;

    // 両陣営に1人以上いる時だけ時間を進める
    if (room.teams[1].members.size === 0 || room.teams[2].members.size === 0) continue;

    for (const tId of [1, 2]) {
      const t = room.teams[tId];
      t.isGenki = (now - t.lastPlayTime) >= GENKI_THRESHOLD;

      if (t.stamina < MAX_STAMINA) {
        const interval = t.isGenki ? GENKI_INTERVAL : NORMAL_INTERVAL;
        t.chargeProgress += dt;
        while (t.chargeProgress >= interval && t.stamina < MAX_STAMINA) {
          t.stamina++;
          t.chargeProgress -= interval;
        }
        if (t.stamina >= MAX_STAMINA) t.chargeProgress = 0;
      } else {
        t.chargeProgress = 0;
      }
    }

    io.to(roomId).emit('syncState', {
      teams: serializeTeams(room.teams),
      captures: room.captures
    });
  }
}, 100);

io.on('connection', (socket) => {
  // ルーム参加（team: 1=黒, 2=白, 0=観戦, 'auto'=人数の少ない陣営へ自動配置）
  socket.on('joinRoom', ({ roomId, team = 'auto' }) => {
    if (!roomId) return;
    socket.join(roomId);
    socket.roomId = roomId;

    if (!rooms[roomId]) {
      rooms[roomId] = createRoomState();
    }
    const room = rooms[roomId];
    removeFromAllRoles(room, socket.id);

    const wasReady = room.teams[1].members.size > 0 && room.teams[2].members.size > 0;

    let assignedColor = 0;
    if (team === 1 || team === 2) {
      assignedColor = team;
    } else if (team === 'auto') {
      // 人数が少ない方のチームへ自動割り当て（同数なら黒優先）
      assignedColor = room.teams[1].members.size <= room.teams[2].members.size ? 1 : 2;
    } else {
      assignedColor = 0;
    }

    if (assignedColor === 1 || assignedColor === 2) {
      room.teams[assignedColor].members.add(socket.id);
    } else {
      room.spectators.add(socket.id);
    }

    const isReadyNow = room.teams[1].members.size > 0 && room.teams[2].members.size > 0;
    if (!wasReady && isReadyNow) {
      const now = Date.now();
      room.lastTick = now;
      room.teams[1].lastPlayTime = now;
      room.teams[2].lastPlayTime = now;
    }

    socket.emit('assigned', {
      color: assignedColor,
      room: {
        board: room.board,
        captures: room.captures,
        lastMoves: room.lastMoves,
        teams: serializeTeams(room.teams)
      }
    });
    broadcastRoomStatus(roomId);
  });

  // 陣営変更・観戦切替（targetColor: 1=黒チーム, 2=白チーム, 0=観戦）
  socket.on('switchRole', (targetColor) => {
    const roomId = socket.roomId;
    const room = rooms[roomId];
    if (!room) return;
    if (![0, 1, 2].includes(targetColor)) return;

    const wasReady = room.teams[1].members.size > 0 && room.teams[2].members.size > 0;
    removeFromAllRoles(room, socket.id);

    if (targetColor === 1 || targetColor === 2) {
      room.teams[targetColor].members.add(socket.id);
    } else {
      room.spectators.add(socket.id);
    }

    const isReadyNow = room.teams[1].members.size > 0 && room.teams[2].members.size > 0;
    if (!wasReady && isReadyNow) {
      const now = Date.now();
      room.lastTick = now;
      room.teams[1].lastPlayTime = now;
      room.teams[2].lastPlayTime = now;
    }

    socket.emit('assigned', {
      color: targetColor,
      room: {
        board: room.board,
        captures: room.captures,
        lastMoves: room.lastMoves,
        teams: serializeTeams(room.teams)
      }
    });
    broadcastRoomStatus(roomId);
  });

  // 着手リクエスト（同陣営の複数人が同時打ちしても早い者勝ちで処理）
  socket.on('playMove', ({ x, y }) => {
    const roomId = socket.roomId;
    const room = rooms[roomId];
    if (!room) return;

    const color = getSocketTeam(room, socket.id);
    if (color === 0) return; // 観戦者は打てない

    if (room.teams[1].members.size === 0 || room.teams[2].members.size === 0) {
      socket.emit('errorMsg', '相手チームの参加を待っています');
      return;
    }

    const team = room.teams[color];

    // すでに石がある（味方・敵の同時打ちで先に着弾した場合）
    if (room.board[y][x] !== 0) return;

    // チーム共有スタミナ確認
    if (team.stamina < 1) {
      socket.emit('errorMsg', 'チームのスタミナが足りません！');
      return;
    }

    const nextBoard = room.board.map(row => [...row]);
    nextBoard[y][x] = color;
    const opponent = color === 1 ? 2 : 1;
    let capturedCount = 0;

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

    const myGroup = getGroupAndLiberties(nextBoard, x, y);
    if (myGroup.liberties === 0) {
      socket.emit('errorMsg', '自殺手のため打てません');
      return;
    }

    const nextBoardStr = JSON.stringify(nextBoard);
    if (room.recentBoards.includes(nextBoardStr)) {
      socket.emit('errorMsg', 'コウのためすぐには取り返せません');
      return;
    }

    // 着手確定：チームのスタミナを消費＆元気玉タイマーリセット
    team.stamina -= 1;
    team.lastPlayTime = Date.now();
    team.isGenki = false;

    room.recentBoards.push(JSON.stringify(room.board));
    if (room.recentBoards.length > 2) room.recentBoards.shift();

    room.board = nextBoard;
    room.captures[color] += capturedCount;
    room.lastMoves[color] = { x, y };

    io.to(roomId).emit('boardUpdated', {
      board: room.board,
      captures: room.captures,
      lastMoves: room.lastMoves,
      teams: serializeTeams(room.teams),
      capturedCount
    });
  });

  // リセットリクエスト（対局チームメンバーのみ許可）
  socket.on('resetGame', () => {
    const roomId = socket.roomId;
    const room = rooms[roomId];
    if (!room) return;
    if (getSocketTeam(room, socket.id) === 0) {
      socket.emit('errorMsg', '観戦者は盤面リセットできません');
      return;
    }

    const t1Members = room.teams[1].members;
    const t2Members = room.teams[2].members;
    const currentSpectators = room.spectators;

    rooms[roomId] = createRoomState();
    rooms[roomId].teams[1].members = t1Members;
    rooms[roomId].teams[2].members = t2Members;
    rooms[roomId].spectators = currentSpectators;

    io.to(roomId).emit('boardUpdated', {
      board: rooms[roomId].board,
      captures: rooms[roomId].captures,
      lastMoves: rooms[roomId].lastMoves,
      teams: serializeTeams(rooms[roomId].teams),
      capturedCount: 0
    });
  });

  // 切断処理
  socket.on('disconnect', () => {
    const roomId = socket.roomId;
    const room = rooms[roomId];
    if (!room) return;

    removeFromAllRoles(room, socket.id);
    broadcastRoomStatus(roomId);

    if (room.teams[1].members.size === 0 && room.teams[2].members.size === 0 && room.spectators.size === 0) {
      delete rooms[roomId];
    }
  });
});

const PORT = process.env.PORT || 3000;
server.listen(PORT, () => {
  console.log(`Server running on port ${PORT}`);
});
