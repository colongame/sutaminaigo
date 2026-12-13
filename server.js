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
    lastActors: { 1: null, 2: null },
    users: {}, // socketId -> { name, role } (role: 1=黒, 2=白, 0=観戦)
    teams: {
      1: { members: new Set(), stamina: 2, chargeProgress: 0, lastPlayTime: now, isGenki: false },
      2: { members: new Set(), stamina: 2, chargeProgress: 0, lastPlayTime: now, isGenki: false }
    },
    spectators: new Set(),
    lastTick: now
  };
}

function sanitizeName(rawName, fallbackNum) {
  if (typeof rawName !== 'string') return `プレイヤー${fallbackNum}`;
  const trimmed = rawName.trim().slice(0, 16);
  return trimmed || `プレイヤー${fallbackNum}`;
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

function getMemberList(room, setObj) {
  const list = [];
  for (const sid of setObj) {
    const u = room.users[sid];
    if (u) {
      list.push({ id: sid, name: u.name });
    }
  }
  return list;
}

function broadcastRoomStatus(roomId) {
  const room = rooms[roomId];
  if (!room) return;
  const blackMembers = getMemberList(room, room.teams[1].members);
  const whiteMembers = getMemberList(room, room.teams[2].members);
  const spectatorMembers = getMemberList(room, room.spectators);

  io.to(roomId).emit('playerStatus', {
    blackCount: blackMembers.length,
    whiteCount: whiteMembers.length,
    spectatorCount: spectatorMembers.length,
    blackMembers,
    whiteMembers,
    spectatorMembers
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

setInterval(() => {
  const now = Date.now();
  for (const roomId in rooms) {
    const room = rooms[roomId];
    const dt = now - room.lastTick;
    room.lastTick = now;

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
  socket.on('joinRoom', ({ roomId, playerName, team = 'auto' }) => {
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
      assignedColor = room.teams[1].members.size <= room.teams[2].members.size ? 1 : 2;
    } else {
      assignedColor = 0;
    }

    const cleanName = sanitizeName(playerName, Object.keys(room.users).length + 1);
    room.users[socket.id] = { name: cleanName, role: assignedColor };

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
      myName: cleanName,
      room: {
        board: room.board,
        captures: room.captures,
        lastMoves: room.lastMoves,
        lastActors: room.lastActors,
        teams: serializeTeams(room.teams)
      }
    });
    broadcastRoomStatus(roomId);
  });

  socket.on('updateName', (newName) => {
    const roomId = socket.roomId;
    const room = rooms[roomId];
    if (!room || !room.users[socket.id]) return;

    const currentFallback = Object.keys(room.users).length;
    room.users[socket.id].name = sanitizeName(newName, currentFallback);
    broadcastRoomStatus(roomId);
  });

  socket.on('switchRole', (targetColor) => {
    const roomId = socket.roomId;
    const room = rooms[roomId];
    if (!room) return;
    if (![0, 1, 2].includes(targetColor)) return;

    const wasReady = room.teams[1].members.size > 0 && room.teams[2].members.size > 0;
    removeFromAllRoles(room, socket.id);

    if (!room.users[socket.id]) {
      room.users[socket.id] = { name: `プレイヤー${Object.keys(room.users).length + 1}`, role: targetColor };
    } else {
      room.users[socket.id].role = targetColor;
    }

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
      myName: room.users[socket.id].name,
      room: {
        board: room.board,
        captures: room.captures,
        lastMoves: room.lastMoves,
        lastActors: room.lastActors,
        teams: serializeTeams(room.teams)
      }
    });
    broadcastRoomStatus(roomId);
  });

  socket.on('playMove', ({ x, y }) => {
    const roomId = socket.roomId;
    const room = rooms[roomId];
    if (!room) return;

    const color = getSocketTeam(room, socket.id);
    if (color === 0) return;

    if (room.teams[1].members.size === 0 || room.teams[2].members.size === 0) {
      socket.emit('errorMsg', '相手チームの参加を待っています');
      return;
    }

    const team = room.teams[color];
    if (room.board[y][x] !== 0) return;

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

    const actorName = room.users[socket.id]?.name || `プレイヤー`;

    team.stamina -= 1;
    team.lastPlayTime = Date.now();
    team.isGenki = false;

    room.recentBoards.push(JSON.stringify(room.board));
    if (room.recentBoards.length > 2) room.recentBoards.shift();

    room.board = nextBoard;
    room.captures[color] += capturedCount;
    room.lastMoves[color] = { x, y };
    room.lastActors[color] = actorName;

    io.to(roomId).emit('boardUpdated', {
      board: room.board,
      captures: room.captures,
      lastMoves: room.lastMoves,
      lastActors: room.lastActors,
      teams: serializeTeams(room.teams),
      capturedCount,
      lastMoveInfo: { color, name: actorName, x, y }
    });
  });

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
    const currentUsers = room.users;

    rooms[roomId] = createRoomState();
    rooms[roomId].teams[1].members = t1Members;
    rooms[roomId].teams[2].members = t2Members;
    rooms[roomId].spectators = currentSpectators;
    rooms[roomId].users = currentUsers;

    io.to(roomId).emit('boardUpdated', {
      board: rooms[roomId].board,
      captures: rooms[roomId].captures,
      lastMoves: rooms[roomId].lastMoves,
      lastActors: rooms[roomId].lastActors,
      teams: serializeTeams(rooms[roomId].teams),
      capturedCount: 0,
      lastMoveInfo: null
    });
  });

  socket.on('disconnect', () => {
    const roomId = socket.roomId;
    const room = rooms[roomId];
    if (!room) return;

    removeFromAllRoles(room, socket.id);
    delete room.users[socket.id];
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
