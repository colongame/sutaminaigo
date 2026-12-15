const express = require('express');
const http = require('http');
const { Server } = require('socket.io');
const path = require('path');

const app = express();
const server = http.createServer(app);
const io = new Server(server);

app.use(express.static(path.join(__dirname, 'public')));

// ===== リアルタイム囲碁（既存モード） =====
const SIZE = 19;
const MAX_STAMINA = 10;
const NORMAL_INTERVAL = 5000;
const GENKI_INTERVAL = 4000;
const GENKI_THRESHOLD = 6000;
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
    users: {},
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

function getGroupAndLibertiesGeneric(targetBoard, boardSize, startX, startY) {
  const color = targetBoard[startY][startX];
  const visited = Array.from({ length: boardSize }, () => Array(boardSize).fill(false));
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
      if (nx < 0 || nx >= boardSize || ny < 0 || ny >= boardSize) continue;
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

function getGroupAndLiberties(targetBoard, startX, startY) {
  return getGroupAndLibertiesGeneric(targetBoard, SIZE, startX, startY);
}

// ===== 普通の囲碁（オンライン対局・終局整地・一色碁対応） =====
const standardRooms = {};

function getStarPoints(boardSize) {
  if (boardSize === 19) return [3, 9, 15];
  if (boardSize === 13) return [3, 6, 9];
  return [2, 4, 6];
}

function getHandicapCoords(boardSize, count) {
  const stars = getStarPoints(boardSize);
  const low = stars[0], mid = stars[1], high = stars[2];
  const map = {
    2: [[high, low], [low, high]],
    3: [[high, low], [low, high], [high, high]],
    4: [[high, low], [low, high], [high, high], [low, low]],
    5: [[high, low], [low, high], [high, high], [low, low], [mid, mid]],
    6: [[high, low], [low, high], [high, high], [low, low], [low, mid], [high, mid]],
    9: [[high, low], [low, high], [high, high], [low, low], [low, mid], [high, mid], [mid, low], [mid, high], [mid, mid]]
  };
  return map[count] || [];
}

function createStandardRoom(settings = {}) {
  const size = [9, 13, 19].includes(Number(settings.size)) ? Number(settings.size) : 19;
  const handicap = [0, 2, 3, 4, 5, 6, 9].includes(Number(settings.handicap)) ? Number(settings.handicap) : 0;
  const komi = !isNaN(parseFloat(settings.komi)) ? parseFloat(settings.komi) : (handicap > 0 ? 0 : 6.5);
  const ruleSet = settings.ruleSet === 'chinese' ? 'chinese' : 'japanese';
  const byoyomiSec = [0, 10, 20, 30, 60].includes(Number(settings.byoyomiSec)) ? Number(settings.byoyomiSec) : 0;

  const board = Array.from({ length: size }, () => Array(size).fill(0));
  if (handicap > 0) {
    for (const [hx, hy] of getHandicapCoords(size, handicap)) {
      board[hy][hx] = 1;
    }
  }

  return {
    settings: { size, handicap, komi, ruleSet, byoyomiSec },
    board,
    captures: { 1: 0, 2: 0 },
    recentBoards: [],
    moveHistory: [],
    lastMove: null,
    currentTurn: handicap > 0 ? 2 : 1,
    consecutivePasses: 0,
    phase: 'playing', // 'playing' | 'scoring' | 'finished'
    deadStones: new Set(),
    territoryMap: [],
    playerTimers: { 1: byoyomiSec, 2: byoyomiSec },
    lastTick: Date.now(),
    resultData: null,
    users: {}, // socketId -> { name, role }
    seats: { 1: null, 2: null }, // socketId or null
    spectators: new Set()
  };
}

function autoDetectDeadStonesStd(room) {
  room.deadStones.clear();
  const size = room.settings.size;
  const visited = Array.from({ length: size }, () => Array(size).fill(false));
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      if (room.board[y][x] !== 0 && !visited[y][x]) {
        const g = getGroupAndLibertiesGeneric(room.board, size, x, y);
        for (const [sx, sy] of g.stones) visited[sy][sx] = true;
        if (g.liberties === 1) {
          for (const [sx, sy] of g.stones) room.deadStones.add(`${sx},${sy}`);
        }
      }
    }
  }
}

function computeTerritoryAndScoreStd(room) {
  const size = room.settings.size;
  const cleanBoard = room.board.map((row, y) =>
    row.map((cell, x) => (room.deadStones.has(`${x},${y}`) ? 0 : cell))
  );

  const territoryMap = Array.from({ length: size }, () => Array(size).fill(0));
  const visited = Array.from({ length: size }, () => Array(size).fill(false));

  let blackTerritory = 0;
  let whiteTerritory = 0;
  let blackStonesOnBoard = 0;
  let whiteStonesOnBoard = 0;
  let deadWhiteCount = 0;
  let deadBlackCount = 0;

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      if (room.deadStones.has(`${x},${y}`)) {
        if (room.board[y][x] === 1) deadBlackCount++;
        if (room.board[y][x] === 2) deadWhiteCount++;
      } else {
        if (room.board[y][x] === 1) blackStonesOnBoard++;
        if (room.board[y][x] === 2) whiteStonesOnBoard++;
      }
    }
  }

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      if (cleanBoard[y][x] === 0 && !visited[y][x]) {
        const region = [];
        const borders = new Set();
        const q = [[x, y]];
        visited[y][x] = true;

        while (q.length > 0) {
          const [cx, cy] = q.shift();
          region.push([cx, cy]);
          for (const [dx, dy] of DIRS) {
            const nx = cx + dx, ny = cy + dy;
            if (nx < 0 || nx >= size || ny < 0 || ny >= size) continue;
            if (cleanBoard[ny][nx] === 0 && !visited[ny][nx]) {
              visited[ny][nx] = true;
              q.push([nx, ny]);
            } else if (cleanBoard[ny][nx] === 1 || cleanBoard[ny][nx] === 2) {
              borders.add(cleanBoard[ny][nx]);
            }
          }
        }

        let owner = 0;
        if (borders.size === 1) {
          owner = borders.has(1) ? 1 : 2;
        }
        for (const [rx, ry] of region) {
          territoryMap[ry][rx] = owner;
        }
        if (owner === 1) blackTerritory += region.length;
        if (owner === 2) whiteTerritory += region.length;
      }
    }
  }

  room.territoryMap = territoryMap;
  const { komi, ruleSet } = room.settings;
  let blackTotal = 0;
  let whiteTotal = 0;
  let blackPrisoners = room.captures[1] + deadWhiteCount;
  let whitePrisoners = room.captures[2] + deadBlackCount;

  if (ruleSet === 'japanese') {
    blackTotal = blackTerritory + blackPrisoners;
    whiteTotal = whiteTerritory + whitePrisoners + komi;
  } else {
    blackTotal = blackTerritory + blackStonesOnBoard;
    whiteTotal = whiteTerritory + whiteStonesOnBoard + komi;
  }

  return {
    blackTotal,
    whiteTotal,
    blackTerritory,
    whiteTerritory,
    blackPrisoners,
    whitePrisoners,
    deadWhiteCount,
    deadBlackCount,
    blackStonesOnBoard,
    whiteStonesOnBoard,
    komi,
    ruleSet
  };
}

function serializeStandardRoom(room) {
  const blackUser = room.seats[1] ? room.users[room.seats[1]] : null;
  const whiteUser = room.seats[2] ? room.users[room.seats[2]] : null;
  const spectatorMembers = [];
  for (const sid of room.spectators) {
    if (room.users[sid]) spectatorMembers.push({ id: sid, name: room.users[sid].name });
  }

  let scoringSummary = null;
  if (room.phase === 'scoring' || room.phase === 'finished') {
    scoringSummary = computeTerritoryAndScoreStd(room);
  }

  return {
    settings: room.settings,
    board: room.board,
    captures: room.captures,
    lastMove: room.lastMove,
    currentTurn: room.currentTurn,
    consecutivePasses: room.consecutivePasses,
    phase: room.phase,
    deadStones: Array.from(room.deadStones),
    territoryMap: room.territoryMap,
    playerTimers: room.playerTimers,
    canUndo: room.moveHistory.length > 0 && room.phase === 'playing',
    resultData: room.resultData,
    scoringSummary,
    players: {
      1: blackUser ? { id: room.seats[1], name: blackUser.name } : null,
      2: whiteUser ? { id: room.seats[2], name: whiteUser.name } : null
    },
    spectatorCount: spectatorMembers.length,
    spectatorMembers
  };
}

function broadcastStdState(roomId, extraEvent = null, extraPayload = null) {
  const room = standardRooms[roomId];
  if (!room) return;
  io.to(`std_${roomId}`).emit('stdState', serializeStandardRoom(room));
  if (extraEvent) {
    io.to(`std_${roomId}`).emit(extraEvent, extraPayload);
  }
}

function removeStdUser(room, socketId) {
  if (room.seats[1] === socketId) room.seats[1] = null;
  if (room.seats[2] === socketId) room.seats[2] = null;
  room.spectators.delete(socketId);
}

// リアルタイム囲碁＆普通の囲碁の定期タイマー更新
setInterval(() => {
  const now = Date.now();

  // 1. リアルタイム囲碁のスタミナ回復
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

  // 2. 普通の囲碁（オンライン）の秒読み進行
  for (const roomId in standardRooms) {
    const room = standardRooms[roomId];
    const dt = (now - room.lastTick) / 1000;
    room.lastTick = now;

    if (room.phase !== 'playing') continue;
    if (room.settings.byoyomiSec <= 0) continue;
    if (!room.seats[1] || !room.seats[2]) continue; // 両者揃ってからカウント

    room.playerTimers[room.currentTurn] -= dt;
    if (room.playerTimers[room.currentTurn] <= 0) {
      room.playerTimers[room.currentTurn] = 0;
      const loser = room.currentTurn === 1 ? '黒' : '白';
      const winner = room.currentTurn === 1 ? '白' : '黒';
      room.phase = 'finished';
      room.resultData = {
        title: `${winner}の中押し勝ち（時間切れ）`,
        reason: `${loser}の秒読み時間が切れました。`
      };
      broadcastStdState(roomId);
    } else {
      io.to(`std_${roomId}`).emit('stdTimerSync', {
        playerTimers: room.playerTimers,
        currentTurn: room.currentTurn
      });
    }
  }
}, 100);

io.on('connection', (socket) => {
  // ===== リアルタイム囲碁（既存） =====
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

  // ===== 普通の囲碁（オンライン対局・終局整地・一色碁対応） =====
  socket.on('stdJoinRoom', ({ roomId, playerName, preferredRole = 'auto', settings = {} }) => {
    if (!roomId) return;
    socket.join(`std_${roomId}`);
    socket.stdRoomId = roomId;

    if (!standardRooms[roomId]) {
      standardRooms[roomId] = createStandardRoom(settings);
    }
    const room = standardRooms[roomId];
    removeStdUser(room, socket.id);

    const cleanName = sanitizeName(playerName, Object.keys(room.users).length + 1);
    let assignedRole = 0;

    if (preferredRole === 1 && !room.seats[1]) {
      room.seats[1] = socket.id;
      assignedRole = 1;
    } else if (preferredRole === 2 && !room.seats[2]) {
      room.seats[2] = socket.id;
      assignedRole = 2;
    } else if (preferredRole === 'auto') {
      if (!room.seats[1]) {
        room.seats[1] = socket.id;
        assignedRole = 1;
      } else if (!room.seats[2]) {
        room.seats[2] = socket.id;
        assignedRole = 2;
      } else {
        room.spectators.add(socket.id);
        assignedRole = 0;
      }
    } else {
      room.spectators.add(socket.id);
      assignedRole = 0;
    }

    room.users[socket.id] = { name: cleanName, role: assignedRole };
    room.lastTick = Date.now();

    socket.emit('stdAssigned', {
      role: assignedRole,
      myName: cleanName
    });
    broadcastStdState(roomId);
  });

  socket.on('stdSwitchRole', (targetRole) => {
    const roomId = socket.stdRoomId;
    const room = standardRooms[roomId];
    if (!room || ![0, 1, 2].includes(targetRole)) return;

    if ((targetRole === 1 && room.seats[1] && room.seats[1] !== socket.id) ||
        (targetRole === 2 && room.seats[2] && room.seats[2] !== socket.id)) {
      socket.emit('stdError', 'その席はすでに他のプレイヤーが座っています');
      return;
    }

    removeStdUser(room, socket.id);
    if (targetRole === 1) room.seats[1] = socket.id;
    else if (targetRole === 2) room.seats[2] = socket.id;
    else room.spectators.add(socket.id);

    if (room.users[socket.id]) {
      room.users[socket.id].role = targetRole;
    }
    room.lastTick = Date.now();

    socket.emit('stdAssigned', {
      role: targetRole,
      myName: room.users[socket.id]?.name || 'プレイヤー'
    });
    broadcastStdState(roomId);
  });

  socket.on('stdPlayMove', ({ x, y }) => {
    const roomId = socket.stdRoomId;
    const room = standardRooms[roomId];
    if (!room || room.phase !== 'playing') return;

    const myColor = room.seats[1] === socket.id ? 1 : room.seats[2] === socket.id ? 2 : 0;
    if (myColor === 0 || myColor !== room.currentTurn) {
      socket.emit('stdError', 'あなたの手番ではありません');
      return;
    }

    const size = room.settings.size;
    if (x < 0 || x >= size || y < 0 || y >= size || room.board[y][x] !== 0) return;

    const nextBoard = room.board.map(r => [...r]);
    nextBoard[y][x] = myColor;
    const opponent = myColor === 1 ? 2 : 1;
    let capturedCount = 0;

    for (const [dx, dy] of DIRS) {
      const nx = x + dx, ny = y + dy;
      if (nx < 0 || nx >= size || ny < 0 || ny >= size) continue;
      if (nextBoard[ny][nx] === opponent) {
        const group = getGroupAndLibertiesGeneric(nextBoard, size, nx, ny);
        if (group.liberties === 0) {
          for (const [sx, sy] of group.stones) {
            nextBoard[sy][sx] = 0;
            capturedCount++;
          }
        }
      }
    }

    const myGroup = getGroupAndLibertiesGeneric(nextBoard, size, x, y);
    if (myGroup.liberties === 0) {
      socket.emit('stdError', '自殺手のため打てません');
      return;
    }

    const nextBoardStr = JSON.stringify(nextBoard);
    if (room.recentBoards.includes(nextBoardStr)) {
      socket.emit('stdError', 'コウのためすぐには取り返せません');
      return;
    }

    // 履歴保存
    room.moveHistory.push({
      board: room.board.map(r => [...r]),
      captures: { ...room.captures },
      recentBoards: [...room.recentBoards],
      lastMove: room.lastMove ? { ...room.lastMove } : null,
      currentTurn: room.currentTurn,
      consecutivePasses: room.consecutivePasses
    });

    room.recentBoards.push(JSON.stringify(room.board));
    if (room.recentBoards.length > 2) room.recentBoards.shift();

    room.board = nextBoard;
    room.captures[myColor] += capturedCount;
    room.lastMove = { x, y, color: myColor };
    room.consecutivePasses = 0;

    room.currentTurn = opponent;
    if (room.settings.byoyomiSec > 0) {
      room.playerTimers[room.currentTurn] = room.settings.byoyomiSec;
    }
    room.lastTick = Date.now();

    broadcastStdState(roomId, 'stdSound', { type: 'stone', isCapture: capturedCount > 0 });
  });

  socket.on('stdPass', () => {
    const roomId = socket.stdRoomId;
    const room = standardRooms[roomId];
    if (!room || room.phase !== 'playing') return;

    const myColor = room.seats[1] === socket.id ? 1 : room.seats[2] === socket.id ? 2 : 0;
    if (myColor === 0 || myColor !== room.currentTurn) return;

    room.moveHistory.push({
      board: room.board.map(r => [...r]),
      captures: { ...room.captures },
      recentBoards: [...room.recentBoards],
      lastMove: room.lastMove ? { ...room.lastMove } : null,
      currentTurn: room.currentTurn,
      consecutivePasses: room.consecutivePasses
    });

    room.consecutivePasses++;
    const passer = myColor === 1 ? '黒' : '白';

    if (room.consecutivePasses >= 2) {
      room.phase = 'scoring';
      autoDetectDeadStonesStd(room);
      broadcastStdState(roomId, 'stdToast', '双方パスにより終局整地モードに入りました');
      return;
    }

    room.currentTurn = myColor === 1 ? 2 : 1;
    if (room.settings.byoyomiSec > 0) {
      room.playerTimers[room.currentTurn] = room.settings.byoyomiSec;
    }
    room.lastTick = Date.now();
    broadcastStdState(roomId, 'stdToast', `${passer}がパスしました`);
  });

  socket.on('stdUndo', () => {
    const roomId = socket.stdRoomId;
    const room = standardRooms[roomId];
    if (!room || room.phase !== 'playing' || room.moveHistory.length === 0) return;

    const myColor = room.seats[1] === socket.id ? 1 : room.seats[2] === socket.id ? 2 : 0;
    if (myColor === 0) return;

    const snap = room.moveHistory.pop();
    room.board = snap.board;
    room.captures = snap.captures;
    room.recentBoards = snap.recentBoards;
    room.lastMove = snap.lastMove;
    room.currentTurn = snap.currentTurn;
    room.consecutivePasses = snap.consecutivePasses;
    if (room.settings.byoyomiSec > 0) {
      room.playerTimers[room.currentTurn] = room.settings.byoyomiSec;
    }
    room.lastTick = Date.now();
    broadcastStdState(roomId, 'stdToast', '1手戻しました');
  });

  socket.on('stdEnterScoring', () => {
    const roomId = socket.stdRoomId;
    const room = standardRooms[roomId];
    if (!room || room.phase !== 'playing') return;
    const myColor = room.seats[1] === socket.id ? 1 : room.seats[2] === socket.id ? 2 : 0;
    if (myColor === 0) return;

    room.phase = 'scoring';
    autoDetectDeadStonesStd(room);
    broadcastStdState(roomId, 'stdToast', '終局整地モードに入りました');
  });

  socket.on('stdToggleDeadStone', ({ x, y }) => {
    const roomId = socket.stdRoomId;
    const room = standardRooms[roomId];
    if (!room || room.phase !== 'scoring') return;
    const myColor = room.seats[1] === socket.id ? 1 : room.seats[2] === socket.id ? 2 : 0;
    if (myColor === 0) return;

    const size = room.settings.size;
    if (x < 0 || x >= size || y < 0 || y >= size || room.board[y][x] === 0) return;

    const g = getGroupAndLibertiesGeneric(room.board, size, x, y);
    const isCurrentlyDead = room.deadStones.has(`${x},${y}`);
    for (const [sx, sy] of g.stones) {
      if (isCurrentlyDead) room.deadStones.delete(`${sx},${sy}`);
      else room.deadStones.add(`${sx},${sy}`);
    }
    broadcastStdState(roomId, 'stdSound', { type: 'beep' });
  });

  socket.on('stdResumePlay', () => {
    const roomId = socket.stdRoomId;
    const room = standardRooms[roomId];
    if (!room || room.phase !== 'scoring') return;
    const myColor = room.seats[1] === socket.id ? 1 : room.seats[2] === socket.id ? 2 : 0;
    if (myColor === 0) return;

    room.phase = 'playing';
    room.consecutivePasses = 0;
    room.deadStones.clear();
    room.territoryMap = [];
    room.lastTick = Date.now();
    broadcastStdState(roomId, 'stdToast', '対局を再開しました');
  });

  socket.on('stdConfirmResult', () => {
    const roomId = socket.stdRoomId;
    const room = standardRooms[roomId];
    if (!room || room.phase !== 'scoring') return;
    const myColor = room.seats[1] === socket.id ? 1 : room.seats[2] === socket.id ? 2 : 0;
    if (myColor === 0) return;

    const res = computeTerritoryAndScoreStd(room);
    room.phase = 'finished';
    const diff = Math.abs(res.blackTotal - res.whiteTotal);
    let title = '終局結果：持碁（引き分け）';
    if (res.blackTotal > res.whiteTotal) title = `終局結果：黒の ${diff}目 勝ち！`;
    else if (res.whiteTotal > res.blackTotal) title = `終局結果：白の ${diff}目 勝ち！`;

    room.resultData = {
      title,
      reason: `黒合計: ${res.blackTotal}目  /  白合計: ${res.whiteTotal}目（コミ ${res.komi}目）
ルール: ${res.ruleSet === 'japanese' ? '日本ルール（地＋アゲハマ）' : '中国ルール（地＋盤上石）'}`
    };
    broadcastStdState(roomId);
  });

  socket.on('stdResign', () => {
    const roomId = socket.stdRoomId;
    const room = standardRooms[roomId];
    if (!room || room.phase !== 'playing') return;
    const myColor = room.seats[1] === socket.id ? 1 : room.seats[2] === socket.id ? 2 : 0;
    if (myColor === 0) return;

    const loser = myColor === 1 ? '黒' : '白';
    const winner = myColor === 1 ? '白' : '黒';
    room.phase = 'finished';
    room.resultData = {
      title: `${winner}の中押し勝ち！`,
      reason: `${loser}が投了しました。`
    };
    broadcastStdState(roomId);
  });

  socket.on('stdNewGame', (newSettings) => {
    const roomId = socket.stdRoomId;
    const room = standardRooms[roomId];
    if (!room) return;
    const myColor = room.seats[1] === socket.id ? 1 : room.seats[2] === socket.id ? 2 : 0;
    if (myColor === 0) {
      socket.emit('stdError', '観戦者は新規対局を開始できません');
      return;
    }

    const oldSeats = { ...room.seats };
    const oldSpectators = new Set(room.spectators);
    const oldUsers = { ...room.users };

    standardRooms[roomId] = createStandardRoom(newSettings || room.settings);
    standardRooms[roomId].seats = oldSeats;
    standardRooms[roomId].spectators = oldSpectators;
    standardRooms[roomId].users = oldUsers;
    broadcastStdState(roomId, 'stdToast', '新しい対局を開始しました');
  });

  socket.on('disconnect', () => {
    // リアルタイム囲碁側の退出処理
    const roomId = socket.roomId;
    const room = rooms[roomId];
    if (room) {
      removeFromAllRoles(room, socket.id);
      delete room.users[socket.id];
      broadcastRoomStatus(roomId);
      if (room.teams[1].members.size === 0 && room.teams[2].members.size === 0 && room.spectators.size === 0) {
        delete rooms[roomId];
      }
    }

    // 普通の囲碁（オンライン）側の退出処理
    const stdRoomId = socket.stdRoomId;
    const stdRoom = standardRooms[stdRoomId];
    if (stdRoom) {
      removeStdUser(stdRoom, socket.id);
      delete stdRoom.users[socket.id];
      broadcastStdState(stdRoomId);
      if (!stdRoom.seats[1] && !stdRoom.seats[2] && stdRoom.spectators.size === 0) {
        delete standardRooms[stdRoomId];
      }
    }
  });
});

const PORT = process.env.PORT || 3000;
server.listen(PORT, () => {
  console.log(`Server running on port ${PORT}`);
});
