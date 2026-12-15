const express = require('express');
const http = require('http');
const { Server } = require('socket.io');
const path = require('path');

const app = express();
const server = http.createServer(app);
const io = new Server(server);

app.use(express.static(path.join(__dirname, 'public')));

// ===== 共通ヘルパー =====
const DIRS = [[1, 0], [-1, 0], [0, 1], [0, -1]];

function sanitizeName(rawName, fallbackNum) {
  if (typeof rawName !== 'string') return `プレイヤー${fallbackNum}`;
  const trimmed = rawName.trim().slice(0, 16);
  return trimmed || `プレイヤー${fallbackNum}`;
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

// =========================================================
// 1. リアルタイム囲碁（既存モード）
// =========================================================
const SIZE = 19;
const MAX_STAMINA = 10;
const NORMAL_INTERVAL = 5000;
const GENKI_INTERVAL = 4000;
const GENKI_THRESHOLD = 6000;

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
    if (u) list.push({ id: sid, name: u.name });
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
  return getGroupAndLibertiesGeneric(targetBoard, SIZE, startX, startY);
}

// =========================================================
// 2. 普通の囲碁（オンライン対局・終局整地・一色碁対応）
// =========================================================
const standardRooms = {};

function createStandardRoom(settings = {}) {
  const size = [9, 13, 19].includes(Number(settings.size)) ? Number(settings.size) : 19;
  const handicap = [0, 2, 3, 4, 5, 6, 9].includes(Number(settings.handicap)) ? Number(settings.handicap) : 0;
  const komi = !isNaN(parseFloat(settings.komi)) ? parseFloat(settings.komi) : (handicap > 0 ? 0 : 6.5);
  const ruleSet = settings.ruleSet === 'chinese' ? 'chinese' : 'japanese';
  const byoyomiSec = [0, 10, 20, 30, 60].includes(Number(settings.byoyomiSec)) ? Number(settings.byoyomiSec) : 0;
  const oneColor = Boolean(settings.oneColor);

  const board = Array.from({ length: size }, () => Array(size).fill(0));
  if (handicap > 0) {
    for (const [hx, hy] of getHandicapCoords(size, handicap)) {
      board[hy][hx] = 1;
    }
  }

  return {
    settings: { size, handicap, komi, ruleSet, byoyomiSec, oneColor },
    board,
    captures: { 1: 0, 2: 0 },
    recentBoards: [],
    moveHistory: [],
    lastMove: null,
    currentTurn: handicap > 0 ? 2 : 1,
    consecutivePasses: 0,
    phase: 'playing',
    deadStones: new Set(),
    territoryMap: [],
    playerTimers: { 1: byoyomiSec, 2: byoyomiSec },
    lastTick: Date.now(),
    resultData: null,
    users: {},
    seats: { 1: null, 2: null },
    spectators: new Set()
  };
}

function autoDetectDeadStonesGeneric(room) {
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

function computeTerritoryAndScoreGeneric(room) {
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
  const blackPrisoners = room.captures[1] + deadWhiteCount;
  const whitePrisoners = room.captures[2] + deadBlackCount;

  const blackTotal = ruleSet === 'japanese' ? (blackTerritory + blackPrisoners) : (blackTerritory + blackStonesOnBoard);
  const whiteTotal = ruleSet === 'japanese' ? (whiteTerritory + whitePrisoners + komi) : (whiteTerritory + whiteStonesOnBoard + komi);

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
    scoringSummary = computeTerritoryAndScoreGeneric(room);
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

function removeSeatUser(room, socketId) {
  if (room.seats[1] === socketId) room.seats[1] = null;
  if (room.seats[2] === socketId) room.seats[2] = null;
  room.spectators.delete(socketId);
}

// =========================================================
// 3. ターン制カード囲碁（オンライン対局・山札・手札・効果同期）
// =========================================================
const cardRooms = {};

const CARD_POOL = [
  { id: 'normal', name: '通常着手', cost: 1, icon: '⚫', desc: '好きな交点に1手打ちます（基本カード）', target: 'point' },
  { id: 'double', name: '二連撃', cost: 3, icon: '⚡', desc: 'このターン続けて2回石を打てます！', target: 'instant' },
  { id: 'knight', name: '桂馬飛び', cost: 2, icon: '🐴', desc: '自分の石から桂馬の位置に打つとエネルギー+1還元！', target: 'point' },
  { id: 'snipe', name: '狙撃除去', cost: 3, icon: '🎯', desc: '相手の石1つを指定して直接取り除きます（アゲハマ+1）', target: 'oppStone' },
  { id: 'shield', name: '鉄壁の護り', cost: 2, icon: '🛡️', desc: '自分の石1連に1ターン破壊・狙撃・アタリ耐性を付与', target: 'ownStone' },
  { id: 'charge', name: '気合充填', cost: 0, icon: '🔥', desc: '即座にエネルギーを+2回復する', target: 'instant' },
  { id: 'draw2', name: '布石研究', cost: 1, icon: '📜', desc: '山札からカードを2枚引く', target: 'instant' },
  { id: 'convert', name: '寝返り工作', cost: 4, icon: '🌀', desc: '呼吸点2以下の相手石1つを自分の石に変える！', target: 'oppStone' }
];

const CARD_MAP = Object.fromEntries(CARD_POOL.map(c => [c.id, c]));

function buildCardDeck() {
  const recipe = [
    'normal', 'normal', 'normal', 'normal', 'normal', 'normal',
    'knight', 'knight', 'knight',
    'charge', 'charge', 'charge',
    'draw2', 'draw2',
    'double', 'double',
    'snipe', 'snipe',
    'shield', 'shield',
    'convert'
  ];
  for (let i = recipe.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [recipe[i], recipe[j]] = [recipe[j], recipe[i]];
  }
  return recipe;
}

function drawCardsForPlayer(room, pId, count) {
  const p = room.playersState[pId];
  for (let i = 0; i < count; i++) {
    if (p.deck.length === 0) {
      if (p.discard.length === 0) break;
      p.deck = [...p.discard];
      p.discard = [];
      for (let k = p.deck.length - 1; k > 0; k--) {
        const j = Math.floor(Math.random() * (k + 1));
        [p.deck[k], p.deck[j]] = [p.deck[j], p.deck[k]];
      }
    }
    if (p.hand.length < 7 && p.deck.length > 0) {
      p.hand.push(p.deck.pop());
    }
  }
}

function createCardRoom(settings = {}) {
  const size = [9, 13, 19].includes(Number(settings.size)) ? Number(settings.size) : 13;
  const komi = !isNaN(parseFloat(settings.komi)) ? parseFloat(settings.komi) : 6.5;
  const ruleSet = settings.ruleSet === 'chinese' ? 'chinese' : 'japanese';

  const room = {
    settings: { size, komi, ruleSet },
    board: Array.from({ length: size }, () => Array(size).fill(0)),
    captures: { 1: 0, 2: 0 },
    recentBoards: [],
    lastMove: null,
    currentTurn: 1,
    turnCount: 1,
    consecutivePasses: 0,
    phase: 'playing', // 'playing' | 'scoring' | 'finished'
    deadStones: new Set(),
    territoryMap: [],
    protectedGroups: [], // [{ color, stones: [[x,y],...], expireTurnOwner }]
    extraPlacements: 0,
    resultData: null,
    logs: ['カード囲碁（オンライン対局）が開始されました！'],
    playersState: {
      1: { energy: 3, maxEnergy: 6, deck: buildCardDeck(), hand: [], discard: [] },
      2: { energy: 3, maxEnergy: 6, deck: buildCardDeck(), hand: [], discard: [] }
    },
    users: {},
    seats: { 1: null, 2: null },
    spectators: new Set()
  };

  drawCardsForPlayer(room, 1, 4);
  drawCardsForPlayer(room, 2, 4);
  return room;
}

function addCardLog(room, text) {
  room.logs.unshift(`T${room.turnCount}: ${text}`);
  if (room.logs.length > 30) room.logs.pop();
}

function isProtectedCoord(room, x, y) {
  return room.protectedGroups.some(pg => pg.stones.some(([sx, sy]) => sx === x && sy === y));
}

function evaluateCardStonePlacement(room, playerColor, x, y) {
  const size = room.settings.size;
  if (x < 0 || x >= size || y < 0 || y >= size) return { ok: false, reason: '範囲外です' };
  if (room.board[y][x] !== 0) return { ok: false, reason: 'すでに石があります' };

  const nextBoard = room.board.map(r => [...r]);
  nextBoard[y][x] = playerColor;
  const opponent = playerColor === 1 ? 2 : 1;
  let capturedCount = 0;

  for (const [dx, dy] of DIRS) {
    const nx = x + dx, ny = y + dy;
    if (nx < 0 || nx >= size || ny < 0 || ny >= size) continue;
    if (nextBoard[ny][nx] === opponent) {
      if (isProtectedCoord(room, nx, ny)) continue;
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
    return { ok: false, reason: '自殺手のため打てません' };
  }

  const nextBoardStr = JSON.stringify(nextBoard);
  if (room.recentBoards.includes(nextBoardStr)) {
    return { ok: false, reason: 'コウのためすぐには取り返せません' };
  }

  return { ok: true, nextBoard, capturedCount, prevBoardStr: JSON.stringify(room.board) };
}

function isKnightMoveFromOwn(board, size, playerColor, x, y) {
  const knightOffsets = [
    [1, 2], [2, 1], [-1, 2], [-2, 1],
    [1, -2], [2, -1], [-1, -2], [-2, -1]
  ];
  for (const [dx, dy] of knightOffsets) {
    const nx = x + dx, ny = y + dy;
    if (nx >= 0 && nx < size && ny >= 0 && ny < size && board[ny][nx] === playerColor) {
      return true;
    }
  }
  return false;
}

function advanceCardTurn(room) {
  const nextTurn = room.currentTurn === 1 ? 2 : 1;
  room.currentTurn = nextTurn;
  if (nextTurn === 1) room.turnCount++;
  room.extraPlacements = 0;

  // 相手ターン開始時にそのプレイヤーが貼っていた鉄壁を解除
  room.protectedGroups = room.protectedGroups.filter(pg => pg.owner !== nextTurn);

  const p = room.playersState[nextTurn];
  p.maxEnergy = Math.min(8, 3 + Math.floor((room.turnCount - 1) / 2));
  p.energy = Math.min(p.maxEnergy, p.energy + 3);
  drawCardsForPlayer(room, nextTurn, 1);
}

function serializeCardRoomForSocket(room, socketId) {
  const blackUser = room.seats[1] ? room.users[room.seats[1]] : null;
  const whiteUser = room.seats[2] ? room.users[room.seats[2]] : null;
  const spectatorMembers = [];
  for (const sid of room.spectators) {
    if (room.users[sid]) spectatorMembers.push({ id: sid, name: room.users[sid].name });
  }

  const myRole = room.seats[1] === socketId ? 1 : room.seats[2] === socketId ? 2 : 0;

  let scoringSummary = null;
  if (room.phase === 'scoring' || room.phase === 'finished') {
    scoringSummary = computeTerritoryAndScoreGeneric(room);
  }

  // 手札は自分の席の分だけ中身を送り、相手の手札は枚数のみ送る（観戦者は両方枚数のみ）
  const playersInfo = {};
  for (const pId of [1, 2]) {
    const ps = room.playersState[pId];
    const seatUser = room.seats[pId] ? room.users[room.seats[pId]] : null;
    playersInfo[pId] = {
      user: seatUser ? { id: room.seats[pId], name: seatUser.name } : null,
      energy: ps.energy,
      maxEnergy: ps.maxEnergy,
      deckCount: ps.deck.length,
      discardCount: ps.discard.length,
      handCount: ps.hand.length,
      hand: myRole === pId ? ps.hand.map(cid => CARD_MAP[cid]) : null
    };
  }

  return {
    settings: room.settings,
    board: room.board,
    captures: room.captures,
    lastMove: room.lastMove,
    currentTurn: room.currentTurn,
    turnCount: room.turnCount,
    consecutivePasses: room.consecutivePasses,
    phase: room.phase,
    deadStones: Array.from(room.deadStones),
    territoryMap: room.territoryMap,
    protectedGroups: room.protectedGroups,
    extraPlacements: room.extraPlacements,
    resultData: room.resultData,
    scoringSummary,
    logs: room.logs,
    players: playersInfo,
    spectatorCount: spectatorMembers.length,
    spectatorMembers
  };
}

function broadcastCardState(roomId, extraEvent = null, extraPayload = null) {
  const room = cardRooms[roomId];
  if (!room) return;
  const roomSockets = io.sockets.adapter.rooms.get(`card_${roomId}`);
  if (roomSockets) {
    for (const sid of roomSockets) {
      const targetSocket = io.sockets.sockets.get(sid);
      if (targetSocket) {
        targetSocket.emit('cardState', serializeCardRoomForSocket(room, sid));
      }
    }
  }
  if (extraEvent) {
    io.to(`card_${roomId}`).emit(extraEvent, extraPayload);
  }
}

// 定期タイマー（リアルタイム囲碁・普通の囲碁）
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

  for (const roomId in standardRooms) {
    const room = standardRooms[roomId];
    const dt = (now - room.lastTick) / 1000;
    room.lastTick = now;

    if (room.phase !== 'playing') continue;
    if (room.settings.byoyomiSec <= 0) continue;
    if (!room.seats[1] || !room.seats[2]) continue;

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
  // ===== 1. リアルタイム囲碁 =====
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
    if (!room || ![0, 1, 2].includes(targetColor)) return;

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

    const actorName = room.users[socket.id]?.name || 'プレイヤー';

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

  // ===== 2. 普通の囲碁（オンライン対局・終局整地・一色碁対応） =====
  socket.on('stdJoinRoom', ({ roomId, playerName, preferredRole = 'auto', settings = {} }) => {
    if (!roomId) return;
    socket.join(`std_${roomId}`);
    socket.stdRoomId = roomId;

    if (!standardRooms[roomId]) {
      standardRooms[roomId] = createStandardRoom(settings);
    }
    const room = standardRooms[roomId];
    removeSeatUser(room, socket.id);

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

    socket.emit('stdAssigned', { role: assignedRole, myName: cleanName });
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

    removeSeatUser(room, socket.id);
    if (targetRole === 1) room.seats[1] = socket.id;
    else if (targetRole === 2) room.seats[2] = socket.id;
    else room.spectators.add(socket.id);

    if (room.users[socket.id]) room.users[socket.id].role = targetRole;
    room.lastTick = Date.now();

    socket.emit('stdAssigned', { role: targetRole, myName: room.users[socket.id]?.name || 'プレイヤー' });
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
      autoDetectDeadStonesGeneric(room);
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
    autoDetectDeadStonesGeneric(room);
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

    const res = computeTerritoryAndScoreGeneric(room);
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

  socket.on('stdToggleOneColor', (enabled) => {
    const roomId = socket.stdRoomId;
    const room = standardRooms[roomId];
    if (!room) return;

    const myColor = room.seats[1] === socket.id ? 1 : room.seats[2] === socket.id ? 2 : 0;
    if (myColor === 0) {
      socket.emit('stdError', '観戦者は一色碁の設定を変更できません');
      return;
    }

    if (room.settings.oneColor && !enabled && room.phase !== 'finished') {
      socket.emit('stdError', '一色碁は対局が終了するまで解除できません');
      broadcastStdState(roomId);
      return;
    }

    room.settings.oneColor = Boolean(enabled);
    broadcastStdState(
      roomId,
      'stdToast',
      room.settings.oneColor
        ? '一色碁モードがONになりました（対局終了まで解除できません）'
        : '一色碁モードをOFFにしました'
    );
  });

  // ===== 3. ターン制カード囲碁（オンライン対局・山札/手札/効果同期） =====
  socket.on('cardJoinRoom', ({ roomId, playerName, preferredRole = 'auto', settings = {} }) => {
    if (!roomId) return;
    socket.join(`card_${roomId}`);
    socket.cardRoomId = roomId;

    if (!cardRooms[roomId]) {
      cardRooms[roomId] = createCardRoom(settings);
    }
    const room = cardRooms[roomId];
    removeSeatUser(room, socket.id);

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
    socket.emit('cardAssigned', { role: assignedRole, myName: cleanName });
    broadcastCardState(roomId);
  });

  socket.on('cardSwitchRole', (targetRole) => {
    const roomId = socket.cardRoomId;
    const room = cardRooms[roomId];
    if (!room || ![0, 1, 2].includes(targetRole)) return;

    if ((targetRole === 1 && room.seats[1] && room.seats[1] !== socket.id) ||
        (targetRole === 2 && room.seats[2] && room.seats[2] !== socket.id)) {
      socket.emit('cardError', 'その席はすでに他のプレイヤーが座っています');
      return;
    }

    removeSeatUser(room, socket.id);
    if (targetRole === 1) room.seats[1] = socket.id;
    else if (targetRole === 2) room.seats[2] = socket.id;
    else room.spectators.add(socket.id);

    if (room.users[socket.id]) room.users[socket.id].role = targetRole;
    socket.emit('cardAssigned', { role: targetRole, myName: room.users[socket.id]?.name || 'プレイヤー' });
    broadcastCardState(roomId);
  });

  // カード使用（instant系または対象座標指定）
  socket.on('cardUse', ({ handIndex, x, y }) => {
    const roomId = socket.cardRoomId;
    const room = cardRooms[roomId];
    if (!room || room.phase !== 'playing') return;

    const myColor = room.seats[1] === socket.id ? 1 : room.seats[2] === socket.id ? 2 : 0;
    if (myColor === 0 || myColor !== room.currentTurn) {
      socket.emit('cardError', 'あなたの手番ではありません');
      return;
    }

    const ps = room.playersState[myColor];
    if (typeof handIndex !== 'number' || handIndex < 0 || handIndex >= ps.hand.length) return;

    const cardId = ps.hand[handIndex];
    const card = CARD_MAP[cardId];
    if (!card) return;

    if (ps.energy < card.cost) {
      socket.emit('cardError', `エネルギーが足りません（必要: ${card.cost}）`);
      return;
    }

    const size = room.settings.size;
    const opponent = myColor === 1 ? 2 : 1;
    const actorLabel = myColor === 1 ? '黒' : '白';
    let isCapture = false;

    if (card.target === 'instant') {
      ps.energy -= card.cost;
      ps.hand.splice(handIndex, 1);
      ps.discard.push(cardId);

      if (card.id === 'charge') {
        ps.energy = Math.min(ps.maxEnergy, ps.energy + 2);
        addCardLog(room, `${actorLabel}が【${card.name}】を使用（エネルギー+2）`);
      } else if (card.id === 'draw2') {
        drawCardsForPlayer(room, myColor, 2);
        addCardLog(room, `${actorLabel}が【${card.name}】を使用（2枚ドロー）`);
      } else if (card.id === 'double') {
        room.extraPlacements += 2;
        addCardLog(room, `${actorLabel}が【${card.name}】を使用（連続2回着手可能！）`);
      }
      broadcastCardState(roomId, 'cardSound', { type: 'card' });
      return;
    }

    // 盤面座標が必要なカード
    if (typeof x !== 'number' || typeof y !== 'number' || x < 0 || x >= size || y < 0 || y >= size) {
      socket.emit('cardError', '盤面の対象マスを選択してください');
      return;
    }

    if (card.target === 'point') {
      const res = evaluateCardStonePlacement(room, myColor, x, y);
      if (!res.ok) {
        socket.emit('cardError', res.reason);
        return;
      }

      ps.energy -= card.cost;
      ps.hand.splice(handIndex, 1);
      ps.discard.push(cardId);

      room.recentBoards.push(res.prevBoardStr);
      if (room.recentBoards.length > 2) room.recentBoards.shift();

      room.board = res.nextBoard;
      room.captures[myColor] += res.capturedCount;
      room.lastMove = { x, y, color: myColor };
      room.consecutivePasses = 0;
      isCapture = res.capturedCount > 0;

      if (card.id === 'knight') {
        const bonus = isKnightMoveFromOwn(room.board, size, myColor, x, y);
        if (bonus) {
          ps.energy = Math.min(ps.maxEnergy, ps.energy + 1);
          addCardLog(room, `${actorLabel}が【桂馬飛び】成功！エネルギー+1還元`);
        } else {
          addCardLog(room, `${actorLabel}が【桂馬飛び】で着手`);
        }
      } else {
        addCardLog(room, `${actorLabel}が【${card.name}】で着手`);
      }

      if (room.extraPlacements > 0) {
        room.extraPlacements -= 1;
        if (room.extraPlacements > 0) {
          addCardLog(room, `⚡ 二連撃効果：${actorLabel}はもう1手打てます`);
        }
      }

      broadcastCardState(roomId, 'cardSound', { type: 'stone', isCapture });
      return;
    }

    if (card.target === 'oppStone') {
      if (room.board[y][x] !== opponent) {
        socket.emit('cardError', '相手の石を選択してください');
        return;
      }
      if (isProtectedCoord(room, x, y)) {
        socket.emit('cardError', 'その石は【鉄壁の護り】で保護されています！');
        return;
      }

      if (card.id === 'snipe') {
        ps.energy -= card.cost;
        ps.hand.splice(handIndex, 1);
        ps.discard.push(cardId);

        room.recentBoards.push(JSON.stringify(room.board));
        if (room.recentBoards.length > 2) room.recentBoards.shift();

        room.board[y][x] = 0;
        room.captures[myColor] += 1;
        room.lastMove = { x, y, color: myColor };
        room.consecutivePasses = 0;
        addCardLog(room, `${actorLabel}が【狙撃除去】で相手石を1つ破壊！`);
        broadcastCardState(roomId, 'cardSound', { type: 'stone', isCapture: true });
        return;
      }

      if (card.id === 'convert') {
        const g = getGroupAndLibertiesGeneric(room.board, size, x, y);
        if (g.liberties > 2) {
          socket.emit('cardError', '呼吸点が2以下の相手石にのみ使用できます');
          return;
        }
        ps.energy -= card.cost;
        ps.hand.splice(handIndex, 1);
        ps.discard.push(cardId);

        room.recentBoards.push(JSON.stringify(room.board));
        if (room.recentBoards.length > 2) room.recentBoards.shift();

        room.board[y][x] = myColor;
        room.lastMove = { x, y, color: myColor };
        room.consecutivePasses = 0;
        addCardLog(room, `${actorLabel}が【寝返り工作】で相手石を自石に寝返らせた！`);
        broadcastCardState(roomId, 'cardSound', { type: 'card' });
        return;
      }
    }

    if (card.target === 'ownStone') {
      if (room.board[y][x] !== myColor) {
        socket.emit('cardError', '自分の石を選択してください');
        return;
      }
      const g = getGroupAndLibertiesGeneric(room.board, size, x, y);
      ps.energy -= card.cost;
      ps.hand.splice(handIndex, 1);
      ps.discard.push(cardId);

      room.protectedGroups.push({
        owner: myColor,
        stones: g.stones
      });
      addCardLog(room, `${actorLabel}が【鉄壁の護り】を${g.stones.length}石の連に付与！`);
      broadcastCardState(roomId, 'cardSound', { type: 'card' });
    }
  });

  // 盤面直接クリックによる基本着手（コスト1消費して1手打つ。手札温存したい時や二連撃中にも便利）
  socket.on('cardDirectPlace', ({ x, y }) => {
    const roomId = socket.cardRoomId;
    const room = cardRooms[roomId];
    if (!room || room.phase !== 'playing') return;

    const myColor = room.seats[1] === socket.id ? 1 : room.seats[2] === socket.id ? 2 : 0;
    if (myColor === 0 || myColor !== room.currentTurn) {
      socket.emit('cardError', 'あなたの手番ではありません');
      return;
    }

    const ps = room.playersState[myColor];
    const isFreeExtra = room.extraPlacements > 0;
    const cost = isFreeExtra ? 0 : 1;

    if (ps.energy < cost) {
      socket.emit('cardError', 'エネルギーが足りません（基本着手コスト: 1）');
      return;
    }

    const res = evaluateCardStonePlacement(room, myColor, x, y);
    if (!res.ok) {
      socket.emit('cardError', res.reason);
      return;
    }

    ps.energy -= cost;
    room.recentBoards.push(res.prevBoardStr);
    if (room.recentBoards.length > 2) room.recentBoards.shift();

    room.board = res.nextBoard;
    room.captures[myColor] += res.capturedCount;
    room.lastMove = { x, y, color: myColor };
    room.consecutivePasses = 0;

    const actorLabel = myColor === 1 ? '黒' : '白';
    if (isFreeExtra) {
      room.extraPlacements -= 1;
      addCardLog(room, `${actorLabel}が二連撃の追加着手を実行`);
    } else {
      addCardLog(room, `${actorLabel}がエネルギー1を消費して直接着手`);
    }

    broadcastCardState(roomId, 'cardSound', { type: 'stone', isCapture: res.capturedCount > 0 });
  });

  // ターン終了ボタン
  socket.on('cardEndTurn', () => {
    const roomId = socket.cardRoomId;
    const room = cardRooms[roomId];
    if (!room || room.phase !== 'playing') return;

    const myColor = room.seats[1] === socket.id ? 1 : room.seats[2] === socket.id ? 2 : 0;
    if (myColor === 0 || myColor !== room.currentTurn) return;

    const actorLabel = myColor === 1 ? '黒' : '白';
    addCardLog(room, `${actorLabel}がターンを終了しました`);
    advanceCardTurn(room);
    broadcastCardState(roomId, 'cardSound', { type: 'beep' });
  });

  // パス（連続2回で終局整地へ）
  socket.on('cardPass', () => {
    const roomId = socket.cardRoomId;
    const room = cardRooms[roomId];
    if (!room || room.phase !== 'playing') return;

    const myColor = room.seats[1] === socket.id ? 1 : room.seats[2] === socket.id ? 2 : 0;
    if (myColor === 0 || myColor !== room.currentTurn) return;

    room.consecutivePasses++;
    const actorLabel = myColor === 1 ? '黒' : '白';
    addCardLog(room, `${actorLabel}がパスしました（連続${room.consecutivePasses}回目）`);

    if (room.consecutivePasses >= 2) {
      room.phase = 'scoring';
      autoDetectDeadStonesGeneric(room);
      broadcastCardState(roomId, 'cardToast', '双方パスにより終局整地モードに入りました');
      return;
    }

    advanceCardTurn(room);
    broadcastCardState(roomId, 'cardToast', `${actorLabel}がパスしました`);
  });

  socket.on('cardEnterScoring', () => {
    const roomId = socket.cardRoomId;
    const room = cardRooms[roomId];
    if (!room || room.phase !== 'playing') return;
    const myColor = room.seats[1] === socket.id ? 1 : room.seats[2] === socket.id ? 2 : 0;
    if (myColor === 0) return;

    room.phase = 'scoring';
    autoDetectDeadStonesGeneric(room);
    broadcastCardState(roomId, 'cardToast', '終局整地モードに入りました');
  });

  socket.on('cardToggleDeadStone', ({ x, y }) => {
    const roomId = socket.cardRoomId;
    const room = cardRooms[roomId];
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
    broadcastCardState(roomId, 'cardSound', { type: 'beep' });
  });

  socket.on('cardResumePlay', () => {
    const roomId = socket.cardRoomId;
    const room = cardRooms[roomId];
    if (!room || room.phase !== 'scoring') return;
    const myColor = room.seats[1] === socket.id ? 1 : room.seats[2] === socket.id ? 2 : 0;
    if (myColor === 0) return;

    room.phase = 'playing';
    room.consecutivePasses = 0;
    room.deadStones.clear();
    room.territoryMap = [];
    broadcastCardState(roomId, 'cardToast', '対局を再開しました');
  });

  socket.on('cardConfirmResult', () => {
    const roomId = socket.cardRoomId;
    const room = cardRooms[roomId];
    if (!room || room.phase !== 'scoring') return;
    const myColor = room.seats[1] === socket.id ? 1 : room.seats[2] === socket.id ? 2 : 0;
    if (myColor === 0) return;

    const res = computeTerritoryAndScoreGeneric(room);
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
    broadcastCardState(roomId);
  });

  socket.on('cardResign', () => {
    const roomId = socket.cardRoomId;
    const room = cardRooms[roomId];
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
    broadcastCardState(roomId);
  });

  socket.on('cardNewGame', (newSettings) => {
    const roomId = socket.cardRoomId;
    const room = cardRooms[roomId];
    if (!room) return;
    const myColor = room.seats[1] === socket.id ? 1 : room.seats[2] === socket.id ? 2 : 0;
    if (myColor === 0) {
      socket.emit('cardError', '観戦者は新規対局を開始できません');
      return;
    }

    const oldSeats = { ...room.seats };
    const oldSpectators = new Set(room.spectators);
    const oldUsers = { ...room.users };

    cardRooms[roomId] = createCardRoom(newSettings || room.settings);
    cardRooms[roomId].seats = oldSeats;
    cardRooms[roomId].spectators = oldSpectators;
    cardRooms[roomId].users = oldUsers;
    broadcastCardState(roomId, 'cardToast', '新しいカード囲碁対局を開始しました');
  });

  // ===== 切断処理 =====
  socket.on('disconnect', () => {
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

    const stdRoomId = socket.stdRoomId;
    const stdRoom = standardRooms[stdRoomId];
    if (stdRoom) {
      removeSeatUser(stdRoom, socket.id);
      delete stdRoom.users[socket.id];
      broadcastStdState(stdRoomId);
      if (!stdRoom.seats[1] && !stdRoom.seats[2] && stdRoom.spectators.size === 0) {
        delete standardRooms[stdRoomId];
      }
    }

    const cardRoomId = socket.cardRoomId;
    const cardRoom = cardRooms[cardRoomId];
    if (cardRoom) {
      removeSeatUser(cardRoom, socket.id);
      delete cardRoom.users[socket.id];
      broadcastCardState(cardRoomId);
      if (!cardRoom.seats[1] && !cardRoom.seats[2] && cardRoom.spectators.size === 0) {
        delete cardRooms[cardRoomId];
      }
    }
  });
});

const PORT = process.env.PORT || 3000;
server.listen(PORT, () => {
  console.log(`Server running on port ${PORT}`);
});
