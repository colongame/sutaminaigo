const express = require('express');
const http = require('http');
const { Server } = require('socket.io');
const path = require('path');
const fs = require('fs');

process.on('uncaughtException', (err) => {
  console.error('[uncaughtException]', err);
});
process.on('unhandledRejection', (reason) => {
  console.error('[unhandledRejection]', reason);
});

// ===== 超軽量Nano-AI推論エンジン（共通） =====
const REALTIME_BOT_ID = 'BOT_REALTIME_AI';
const CARD_BOT_ID = 'BOT_CARD_AI';
const SUPPORTED_BOARD_SIZES = new Set([9, 13, 19]);

function normalizeBoardSize(val, fallback = 19) {
  const n = Number(val);
  return SUPPORTED_BOARD_SIZES.has(n) ? n : fallback;
}

function normalizeWeightsDict(rawWeights) {
  if (!rawWeights || typeof rawWeights !== 'object') return null;
  const out = {};
  for (const [k, v] of Object.entries(rawWeights)) {
    const clean = k.replace(/^(?:module\.|net\.|model\.)+/, '');
    out[clean] = v;
  }
  return out;
}

let realtimeBotModel = null;
let realtimeBotModel9 = null;
let cardBotModel = null;

function loadOptionalJsonModel(filename, label, envVarName = 'GO_BOT_MODEL_PATH') {
  const candidates = [
    process.env[envVarName],
    path.join(__dirname, filename),
    path.join(__dirname, 'models', filename),
  ].filter(Boolean);

  for (const p of candidates) {
    try {
      if (!fs.existsSync(p)) continue;
      const parsed = JSON.parse(fs.readFileSync(p, 'utf8'));
      const rawW = parsed && (parsed.weights || parsed.state_dict);
      const weights = normalizeWeightsDict(rawW);
      if (parsed && weights) {
        parsed.weights = weights;
        console.log(`${label} 読み込み完了: ${p}`);
        return parsed;
      }
    } catch (e) {
      console.warn(`${label} 読込失敗 (${p}): ${e.message}`);
    }
  }
  console.log(`${filename} 未配置または形式不一致のため先読みエンジンで動作します`);
  return null;
}

realtimeBotModel = loadOptionalJsonModel('realtime_go_bot_lite.json', '軽量リアルタイム囲碁AIモデル(19路)');
realtimeBotModel9 =
  loadOptionalJsonModel('realtime_go_bot_9.json', '軽量リアルタイム囲碁AIモデル(9路)', 'GO_BOT_9_MODEL_PATH') ||
  loadOptionalJsonModel('realtime_go_bot_lite_9.json', '軽量リアルタイム囲碁AIモデル(9路)', 'GO_BOT_9_MODEL_PATH');
cardBotModel = loadOptionalJsonModel('card_go_bot_lite.json', '軽量カード囲碁AIモデル');

function conv2dRelu(input, weight, bias) {
  const outC = weight.length;
  const inC = weight[0].length;
  const H = input[0].length;
  const W = input[0][0].length;
  const out = Array.from({ length: outC }, () =>
    Array.from({ length: H }, () => new Float32Array(W))
  );

  for (let oc = 0; oc < outC; oc++) {
    const b = bias ? bias[oc] : 0;
    const wOc = weight[oc];
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        let sum = b;
        for (let ic = 0; ic < inC; ic++) {
          const wIc = wOc[ic];
          const inIc = input[ic];
          for (let ky = -1; ky <= 1; ky++) {
            const iy = y + ky;
            if (iy < 0 || iy >= H) continue;
            const wRow = wIc[ky + 1];
            const inRow = inIc[iy];
            for (let kx = -1; kx <= 1; kx++) {
              const ix = x + kx;
              if (ix < 0 || ix >= W) continue;
              sum += inRow[ix] * wRow[kx + 1];
            }
          }
        }
        out[oc][y][x] = sum > 0 ? sum : 0;
      }
    }
  }
  return out;
}

function getRealtimeModelForSize(size) {
  if (size === 9 && realtimeBotModel9 && realtimeBotModel9.weights) {
    return realtimeBotModel9;
  }
  if (realtimeBotModel && realtimeBotModel.weights) {
    if (!realtimeBotModel.board_size || realtimeBotModel.board_size === size) {
      return realtimeBotModel;
    }
  }
  return null;
}

function runRealtimeBotInference(room, botColor) {
  const size = normalizeBoardSize(room.boardSize, SIZE);
  const model = getRealtimeModelForSize(size);
  if (!model || !model.weights) return null;

  const w = model.weights;
  if (!w['conv1.weight'] || !w['conv2.weight'] || !w['move_conv.weight']) {
    return null;
  }

  const expectedInCh = Number(model.in_ch) || w['conv1.weight'][0].length;
  const opp = botColor === 1 ? 2 : 1;
  const makePlane = (val) => Array.from({ length: size }, () => new Float32Array(size).fill(val));
  const myStones = makePlane(0);
  const oppStones = makePlane(0);
  const empty = makePlane(0);

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const cell = room.board[y][x];
      if (cell === botColor) myStones[y][x] = 1;
      else if (cell === opp) oppStones[y][x] = 1;
      else empty[y][x] = 1;
    }
  }

  const myStamina = room.teams[botColor].stamina / MAX_STAMINA;
  const oppStamina = room.teams[opp].stamina / MAX_STAMINA;
  const myGenki = room.teams[botColor].isGenki ? 1.0 : 0.0;
  const oppGenki = room.teams[opp].isGenki ? 1.0 : 0.0;

  const planes = [
    myStones,
    oppStones,
    empty,
    makePlane(myStamina),
    makePlane(oppStamina),
    makePlane(myGenki),
    makePlane(oppGenki)
  ];
  const obs = planes.slice(0, Math.min(expectedInCh, planes.length));
  if (obs.length !== w['conv1.weight'][0].length) return null;

  const h1 = conv2dRelu(obs, w['conv1.weight'], w['conv1.bias']);
  const h2 = conv2dRelu(h1, w['conv2.weight'], w['conv2.bias']);

  const C = h2.length;
  const area = size * size;
  const pooled = new Float32Array(C);
  for (let c = 0; c < C; c++) {
    let sum = 0;
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) sum += h2[c][y][x];
    }
    pooled[c] = sum / area;
  }

  const moveLogits = new Float32Array(area);
  const mW = w['move_conv.weight'][0];
  const mB = w['move_conv.bias'] ? w['move_conv.bias'][0] : 0;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      let s = mB;
      for (let c = 0; c < C; c++) s += h2[c][y][x] * mW[c][0][0];
      moveLogits[y * size + x] = s;
    }
  }

  let waitScore = 0;
  if (w['wait_fc.weight'] && w['wait_fc.bias']) {
    waitScore = w['wait_fc.bias'][0];
    for (let c = 0; c < C; c++) waitScore += pooled[c] * w['wait_fc.weight'][0][c];
  }

  return { moveLogits, waitScore };
}

function runCardBotInference(room, botColor) {
  if (!cardBotModel || !cardBotModel.weights) return null;
  const size = room.settings.boardSize;
  if (cardBotModel.board_size && cardBotModel.board_size !== size) return null;

  const w = cardBotModel.weights;
  const opp = botColor === 1 ? 2 : 1;

  const makePlane = (val) => Array.from({ length: size }, () => new Float32Array(size).fill(val));
  const myStones = makePlane(0);
  const oppStones = makePlane(0);
  const empty = makePlane(0);

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const cell = room.board[y][x];
      if (cell === botColor) myStones[y][x] = 1;
      else if (cell === opp) oppStones[y][x] = 1;
      else empty[y][x] = 1;
    }
  }

  const mySum = room.hands[botColor].reduce((a, b) => a + b, 0);
  const oppSum = room.hands[opp].reduce((a, b) => a + b, 0);

  const obs = [
    myStones,
    oppStones,
    empty,
    makePlane(mySum / 9.0),
    makePlane(oppSum / 9.0),
    makePlane(room.remainingMoves / 3.0)
  ];

  const h1 = conv2dRelu(obs, w['conv1.weight'], w['conv1.bias']);
  const h2 = conv2dRelu(h1, w['conv2.weight'], w['conv2.bias']);

  const C = h2.length;
  const area = size * size;
  const pooled = new Float32Array(C);
  for (let c = 0; c < C; c++) {
    let sum = 0;
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) sum += h2[c][y][x];
    }
    pooled[c] = sum / area;
  }

  const cardLogits = new Float32Array(3);
  for (let i = 0; i < 3; i++) {
    let s = w['card_fc.bias'][i];
    for (let c = 0; c < C; c++) s += pooled[c] * w['card_fc.weight'][i][c];
    cardLogits[i] = s;
  }

  const moveLogits = new Float32Array(area + 1);
  const mW = w['move_conv.weight'][0];
  const mB = w['move_conv.bias'][0];
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      let s = mB;
      for (let c = 0; c < C; c++) s += h2[c][y][x] * mW[c][0][0];
      moveLogits[y * size + x] = s;
    }
  }

  let passScore = w['pass_fc.bias'][0];
  for (let c = 0; c < C; c++) passScore += pooled[c] * w['pass_fc.weight'][0][c];
  moveLogits[area] = passScore;

  return { cardLogits, moveLogits };
}

const app = express();
const server = http.createServer(app);
const io = new Server(server);

app.use(express.static(path.join(__dirname, 'public')));

// Renderヘルスチェック用（既存ルートと衝突しない簡易応答）
app.get('/healthz', (req, res) => {
  res.status(200).send('ok');
});

// ===== 共通ヘルパー =====
const SIZE = 19;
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

function getGroupAndLiberties(targetBoard, startX, startY) {
  return getGroupAndLibertiesGeneric(targetBoard, SIZE, startX, startY);
}

function evaluateBoardTactical(board, boardSize, color) {
  const opp = color === 1 ? 2 : 1;
  let myStones = 0;
  let oppStones = 0;
  let myAtariPenalty = 0;
  let oppAtariBonus = 0;
  const seen = Array.from({ length: boardSize }, () => Array(boardSize).fill(false));

  for (let y = 0; y < boardSize; y++) {
    for (let x = 0; x < boardSize; x++) {
      const v = board[y][x];
      if (v === 0) continue;
      if (v === color) myStones++;
      else oppStones++;

      if (seen[y][x]) continue;
      const g = getGroupAndLibertiesGeneric(board, boardSize, x, y);
      for (const [sx, sy] of g.stones) seen[sy][sx] = true;

      if (g.liberties === 1) {
        if (v === color) myAtariPenalty += g.stones.length * 2.5;
        else oppAtariBonus += g.stones.length * 2.2;
      } else if (g.liberties === 2) {
        if (v === color) myAtariPenalty += g.stones.length * 0.45;
        else oppAtariBonus += g.stones.length * 0.4;
      }
    }
  }
  return (myStones - oppStones) * 3.0 + oppAtariBonus - myAtariPenalty;
}

function buildCandidateCoords(board, boardSize, turn, limit = 48) {
  const opp = turn === 1 ? 2 : 1;
  const scoredPts = [];
  let hasStone = false;

  for (let y = 0; y < boardSize; y++) {
    for (let x = 0; x < boardSize; x++) {
      if (board[y][x] !== 0) hasStone = true;
    }
  }
  if (!hasStone) {
    const c = Math.floor(boardSize / 2);
    return [[c, c]];
  }

  for (let y = 0; y < boardSize; y++) {
    for (let x = 0; x < boardSize; x++) {
      if (board[y][x] !== 0) continue;
      let weight = 0;
      for (let dy = -2; dy <= 2; dy++) {
        for (let dx = -2; dx <= 2; dx++) {
          const nx = x + dx, ny = y + dy;
          if (nx < 0 || nx >= boardSize || ny < 0 || ny >= boardSize) continue;
          const v = board[ny][nx];
          if (v === opp) weight += (Math.abs(dx) + Math.abs(dy) <= 1 ? 4 : 2);
          else if (v === turn) weight += (Math.abs(dx) + Math.abs(dy) <= 1 ? 2 : 1);
        }
      }
      if (weight > 0) scoredPts.push([weight, x, y]);
    }
  }

  scoredPts.sort((a, b) => b[0] - a[0]);
  return scoredPts.slice(0, limit).map(([, x, y]) => [x, y]);
}

function simulateBoardMove(board, boardSize, x, y, color, recentBoards = null) {
  if (board[y][x] !== 0) return null;
  const opp = color === 1 ? 2 : 1;
  const nextBoard = board.map(r => [...r]);
  nextBoard[y][x] = color;
  let capturedCount = 0;

  for (const [dx, dy] of DIRS) {
    const nx = x + dx, ny = y + dy;
    if (nx < 0 || nx >= boardSize || ny < 0 || ny >= boardSize) continue;
    if (nextBoard[ny][nx] === opp) {
      const group = getGroupAndLibertiesGeneric(nextBoard, boardSize, nx, ny);
      if (group.liberties === 0) {
        for (const [sx, sy] of group.stones) {
          nextBoard[sy][sx] = 0;
          capturedCount++;
        }
      }
    }
  }

  const myGroup = getGroupAndLibertiesGeneric(nextBoard, boardSize, x, y);
  if (myGroup.liberties === 0) return null;

  const nextBoardStr = JSON.stringify(nextBoard);
  if (recentBoards && recentBoards.includes(nextBoardStr)) return null;

  return { nextBoard, capturedCount, myLibs: myGroup.liberties };
}

// ===== 1. リアルタイム囲碁 =====
const MAX_STAMINA = 10;
const NORMAL_INTERVAL = 5000;
const GENKI_INTERVAL = 4000;
const GENKI_THRESHOLD = 6000;

const rooms = {};

function createRoomState(boardSize = SIZE) {
  const size = normalizeBoardSize(boardSize, SIZE);
  const now = Date.now();
  return {
    boardSize: size,
    board: Array.from({ length: size }, () => Array(size).fill(0)),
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
    lastTick: now,
    botThinkAcc: 0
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
    boardSize: room.boardSize || SIZE,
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

function stepRealtimeBotAction(roomId) {
  const room = rooms[roomId];
  if (!room) return;

  const botColor = room.teams[1].members.has(REALTIME_BOT_ID)
    ? 1
    : room.teams[2].members.has(REALTIME_BOT_ID)
      ? 2
      : 0;
  if (botColor === 0) return;

  if (room.teams[1].members.size === 0 || room.teams[2].members.size === 0) return;

  const team = room.teams[botColor];
  if (team.stamina < 1) return;

  const size = normalizeBoardSize(room.boardSize, SIZE);
  const pred = runRealtimeBotInference(room, botColor);
  const opponent = botColor === 1 ? 2 : 1;
  const stRatio = Math.max(0, Math.min(1, team.stamina / MAX_STAMINA));
  const center = (size - 1) / 2;

  let candCoords = buildCandidateCoords(room.board, size, botColor, size === 9 ? 64 : 48);
  if (candCoords.length === 0) {
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        if (room.board[y][x] === 0) candCoords.push([x, y]);
      }
    }
  }
  const legalMoves = [];

  for (const [x, y] of candCoords) {
    const sim = simulateBoardMove(room.board, size, x, y, botColor, room.recentBoards);
    if (!sim) continue;

    let score = evaluateBoardTactical(sim.nextBoard, size, botColor) + sim.capturedCount * 6.5;
    if (sim.myLibs === 1 && sim.capturedCount === 0) score -= 5.0;
    score += (stRatio - 0.5) * 1.4;

    const replies = buildCandidateCoords(sim.nextBoard, size, opponent, 10);
    let bestOpp = -Infinity;
    for (const [rx, ry] of replies) {
      const rSim = simulateBoardMove(sim.nextBoard, size, rx, ry, opponent, [JSON.stringify(room.board)]);
      if (!rSim) continue;
      const rScore = evaluateBoardTactical(rSim.nextBoard, size, opponent) + rSim.capturedCount * 6.5;
      if (rScore > bestOpp) bestOpp = rScore;
    }
    if (bestOpp > -Infinity) score -= bestOpp * 0.75;

    const dist2 = (x - center) ** 2 + (y - center) ** 2;
    score -= dist2 * 0.03;

    if (pred) {
      const idx = y * size + x;
      score += pred.moveLogits[idx] * 0.15;
    }

    legalMoves.push({ x, y, score, nextBoard: sim.nextBoard, capturedCount: sim.capturedCount });
  }

  if (legalMoves.length === 0) return;
  legalMoves.sort((a, b) => b.score - a.score);
  const chosen = legalMoves[0];

  if (
    team.stamina <= 1 &&
    chosen.capturedCount === 0 &&
    chosen.score < -3.0 &&
    !team.isGenki
  ) {
    return;
  }

  const actorName = room.users[REALTIME_BOT_ID]?.name || '🤖 CPUボット';
  team.stamina -= 1;
  team.lastPlayTime = Date.now();
  team.isGenki = false;

  room.recentBoards.push(JSON.stringify(room.board));
  if (room.recentBoards.length > 2) room.recentBoards.shift();

  room.board = chosen.nextBoard;
  room.captures[botColor] += chosen.capturedCount;
  room.lastMoves[botColor] = { x: chosen.x, y: chosen.y };
  room.lastActors[botColor] = actorName;

  io.to(roomId).emit('boardUpdated', {
    boardSize: size,
    board: room.board,
    captures: room.captures,
    lastMoves: room.lastMoves,
    lastActors: room.lastActors,
    teams: serializeTeams(room.teams),
    capturedCount: chosen.capturedCount,
    lastMoveInfo: { color: botColor, name: actorName, x: chosen.x, y: chosen.y }
  });
}

// ===== 2. 普通の囲碁 =====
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
  const oneColorMode = Boolean(settings.oneColorMode);

  const board = Array.from({ length: size }, () => Array(size).fill(0));
  if (handicap > 0) {
    for (const [hx, hy] of getHandicapCoords(size, handicap)) board[hy][hx] = 1;
  }

  return {
    settings: { size, handicap, komi, ruleSet, byoyomiSec, oneColorMode },
    oneColorLocked: false,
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
    studyBoards: {
      1: Array.from({ length: size }, () => Array(size).fill(0)),
      2: Array.from({ length: size }, () => Array(size).fill(0))
    },
    studyMoves: { 1: [], 2: [] },
    aiAnalysis: null,
    aiWorkerName: null,
    aiWorkerId: null,
    users: {},
    seats: { 1: null, 2: null },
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

  let blackTerritory = 0, whiteTerritory = 0;
  let blackStonesOnBoard = 0, whiteStonesOnBoard = 0;
  let deadWhiteCount = 0, deadBlackCount = 0;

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
        if (borders.size === 1) owner = borders.has(1) ? 1 : 2;
        for (const [rx, ry] of region) territoryMap[ry][rx] = owner;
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
    blackTotal, whiteTotal, blackTerritory, whiteTerritory,
    blackPrisoners, whitePrisoners, deadWhiteCount, deadBlackCount,
    blackStonesOnBoard, whiteStonesOnBoard, komi, ruleSet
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
    oneColorLocked: room.oneColorLocked,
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
    studyBoards: room.studyBoards,
    studyMoves: room.studyMoves,
    aiAnalysis: room.aiAnalysis,
    aiWorkerName: room.aiWorkerName,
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
  if (extraEvent) io.to(`std_${roomId}`).emit(extraEvent, extraPayload);
}

function removeStdUser(room, socketId) {
  if (room.seats[1] === socketId) room.seats[1] = null;
  if (room.seats[2] === socketId) room.seats[2] = null;
  room.spectators.delete(socketId);
}

// ===== 3. ターン制カード囲碁 =====
const cardRooms = {};
const NEXT_CARD_MAP = { 1: 3, 2: 2, 3: 1 };
const SKILL_POOL = ['destroy', 'agehama', 'move', 'shield', 'swap'];

function drawRandomSkills(count = 2) {
  const arr = [];
  for (let i = 0; i < count; i++) arr.push(SKILL_POOL[Math.floor(Math.random() * SKILL_POOL.length)]);
  return arr;
}

function createCardRoom(settings = {}) {
  const boardSize = [9, 13, 19].includes(Number(settings.boardSize)) ? Number(settings.boardSize) : 19;
  const byoyomiSec = [0, 10, 15, 20, 30, 60].includes(Number(settings.byoyomiSec)) ? Number(settings.byoyomiSec) : 30;
  const byoyomiLives = [1, 2, 3, 5].includes(Number(settings.byoyomiLives)) ? Number(settings.byoyomiLives) : 3;
  const noSkillCards = Boolean(settings.noSkillCards);

  return {
    settings: { boardSize, byoyomiSec, byoyomiLives, noSkillCards },
    board: Array.from({ length: boardSize }, () => Array(boardSize).fill(0)),
    captures: { 1: 0, 2: 0 },
    recentBoards: [],
    lastMoves: { 1: null, 2: null },
    turnMoves: [],
    shieldedStones: [],
    hands: { 1: [1, 2, 3], 2: [1, 2, 3] },
    skillHands: { 1: drawRandomSkills(2), 2: drawRandomSkills(2) },
    skillUsedThisTurn: false,
    currentTurn: 1,
    selectedCardIndex: null,
    remainingMoves: 0,
    consecutivePasses: 0,
    gameOver: false,
    resultData: null,
    playerTimers: {
      1: { timeLeft: byoyomiSec, lives: byoyomiLives },
      2: { timeLeft: byoyomiSec, lives: byoyomiLives }
    },
    lastTick: Date.now(),
    botThinkAcc: 0,
    users: {},
    seats: { 1: null, 2: null },
    spectators: new Set()
  };
}

function serializeCardRoom(room) {
  const blackUser = room.seats[1] ? room.users[room.seats[1]] : null;
  const whiteUser = room.seats[2] ? room.users[room.seats[2]] : null;
  const spectatorMembers = [];
  for (const sid of room.spectators) {
    if (room.users[sid]) spectatorMembers.push({ id: sid, name: room.users[sid].name });
  }
  return {
    settings: room.settings,
    board: room.board,
    captures: room.captures,
    lastMoves: room.lastMoves,
    turnMoves: room.turnMoves,
    shieldedStones: room.shieldedStones,
    hands: room.hands,
    skillHands: room.skillHands,
    skillUsedThisTurn: room.skillUsedThisTurn,
    currentTurn: room.currentTurn,
    selectedCardIndex: room.selectedCardIndex,
    remainingMoves: room.remainingMoves,
    gameOver: room.gameOver,
    resultData: room.resultData,
    playerTimers: room.playerTimers,
    players: {
      1: blackUser ? { id: room.seats[1], name: blackUser.name } : null,
      2: whiteUser ? { id: room.seats[2], name: whiteUser.name } : null
    },
    spectatorCount: spectatorMembers.length,
    spectatorMembers
  };
}

function broadcastCardState(roomId, extraEvent = null, extraPayload = null) {
  const room = cardRooms[roomId];
  if (!room) return;
  io.to(`card_${roomId}`).emit('cardState', serializeCardRoom(room));
  if (extraEvent) io.to(`card_${roomId}`).emit(extraEvent, extraPayload);
}

function removeCardUser(room, socketId) {
  if (room.seats[1] === socketId) room.seats[1] = null;
  if (room.seats[2] === socketId) room.seats[2] = null;
  room.spectators.delete(socketId);
}

function endCardTurnServer(roomId, wasPass = false) {
  const room = cardRooms[roomId];
  if (!room || room.gameOver) return;

  if (wasPass) {
    room.consecutivePasses++;
    if (room.consecutivePasses >= 2) {
      room.gameOver = true;
      room.resultData = {
        title: '双方パスにより終局しました',
        reason: `アゲハマ 黒: ${room.captures[1]} / 白: ${room.captures[2]}`
      };
      broadcastCardState(roomId);
      return;
    }
  } else {
    room.consecutivePasses = 0;
  }

  const nextTurn = room.currentTurn === 1 ? 2 : 1;
  room.shieldedStones = room.shieldedStones.filter(key => {
    const [sx, sy] = key.split(',').map(Number);
    return room.board[sy] && room.board[sy][sx] !== nextTurn;
  });

  room.currentTurn = nextTurn;
  room.selectedCardIndex = null;
  room.remainingMoves = 0;
  room.turnMoves = [];
  room.skillUsedThisTurn = false;

  if (room.settings.byoyomiSec > 0) {
    room.playerTimers[room.currentTurn].timeLeft = room.settings.byoyomiSec;
  }
  room.lastTick = Date.now();
  broadcastCardState(roomId);
}

function stepCardBotAction(roomId) {
  const room = cardRooms[roomId];
  if (!room || room.gameOver) return;

  const botColor = room.seats[1] === CARD_BOT_ID ? 1 : room.seats[2] === CARD_BOT_ID ? 2 : 0;
  if (botColor === 0 || room.currentTurn !== botColor) return;

  const boardSize = room.settings.boardSize || SIZE;
  const pred = runCardBotInference(room, botColor);

  if (room.selectedCardIndex === null) {
    let bestSlot = 0;
    if (pred) {
      let maxVal = -Infinity;
      for (let i = 0; i < 3; i++) {
        if (pred.cardLogits[i] > maxVal) {
          maxVal = pred.cardLogits[i];
          bestSlot = i;
        }
      }
    } else {
      let maxCard = -1;
      for (let i = 0; i < 3; i++) {
        if (room.hands[botColor][i] > maxCard) {
          maxCard = room.hands[botColor][i];
          bestSlot = i;
        }
      }
    }

    const cardValue = room.hands[botColor][bestSlot];
    room.selectedCardIndex = bestSlot;
    room.remainingMoves = cardValue;
    room.hands[botColor][bestSlot] = NEXT_CARD_MAP[cardValue];
    broadcastCardState(roomId, 'cardSound', { type: 'beep' });
    return;
  }

  const candCoords = buildCandidateCoords(room.board, boardSize, botColor, 48);
  const legalMoves = [];

  for (const [x, y] of candCoords) {
    const sim = simulateBoardMove(room.board, boardSize, x, y, botColor, room.recentBoards);
    if (!sim) continue;

    let score = evaluateBoardTactical(sim.nextBoard, boardSize, botColor) + sim.capturedCount * 6.5;
    if (sim.myLibs === 1 && sim.capturedCount === 0) score -= 4.5;
    if (pred) score += pred.moveLogits[y * boardSize + x] * 0.25;

    legalMoves.push({ x, y, score, nextBoard: sim.nextBoard, capturedCount: sim.capturedCount });
  }

  const passIdx = boardSize * boardSize;
  const passScore = pred ? pred.moveLogits[passIdx] : -999;

  if (legalMoves.length === 0 || (pred && passScore > Math.max(...legalMoves.map(m => m.score)) + 2.0 && room.turnMoves.length === 0)) {
    io.to(`card_${roomId}`).emit('cardToast', '🤖 CPUボットがパスしました');
    endCardTurnServer(roomId, true);
    return;
  }

  legalMoves.sort((a, b) => b.score - a.score);
  const chosen = legalMoves[0];

  room.recentBoards.push(JSON.stringify(room.board));
  if (room.recentBoards.length > 2) room.recentBoards.shift();

  room.board = chosen.nextBoard;
  room.captures[botColor] += chosen.capturedCount;
  room.lastMoves[botColor] = { x: chosen.x, y: chosen.y };
  room.turnMoves.push({ x: chosen.x, y: chosen.y });
  room.remainingMoves -= 1;

  if (room.settings.byoyomiSec > 0) {
    room.playerTimers[botColor].timeLeft = room.settings.byoyomiSec;
  }
  room.lastTick = Date.now();

  io.to(`card_${roomId}`).emit('cardSound', { type: 'stone', isCapture: chosen.capturedCount > 0 });

  if (room.remainingMoves <= 0) {
    endCardTurnServer(roomId, false);
  } else {
    broadcastCardState(roomId);
  }
}

// ===== 定期タイマー更新 =====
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

    if (room.teams[1].members.has(REALTIME_BOT_ID) || room.teams[2].members.has(REALTIME_BOT_ID)) {
      room.botThinkAcc = (room.botThinkAcc || 0) + 100;
      if (room.botThinkAcc >= 800) {
        room.botThinkAcc = 0;
        stepRealtimeBotAction(roomId);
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

    if (room.phase !== 'playing' || room.settings.byoyomiSec <= 0) continue;
    if (!room.seats[1] || !room.seats[2]) continue;

    room.playerTimers[room.currentTurn] -= dt;
    if (room.playerTimers[room.currentTurn] <= 0) {
      room.playerTimers[room.currentTurn] = 0;
      const loser = room.currentTurn === 1 ? '黒' : '白';
      const winner = room.currentTurn === 1 ? '白' : '黒';
      room.phase = 'finished';
      room.oneColorLocked = false;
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

  for (const roomId in cardRooms) {
    const room = cardRooms[roomId];
    const isBotTurn = (room.seats[1] === CARD_BOT_ID && room.currentTurn === 1) ||
                      (room.seats[2] === CARD_BOT_ID && room.currentTurn === 2);
    if (!room.gameOver && isBotTurn) {
      room.botThinkAcc = (room.botThinkAcc || 0) + 100;
      if (room.botThinkAcc >= 700) {
        room.botThinkAcc = 0;
        stepCardBotAction(roomId);
      }
      continue;
    }

    const dt = (now - room.lastTick) / 1000;
    room.lastTick = now;

    if (room.gameOver || room.settings.byoyomiSec <= 0) continue;
    if (!room.seats[1] || !room.seats[2]) continue;

    const t = room.playerTimers[room.currentTurn];
    t.timeLeft -= dt;
    if (t.timeLeft <= 0) {
      t.lives -= 1;
      if (t.lives <= 0) {
        t.timeLeft = 0;
        const loser = room.currentTurn === 1 ? '黒' : '白';
        const winner = room.currentTurn === 1 ? '白' : '黒';
        room.gameOver = true;
        room.resultData = {
          title: `${winner}の勝ち！`,
          reason: `${loser}の秒読みがすべて切れました`
        };
        broadcastCardState(roomId);
      } else {
        t.timeLeft = room.settings.byoyomiSec;
        broadcastCardState(roomId, 'cardToast', `${room.currentTurn === 1 ? '黒' : '白'}の秒読み消費！残り${t.lives}回`);
      }
    } else {
      io.to(`card_${roomId}`).emit('cardTimerSync', {
        playerTimers: room.playerTimers,
        currentTurn: room.currentTurn
      });
    }
  }
}, 100);

io.on('connection', (socket) => {
  // ===== 1. リアルタイム囲碁 =====
  socket.on('joinRoom', ({ roomId, playerName, team = 'auto', boardSize = 19, mode = 'team' }) => {
    if (!roomId) return;
    socket.join(roomId);
    socket.roomId = roomId;

    const requestedSize = normalizeBoardSize(boardSize, SIZE);
    if (!rooms[roomId]) rooms[roomId] = createRoomState(requestedSize);
    const room = rooms[roomId];
    removeFromAllRoles(room, socket.id);

    const wasReady = room.teams[1].members.size > 0 && room.teams[2].members.size > 0;
    let assignedColor = 0;
    if (team === 1 || team === 2) assignedColor = team;
    else if (team === 'auto') assignedColor = room.teams[1].members.size <= room.teams[2].members.size ? 1 : 2;

    const cleanName = sanitizeName(playerName, Object.keys(room.users).length + 1);
    room.users[socket.id] = { name: cleanName, role: assignedColor };

    if (assignedColor === 1 || assignedColor === 2) room.teams[assignedColor].members.add(socket.id);
    else room.spectators.add(socket.id);

    if (mode === 'vs_bot') {
      const botTeam = assignedColor === 1 ? 2 : 1;
      room.users[REALTIME_BOT_ID] = { name: '🤖 CPUボット', role: botTeam };
      room.teams[botTeam].members.add(REALTIME_BOT_ID);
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
        boardSize: room.boardSize,
        board: room.board,
        captures: room.captures,
        lastMoves: room.lastMoves,
        lastActors: room.lastActors,
        teams: serializeTeams(room.teams)
      }
    });
    broadcastRoomStatus(roomId);
  });

  socket.on('toggleBot', () => {
    const roomId = socket.roomId;
    const room = rooms[roomId];
    if (!room) return;

    const inBlack = room.teams[1].members.has(REALTIME_BOT_ID);
    const inWhite = room.teams[2].members.has(REALTIME_BOT_ID);

    if (inBlack || inWhite) {
      room.teams[1].members.delete(REALTIME_BOT_ID);
      room.teams[2].members.delete(REALTIME_BOT_ID);
      delete room.users[REALTIME_BOT_ID];
      broadcastRoomStatus(roomId);
      io.to(roomId).emit('errorMsg', '🤖 CPUボットを解除しました');
      return;
    }

    const myColor = getSocketTeam(room, socket.id);
    const targetTeam = myColor === 1 ? 2 : myColor === 2 ? 1 : (room.teams[1].members.size <= room.teams[2].members.size ? 1 : 2);

    const wasReady = room.teams[1].members.size > 0 && room.teams[2].members.size > 0;
    room.users[REALTIME_BOT_ID] = { name: '🤖 CPUボット', role: targetTeam };
    room.teams[targetTeam].members.add(REALTIME_BOT_ID);

    const isReadyNow = room.teams[1].members.size > 0 && room.teams[2].members.size > 0;
    if (!wasReady && isReadyNow) {
      const now = Date.now();
      room.lastTick = now;
      room.teams[1].lastPlayTime = now;
      room.teams[2].lastPlayTime = now;
    }

    broadcastRoomStatus(roomId);
    io.to(roomId).emit('errorMsg', `🤖 ${targetTeam === 1 ? '黒' : '白'}チームにCPUボットを追加しました`);
  });

  socket.on('updateName', (newName) => {
    const roomId = socket.roomId;
    const room = rooms[roomId];
    if (!room || !room.users[socket.id]) return;
    room.users[socket.id].name = sanitizeName(newName, Object.keys(room.users).length);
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

    if (targetColor === 1 || targetColor === 2) room.teams[targetColor].members.add(socket.id);
    else room.spectators.add(socket.id);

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
        boardSize: room.boardSize,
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
    const size = normalizeBoardSize(room.boardSize, SIZE);
    if (x < 0 || x >= size || y < 0 || y >= size || room.board[y][x] !== 0) return;

    const team = room.teams[color];
    if (team.stamina < 1) {
      socket.emit('errorMsg', 'チームのスタミナが足りません！');
      return;
    }

    const sim = simulateBoardMove(room.board, size, x, y, color, room.recentBoards);
    if (!sim) {
      socket.emit('errorMsg', '着手できない場所です（自殺手またはコウ）');
      return;
    }

    const actorName = room.users[socket.id]?.name || 'プレイヤー';
    team.stamina -= 1;
    team.lastPlayTime = Date.now();
    team.isGenki = false;

    room.recentBoards.push(JSON.stringify(room.board));
    if (room.recentBoards.length > 2) room.recentBoards.shift();

    room.board = sim.nextBoard;
    room.captures[color] += sim.capturedCount;
    room.lastMoves[color] = { x, y };
    room.lastActors[color] = actorName;

    io.to(roomId).emit('boardUpdated', {
      boardSize: size,
      board: room.board,
      captures: room.captures,
      lastMoves: room.lastMoves,
      lastActors: room.lastActors,
      teams: serializeTeams(room.teams),
      capturedCount: sim.capturedCount,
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
    const size = normalizeBoardSize(room.boardSize, SIZE);
    const t1Members = room.teams[1].members;
    const t2Members = room.teams[2].members;
    const currentSpectators = room.spectators;
    const currentUsers = room.users;

    rooms[roomId] = createRoomState(size);
    rooms[roomId].teams[1].members = t1Members;
    rooms[roomId].teams[2].members = t2Members;
    rooms[roomId].spectators = currentSpectators;
    rooms[roomId].users = currentUsers;

    io.to(roomId).emit('boardUpdated', {
      boardSize: size,
      board: rooms[roomId].board,
      captures: rooms[roomId].captures,
      lastMoves: rooms[roomId].lastMoves,
      lastActors: rooms[roomId].lastActors,
      teams: serializeTeams(rooms[roomId].teams),
      capturedCount: 0,
      lastMoveInfo: null
    });
  });

  // ===== 2. 普通の囲碁 =====
  socket.on('stdJoinRoom', ({ roomId, playerName, preferredRole = 'auto', settings = {} }) => {
    if (!roomId) return;
    socket.join(`std_${roomId}`);
    socket.stdRoomId = roomId;
    if (!standardRooms[roomId]) standardRooms[roomId] = createStandardRoom(settings);
    const room = standardRooms[roomId];
    removeStdUser(room, socket.id);

    const cleanName = sanitizeName(playerName, Object.keys(room.users).length + 1);
    let assignedRole = 0;
    if (preferredRole === 1 && !room.seats[1]) { room.seats[1] = socket.id; assignedRole = 1; }
    else if (preferredRole === 2 && !room.seats[2]) { room.seats[2] = socket.id; assignedRole = 2; }
    else if (preferredRole === 'auto') {
      if (!room.seats[1]) { room.seats[1] = socket.id; assignedRole = 1; }
      else if (!room.seats[2]) { room.seats[2] = socket.id; assignedRole = 2; }
      else { room.spectators.add(socket.id); assignedRole = 0; }
    } else { room.spectators.add(socket.id); assignedRole = 0; }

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
    removeStdUser(room, socket.id);
    if (targetRole === 1) room.seats[1] = socket.id;
    else if (targetRole === 2) room.seats[2] = socket.id;
    else room.spectators.add(socket.id);
    if (room.users[socket.id]) room.users[socket.id].role = targetRole;
    room.lastTick = Date.now();
    socket.emit('stdAssigned', { role: targetRole, myName: room.users[socket.id]?.name || 'プレイヤー' });
    broadcastStdState(roomId);
  });

  socket.on('stdToggleOneColor', (enabled) => {
    const roomId = socket.stdRoomId;
    const room = standardRooms[roomId];
    if (!room) return;
    const myColor = room.seats[1] === socket.id ? 1 : room.seats[2] === socket.id ? 2 : 0;
    if (myColor === 0) { socket.emit('stdError', '観戦者は一色碁設定を変更できません'); return; }
    if (room.oneColorLocked && room.phase !== 'finished') {
      socket.emit('stdError', '対局開始後は一局終わるまで一色碁の設定を変更できません');
      return;
    }
    room.settings.oneColorMode = Boolean(enabled);
    broadcastStdState(roomId, 'stdToast', `一色碁モードを${room.settings.oneColorMode ? 'ON' : 'OFF'}にしました`);
  });

  socket.on('stdPlayMove', ({ x, y }) => {
    const roomId = socket.stdRoomId;
    const room = standardRooms[roomId];
    if (!room || room.phase !== 'playing') return;
    const myColor = room.seats[1] === socket.id ? 1 : room.seats[2] === socket.id ? 2 : 0;
    if (myColor === 0 || myColor !== room.currentTurn) { socket.emit('stdError', 'あなたの手番ではありません'); return; }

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
          for (const [sx, sy] of group.stones) { nextBoard[sy][sx] = 0; capturedCount++; }
        }
      }
    }

    if (getGroupAndLibertiesGeneric(nextBoard, size, x, y).liberties === 0) {
      socket.emit('stdError', '自殺手のため打てません');
      return;
    }
    if (room.recentBoards.includes(JSON.stringify(nextBoard))) {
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
    room.oneColorLocked = true;
    room.currentTurn = opponent;
    if (room.settings.byoyomiSec > 0) room.playerTimers[room.currentTurn] = room.settings.byoyomiSec;
    room.lastTick = Date.now();
    broadcastStdState(roomId, 'stdSound', { type: 'stone', isCapture: capturedCount > 0 });
  });

  socket.on('stdPlayStudyMove', ({ side, x, y, color }) => {
    const roomId = socket.stdRoomId;
    const room = standardRooms[roomId];
    if (!room) return;
    const targetSide = side === 2 ? 2 : 1;
    const size = room.settings.size;
    if (x < 0 || x >= size || y < 0 || y >= size) return;
    const sBoard = room.studyBoards[targetSide];
    if (!sBoard || !sBoard[y] || sBoard[y][x] !== 0) return;
    const moves = room.studyMoves[targetSide];
    const lastMove = moves[moves.length - 1];
    const stoneColor = (color === 1 || color === 2) ? color : (lastMove ? (lastMove.color === 1 ? 2 : 1) : room.currentTurn);
    sBoard[y][x] = stoneColor;
    moves.push({ x, y, color: stoneColor });
    broadcastStdState(roomId);
  });

  socket.on('stdUndoStudyMove', (side) => {
    const roomId = socket.stdRoomId;
    const room = standardRooms[roomId];
    if (!room) return;
    const targetSide = side === 2 ? 2 : 1;
    const moves = room.studyMoves[targetSide];
    if (!moves || moves.length === 0) return;
    const popped = moves.pop();
    if (room.studyBoards[targetSide] && room.studyBoards[targetSide][popped.y]) {
      room.studyBoards[targetSide][popped.y][popped.x] = 0;
    }
    broadcastStdState(roomId);
  });

  socket.on('stdResetStudyBoard', (side) => {
    const roomId = socket.stdRoomId;
    const room = standardRooms[roomId];
    if (!room) return;
    const targetSide = side === 2 ? 2 : 1;
    room.studyBoards[targetSide] = room.board.map(row => [...row]);
    room.studyMoves[targetSide] = [];
    broadcastStdState(roomId);
  });

  socket.on('stdAiWorkerJoin', ({ roomId, workerName = 'KataGo AI' }) => {
    if (!roomId) return;
    socket.join(`std_${roomId}`);
    socket.stdAiRoomId = roomId;
    if (!standardRooms[roomId]) standardRooms[roomId] = createStandardRoom({});
    const room = standardRooms[roomId];
    room.aiWorkerId = socket.id;
    room.aiWorkerName = String(workerName || 'KataGo AI').slice(0, 24);
    broadcastStdState(roomId, 'stdToast', `AI解析ワーカー「${room.aiWorkerName}」が接続しました`);
    socket.emit('stdAiRequestAnalysis', {
      roomId, size: room.settings.size, board: room.board, komi: room.settings.komi, currentTurn: room.currentTurn
    });
  });

  socket.on('stdAiUpdate', ({ roomId, workerName, winrateBlack, scoreLeadBlack, candidates = [], visits = 0 }) => {
    const targetRoomId = roomId || socket.stdAiRoomId;
    const room = standardRooms[targetRoomId];
    if (!room) return;
    room.aiWorkerId = socket.id;
    if (workerName) room.aiWorkerName = String(workerName).slice(0, 24);
    room.aiAnalysis = {
      workerName: room.aiWorkerName || 'KataGo AI',
      winrateBlack: typeof winrateBlack === 'number' ? winrateBlack : 0.5,
      scoreLeadBlack: typeof scoreLeadBlack === 'number' ? scoreLeadBlack : 0,
      visits: Number(visits) || 0,
      candidates: Array.isArray(candidates) ? candidates.slice(0, 6) : [],
      updatedAt: Date.now()
    };
    io.to(`std_${targetRoomId}`).emit('stdAiUpdate', room.aiAnalysis);
  });

  socket.on('stdAiClear', ({ roomId }) => {
    const targetRoomId = roomId || socket.stdAiRoomId;
    const room = standardRooms[targetRoomId];
    if (!room) return;
    room.aiAnalysis = null;
    io.to(`std_${targetRoomId}`).emit('stdAiUpdate', null);
  });

  socket.on('stdBotPlayMove', ({ roomId, x, y, color = 2 }) => {
    const targetRoomId = roomId || socket.stdAiRoomId;
    const room = standardRooms[targetRoomId];
    if (!room || room.phase !== 'playing') return;
    const botColor = color === 1 ? 1 : 2;
    if (room.currentTurn !== botColor) return;
    const size = room.settings.size;
    if (x < 0 || x >= size || y < 0 || y >= size || room.board[y][x] !== 0) return;

    const nextBoard = room.board.map(r => [...r]);
    nextBoard[y][x] = botColor;
    const opponent = botColor === 1 ? 2 : 1;
    let capturedCount = 0;
    for (const [dx, dy] of DIRS) {
      const nx = x + dx, ny = y + dy;
      if (nx < 0 || nx >= size || ny < 0 || ny >= size) continue;
      if (nextBoard[ny][nx] === opponent) {
        const group = getGroupAndLibertiesGeneric(nextBoard, size, nx, ny);
        if (group.liberties === 0) {
          for (const [sx, sy] of group.stones) { nextBoard[sy][sx] = 0; capturedCount++; }
        }
      }
    }
    if (getGroupAndLibertiesGeneric(nextBoard, size, x, y).liberties === 0) return;
    if (room.recentBoards.includes(JSON.stringify(nextBoard))) return;

    room.recentBoards.push(JSON.stringify(room.board));
    if (room.recentBoards.length > 2) room.recentBoards.shift();
    room.board = nextBoard;
    room.captures[botColor] += capturedCount;
    room.lastMove = { x, y, color: botColor };
    room.consecutivePasses = 0;
    room.oneColorLocked = true;
    room.currentTurn = opponent;
    if (room.settings.byoyomiSec > 0) room.playerTimers[room.currentTurn] = room.settings.byoyomiSec;
    room.lastTick = Date.now();
    io.to(`std_${targetRoomId}`).emit('stdSound', { type: 'stone', isCapture: capturedCount > 0 });
    broadcastStdState(targetRoomId);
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
    room.oneColorLocked = true;
    if (room.consecutivePasses >= 2) {
      room.phase = 'scoring';
      autoDetectDeadStonesStd(room);
      broadcastStdState(roomId, 'stdToast', '双方パスにより終局整地モードに入りました');
      return;
    }
    room.currentTurn = myColor === 1 ? 2 : 1;
    if (room.settings.byoyomiSec > 0) room.playerTimers[room.currentTurn] = room.settings.byoyomiSec;
    room.lastTick = Date.now();
    broadcastStdState(roomId, 'stdToast', `${myColor === 1 ? '黒' : '白'}がパスしました`);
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
    if (room.settings.byoyomiSec > 0) room.playerTimers[room.currentTurn] = room.settings.byoyomiSec;
    room.lastTick = Date.now();
    broadcastStdState(roomId, 'stdToast', '1手戻しました');
  });

  socket.on('stdEnterScoring', () => {
    const roomId = socket.stdRoomId;
    const room = standardRooms[roomId];
    if (!room || room.phase !== 'playing') return;
    if ((room.seats[1] === socket.id ? 1 : room.seats[2] === socket.id ? 2 : 0) === 0) return;
    room.phase = 'scoring';
    autoDetectDeadStonesStd(room);
    broadcastStdState(roomId, 'stdToast', '終局整地モードに入りました');
  });

  socket.on('stdToggleDeadStone', ({ x, y }) => {
    const roomId = socket.stdRoomId;
    const room = standardRooms[roomId];
    if (!room || room.phase !== 'scoring') return;
    if ((room.seats[1] === socket.id ? 1 : room.seats[2] === socket.id ? 2 : 0) === 0) return;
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
    if ((room.seats[1] === socket.id ? 1 : room.seats[2] === socket.id ? 2 : 0) === 0) return;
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
    if ((room.seats[1] === socket.id ? 1 : room.seats[2] === socket.id ? 2 : 0) === 0) return;
    const res = computeTerritoryAndScoreStd(room);
    room.phase = 'finished';
    room.oneColorLocked = false;
    const diff = Math.abs(res.blackTotal - res.whiteTotal);
    let title = '終局結果：持碁（引き分け）';
    if (res.blackTotal > res.whiteTotal) title = `終局結果：黒の ${diff}目 勝ち！`;
    else if (res.whiteTotal > res.blackTotal) title = `終局結果：白の ${diff}目 勝ち！`;
    room.resultData = {
      title,
      reason: `黒合計: ${res.blackTotal}目  /  白合計: ${res.whiteTotal}目（コミ ${res.komi}目）\nルール: ${res.ruleSet === 'japanese' ? '日本ルール（地＋アゲハマ）' : '中国ルール（地＋盤上石）'}`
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
    room.oneColorLocked = false;
    room.resultData = { title: `${winner}の中押し勝ち！`, reason: `${loser}が投了しました。` };
    broadcastStdState(roomId);
  });

  socket.on('stdNewGame', (newSettings) => {
    const roomId = socket.stdRoomId;
    const room = standardRooms[roomId];
    if (!room) return;
    if ((room.seats[1] === socket.id ? 1 : room.seats[2] === socket.id ? 2 : 0) === 0) {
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

  // ===== 3. ターン制カード囲碁 =====
  socket.on('cardJoinRoom', ({ roomId, playerName, preferredRole = 'auto', settings = {} }) => {
    if (!roomId) return;
    socket.join(`card_${roomId}`);
    socket.cardRoomId = roomId;
    if (!cardRooms[roomId]) cardRooms[roomId] = createCardRoom(settings);
    const room = cardRooms[roomId];
    removeCardUser(room, socket.id);

    const cleanName = sanitizeName(playerName, Object.keys(room.users).length + 1);
    let assignedRole = 0;
    if (preferredRole === 1 && !room.seats[1]) { room.seats[1] = socket.id; assignedRole = 1; }
    else if (preferredRole === 2 && !room.seats[2]) { room.seats[2] = socket.id; assignedRole = 2; }
    else if (preferredRole === 'auto') {
      if (!room.seats[1]) { room.seats[1] = socket.id; assignedRole = 1; }
      else if (!room.seats[2]) { room.seats[2] = socket.id; assignedRole = 2; }
      else { room.spectators.add(socket.id); assignedRole = 0; }
    } else { room.spectators.add(socket.id); assignedRole = 0; }

    room.users[socket.id] = { name: cleanName, role: assignedRole };
    room.lastTick = Date.now();
    socket.emit('cardAssigned', { role: assignedRole, myName: cleanName });
    broadcastCardState(roomId);
  });

  socket.on('cardToggleBot', () => {
    const roomId = socket.cardRoomId;
    const room = cardRooms[roomId];
    if (!room) return;

    if (room.seats[1] === CARD_BOT_ID || room.seats[2] === CARD_BOT_ID) {
      if (room.seats[1] === CARD_BOT_ID) room.seats[1] = null;
      if (room.seats[2] === CARD_BOT_ID) room.seats[2] = null;
      delete room.users[CARD_BOT_ID];
      broadcastCardState(roomId, 'cardToast', '🤖 CPUボットを解除しました');
      return;
    }

    let botSeat = 0;
    if (!room.seats[2]) botSeat = 2;
    else if (!room.seats[1]) botSeat = 1;
    else {
      socket.emit('cardError', '空いている席がありません');
      return;
    }

    room.seats[botSeat] = CARD_BOT_ID;
    room.users[CARD_BOT_ID] = { name: '🤖 CPUボット', role: botSeat };
    room.lastTick = Date.now();
    broadcastCardState(roomId, 'cardToast', `🤖 ${botSeat === 1 ? '黒' : '白'}番にCPUボットを追加しました`);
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
    removeCardUser(room, socket.id);
    if (targetRole === 1) room.seats[1] = socket.id;
    else if (targetRole === 2) room.seats[2] = socket.id;
    else room.spectators.add(socket.id);
    if (room.users[socket.id]) room.users[socket.id].role = targetRole;
    room.lastTick = Date.now();
    socket.emit('cardAssigned', { role: targetRole, myName: room.users[socket.id]?.name || 'プレイヤー' });
    broadcastCardState(roomId);
  });

  socket.on('cardSelectNumber', (slotIndex) => {
    const roomId = socket.cardRoomId;
    const room = cardRooms[roomId];
    if (!room || room.gameOver) return;
    const myColor = room.seats[1] === socket.id ? 1 : room.seats[2] === socket.id ? 2 : 0;
    if (myColor === 0 || myColor !== room.currentTurn) { socket.emit('cardError', 'あなたの手番ではありません'); return; }
    if (room.selectedCardIndex !== null || ![0, 1, 2].includes(slotIndex)) return;
    const cardValue = room.hands[myColor][slotIndex];
    room.selectedCardIndex = slotIndex;
    room.remainingMoves = cardValue;
    room.hands[myColor][slotIndex] = NEXT_CARD_MAP[cardValue];
    broadcastCardState(roomId, 'cardSound', { type: 'beep' });
  });

  socket.on('cardPlayMove', ({ x, y }) => {
    const roomId = socket.cardRoomId;
    const room = cardRooms[roomId];
    if (!room || room.gameOver) return;
    const myColor = room.seats[1] === socket.id ? 1 : room.seats[2] === socket.id ? 2 : 0;
    if (myColor === 0 || myColor !== room.currentTurn) { socket.emit('cardError', 'あなたの手番ではありません'); return; }
    if (room.selectedCardIndex === null || room.remainingMoves <= 0) { socket.emit('cardError', '先に手数カード（1・2・3）を選んでください'); return; }
    const boardSize = room.settings.boardSize || SIZE;
    if (x < 0 || x >= boardSize || y < 0 || y >= boardSize || room.board[y][x] !== 0) return;

    const nextBoard = room.board.map(r => [...r]);
    nextBoard[y][x] = myColor;
    const opponent = myColor === 1 ? 2 : 1;
    let capturedCount = 0;
    for (const [dx, dy] of DIRS) {
      const nx = x + dx, ny = y + dy;
      if (nx < 0 || nx >= boardSize || ny < 0 || ny >= boardSize) continue;
      if (nextBoard[ny][nx] === opponent) {
        const group = getGroupAndLibertiesGeneric(nextBoard, boardSize, nx, ny);
        if (group.liberties === 0) {
          for (const [sx, sy] of group.stones) { nextBoard[sy][sx] = 0; capturedCount++; }
        }
      }
    }
    if (getGroupAndLibertiesGeneric(nextBoard, boardSize, x, y).liberties === 0) { socket.emit('cardError', '自殺手のため打てません'); return; }
    if (room.recentBoards.includes(JSON.stringify(nextBoard))) { socket.emit('cardError', 'コウのためすぐには取り返せません'); return; }

    room.recentBoards.push(JSON.stringify(room.board));
    if (room.recentBoards.length > 2) room.recentBoards.shift();
    room.board = nextBoard;
    room.captures[myColor] += capturedCount;
    room.lastMoves[myColor] = { x, y };
    room.turnMoves.push({ x, y });
    room.remainingMoves -= 1;
    if (room.settings.byoyomiSec > 0) room.playerTimers[myColor].timeLeft = room.settings.byoyomiSec;
    room.lastTick = Date.now();
    io.to(`card_${roomId}`).emit('cardSound', { type: 'stone', isCapture: capturedCount > 0 });
    if (room.remainingMoves <= 0) endCardTurnServer(roomId, false);
    else broadcastCardState(roomId);
  });

  socket.on('cardUseSkill', ({ skillSlot, target }) => {
    const roomId = socket.cardRoomId;
    const room = cardRooms[roomId];
    if (!room || room.gameOver) return;
    const myColor = room.seats[1] === socket.id ? 1 : room.seats[2] === socket.id ? 2 : 0;
    if (myColor === 0 || myColor !== room.currentTurn) { socket.emit('cardError', 'あなたの手番ではありません'); return; }
    if (room.selectedCardIndex === null || room.remainingMoves <= 0) { socket.emit('cardError', '先に手数カード（1・2・3）を選んで残り手数を確保してください'); return; }
    if (room.settings?.noSkillCards) { socket.emit('cardError', 'スキルカードなし設定のため使用できません'); return; }
    if (room.skillUsedThisTurn) { socket.emit('cardError', 'スキルカードは1ターンに1回まで使用できます'); return; }

    const skillId = room.skillHands[myColor][skillSlot];
    if (!skillId) return;
    const boardSize = room.settings.boardSize || SIZE;
    const opponent = myColor === 1 ? 2 : 1;
    let skillLog = '';

    if (skillId === 'destroy') {
      const { x, y } = target || {};
      if (x === undefined || y === undefined || x < 0 || x >= boardSize || y < 0 || y >= boardSize) return;
      if (room.board[y][x] !== opponent) { socket.emit('cardError', '相手の石を選んでください'); return; }
      if (room.shieldedStones.includes(`${x},${y}`)) { socket.emit('cardError', 'その石は守護されており破壊できません！'); return; }
      room.board[y][x] = 0;
      skillLog = '💥【石破壊】相手の石を1つ破壊しました！';
    } else if (skillId === 'agehama') {
      const { x, y } = target || {};
      if (x === undefined || y === undefined || x < 0 || x >= boardSize || y < 0 || y >= boardSize) return;
      if (room.captures[myColor] < 1) { socket.emit('cardError', 'アゲハマが1個以上必要です'); return; }
      if (room.board[y][x] !== 0) { socket.emit('cardError', '空点を選んでください'); return; }
      const nextBoard = room.board.map(r => [...r]);
      nextBoard[y][x] = opponent;
      let capturedOwnCount = 0;
      for (const [dx, dy] of DIRS) {
        const nx = x + dx, ny = y + dy;
        if (nx < 0 || nx >= boardSize || ny < 0 || ny >= boardSize) continue;
        if (nextBoard[ny][nx] === myColor) {
          const group = getGroupAndLibertiesGeneric(nextBoard, boardSize, nx, ny);
          if (group.liberties === 0) {
            for (const [sx, sy] of group.stones) { nextBoard[sy][sx] = 0; capturedOwnCount++; }
          }
        }
      }
      if (capturedOwnCount === 0 && getGroupAndLibertiesGeneric(nextBoard, boardSize, x, y).liberties === 0) {
        socket.emit('cardError', '呼吸点がないためそこには打てません');
        return;
      }
      room.captures[myColor] -= 1;
      if (capturedOwnCount > 0) room.captures[opponent] = (room.captures[opponent] || 0) + capturedOwnCount;
      room.board = nextBoard;
      room.lastMoves[opponent] = { x, y };
      room.turnMoves.push({ x, y });
      skillLog = '♻️【アゲハマ打ち】アゲハマを1つ消費して相手の石を1つ打ちました！';
    } else if (skillId === 'move') {
      const { from, to } = target || {};
      if (!from || !to) return;
      if (room.board[from.y]?.[from.x] !== myColor || room.board[to.y]?.[to.x] !== 0) return;
      const nextBoard = room.board.map(r => [...r]);
      nextBoard[from.y][from.x] = 0;
      nextBoard[to.y][to.x] = myColor;
      let capturedCount = 0;
      for (const [dx, dy] of DIRS) {
        const nx = to.x + dx, ny = to.y + dy;
        if (nx < 0 || nx >= boardSize || ny < 0 || ny >= boardSize) continue;
        if (nextBoard[ny][nx] === opponent) {
          const group = getGroupAndLibertiesGeneric(nextBoard, boardSize, nx, ny);
          if (group.liberties === 0) {
            for (const [sx, sy] of group.stones) { nextBoard[sy][sx] = 0; capturedCount++; }
          }
        }
      }
      if (getGroupAndLibertiesGeneric(nextBoard, boardSize, to.x, to.y).liberties === 0) {
        socket.emit('cardError', '移動先が自殺手になるため移動できません');
        return;
      }
      room.board = nextBoard;
      room.captures[myColor] += capturedCount;
      room.lastMoves[myColor] = { x: to.x, y: to.y };
      room.turnMoves.push({ x: to.x, y: to.y });
      skillLog = '🍃【石移動】自分の石を別の場所へ移動しました！';
    } else if (skillId === 'shield') {
      const { x, y } = target || {};
      if (room.board[y]?.[x] !== myColor) { socket.emit('cardError', '守護する自分の石を選んでください'); return; }
      const key = `${x},${y}`;
      if (!room.shieldedStones.includes(key)) room.shieldedStones.push(key);
      skillLog = '🛡️【守護結界】自分の石を次の相手ターンまでカード効果から守ります！';
    } else if (skillId === 'swap') {
      const { own, opp } = target || {};
      if (!own || !opp) return;
      if (room.board[own.y]?.[own.x] !== myColor || room.board[opp.y]?.[opp.x] !== opponent) return;
      if (room.shieldedStones.includes(`${opp.x},${opp.y}`)) { socket.emit('cardError', '相手の石は守護されており入れ替えられません！'); return; }
      const nextBoard = room.board.map(r => [...r]);
      nextBoard[own.y][own.x] = opponent;
      nextBoard[opp.y][opp.x] = myColor;
      if (getGroupAndLibertiesGeneric(nextBoard, boardSize, opp.x, opp.y).liberties === 0 ||
          getGroupAndLibertiesGeneric(nextBoard, boardSize, own.x, own.y).liberties === 0) {
        socket.emit('cardError', '入れ替えると呼吸点が0になる石があるため使用できません');
        return;
      }
      room.board = nextBoard;
      room.lastMoves[myColor] = { x: opp.x, y: opp.y };
      room.turnMoves.push({ x: opp.x, y: opp.y });
      skillLog = '🔄【位置交換】自分の石と相手の石の場所を入れ替えました！';
    }

    room.skillHands[myColor][skillSlot] = SKILL_POOL[Math.floor(Math.random() * SKILL_POOL.length)];
    room.skillUsedThisTurn = true;
    room.remainingMoves -= 1;
    if (room.settings.byoyomiSec > 0) room.playerTimers[myColor].timeLeft = room.settings.byoyomiSec;
    room.lastTick = Date.now();
    io.to(`card_${roomId}`).emit('cardSound', { type: 'skill' });
    io.to(`card_${roomId}`).emit('cardToast', skillLog);
    if (room.remainingMoves <= 0) endCardTurnServer(roomId, false);
    else broadcastCardState(roomId);
  });

  socket.on('cardPass', () => {
    const roomId = socket.cardRoomId;
    const room = cardRooms[roomId];
    if (!room || room.gameOver) return;
    const myColor = room.seats[1] === socket.id ? 1 : room.seats[2] === socket.id ? 2 : 0;
    if (myColor === 0 || myColor !== room.currentTurn) return;
    io.to(`card_${roomId}`).emit('cardToast', `${myColor === 1 ? '黒' : '白'}がパスしました`);
    endCardTurnServer(roomId, true);
  });

  socket.on('cardNewGame', (newSettings) => {
    const roomId = socket.cardRoomId;
    const room = cardRooms[roomId];
    if (!room) return;
    if ((room.seats[1] === socket.id ? 1 : room.seats[2] === socket.id ? 2 : 0) === 0) {
      socket.emit('cardError', '観戦者は新規対局を開始できません');
      return;
    }
    const oldSeats = { ...room.seats };
    const oldSpectators = new Set(room.spectators);
    const oldUsers = { ...room.users };
    const lockUntilGameEnd = !room.gameOver && Boolean(room.settings?.noSkillCards);
    const mergedSettings = newSettings
      ? { ...room.settings, ...newSettings, noSkillCards: lockUntilGameEnd || Boolean(newSettings.noSkillCards) }
      : { ...room.settings, noSkillCards: lockUntilGameEnd };

    cardRooms[roomId] = createCardRoom(mergedSettings);
    cardRooms[roomId].seats = oldSeats;
    cardRooms[roomId].spectators = oldSpectators;
    cardRooms[roomId].users = oldUsers;
    broadcastCardState(roomId, 'cardToast', '新しい対局を開始しました');
  });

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
      removeStdUser(stdRoom, socket.id);
      delete stdRoom.users[socket.id];
      broadcastStdState(stdRoomId);
      if (!stdRoom.seats[1] && !stdRoom.seats[2] && stdRoom.spectators.size === 0) {
        delete standardRooms[stdRoomId];
      }
    }
    const cardRoomId = socket.cardRoomId;
    const cardRoom = cardRooms[cardRoomId];
    if (cardRoom) {
      removeCardUser(cardRoom, socket.id);
      delete cardRoom.users[socket.id];
      broadcastCardState(cardRoomId);
      if (!cardRoom.seats[1] && !cardRoom.seats[2] && cardRoom.spectators.size === 0) {
        delete cardRooms[cardRoomId];
      }
    }
  });
});

const PORT = Number(process.env.PORT) || 3000;
const HOST = '0.0.0.0';
console.log(`Starting server on ${HOST}:${PORT}...`);
server.listen(PORT, HOST, () => {
  console.log(`Server running on port ${PORT}`);
});