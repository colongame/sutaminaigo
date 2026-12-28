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

const REALTIME_BOT_ID = 'BOT_REALTIME_AI';
const BOT_BLACK_ID = 'BOT_VS_BOT_BLACK';
const BOT_WHITE_ID = 'BOT_VS_BOT_WHITE';
const CARD_BOT_ID = 'BOT_CARD_AI';
const CARD_BOT_BLACK_ID = 'BOT_CARD_BLACK';
const CARD_BOT_WHITE_ID = 'BOT_CARD_WHITE';
const SUPPORTED_BOARD_SIZES = new Set([9, 13, 19]);
const SIZE = 19;
const KOMI = 0;
const DIRS = [[1, 0], [-1, 0], [0, 1], [0, -1]];
const DIAG_DIRS = [[1, 1], [1, -1], [-1, 1], [-1, -1]];
const NEXT_CARD_MAP = { 1: 3, 2: 2, 3: 1 };
const SKILL_POOL = ['destroy', 'agehama', 'move', 'shield', 'swap'];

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

function loadOptionalJsonModel(filenames, label, envVarName = 'GO_BOT_MODEL_PATH') {
  const list = Array.isArray(filenames) ? filenames : [filenames];
  const candidates = [process.env[envVarName]];
  for (const fname of list) {
    candidates.push(
      path.join(__dirname, fname),
      path.join(__dirname, 'models', fname)
    );
  }
  for (const p of candidates.filter(Boolean)) {
    try {
      if (!fs.existsSync(p)) continue;
      const parsed = JSON.parse(fs.readFileSync(p, 'utf8'));
      const weights = normalizeWeightsDict(parsed && (parsed.weights || parsed.state_dict));
      if (parsed && weights) {
        parsed.weights = weights;
        console.log(`${label} 読み込み完了: ${p}`);
        return parsed;
      }
      if (parsed && Array.isArray(parsed.W1) && Array.isArray(parsed.W2)) {
        console.log(`${label} (MLP JSON) 読み込み完了: ${p}`);
        return parsed;
      }
    } catch (e) {
      console.warn(`${label} 読込失敗 (${p}): ${e.message}`);
    }
  }
  console.log(`${list[0]} 未配置または形式不一致のため先読みエンジンで動作します`);
  return null;
}

const realtimeBotModel = loadOptionalJsonModel('realtime_go_bot_lite.json', '軽量リアルタイム囲碁AIモデル(19路)');
const realtimeBotModel9 = loadOptionalJsonModel(
  [
    'stamina_go_3eye_trained.json',
    'stamina_go_area_trained.json',
    'realtime_go_bot_9.json',
    'realtime_go_bot_lite_9.json',
    'realtime_go_bot_9_best.json',
  ],
  '軽量リアルタイム囲碁AIモデル(9路)',
  'GO_BOT_9_MODEL_PATH'
);
const cardBotModel = loadOptionalJsonModel(
  ['card_go_bot_lite.json', 'card_go_bot_lite_19.json', 'turn_card_go_9_best.json', 'turn_card_go_9.json'],
  'カード囲碁AIモデル',
  'CARD_BOT_MODEL_PATH'
);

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
  if (size === 9 && realtimeBotModel9) return realtimeBotModel9;
  if (realtimeBotModel && (!realtimeBotModel.board_size || realtimeBotModel.board_size === size)) {
    return realtimeBotModel;
  }
  return null;
}

function runMlpPolicyInference(model, room, botColor) {
  const size = normalizeBoardSize(room.boardSize, SIZE);
  const cells = size * size;
  if (!model || !Array.isArray(model.W1) || !Array.isArray(model.W2)) return null;
  const hDim = model.W1.length;
  const inDim = Array.isArray(model.W1[0]) ? model.W1[0].length : 0;
  const outDim = model.W2.length;
  if (size !== 9 || inDim < cells + 3 || outDim < cells) return null;

  const opp = botColor === 1 ? 2 : 1;
  const signTurn = botColor === 1 ? 1 : -1;
  const maxStam = Number(model.max_stamina) || 24.0;

  const x = new Float32Array(inDim);
  for (let y = 0; y < size; y++) {
    for (let xIdx = 0; xIdx < size; xIdx++) {
      const idx = y * size + xIdx;
      const c = room.board[y][xIdx];
      const signedBoard = c === 0 ? 0 : (c === 1 ? 1 : -1);
      x[idx] = signedBoard * signTurn;
    }
  }
  x[cells] = signTurn;
  x[cells + 1] = Math.min(1.5, room.teams[botColor].stamina / maxStam);
  x[cells + 2] = Math.min(1.5, room.teams[opp].stamina / maxStam);

  const h = new Float32Array(hDim);
  for (let i = 0; i < hDim; i++) {
    let s = Array.isArray(model.b1) ? (model.b1[i] || 0) : 0;
    const row = model.W1[i];
    for (let j = 0; j < Math.min(inDim, row.length); j++) s += row[j] * x[j];
    h[i] = s > 0 ? s : 0;
  }

  const logits = new Float32Array(outDim);
  for (let a = 0; a < outDim; a++) {
    let s = Array.isArray(model.b2) ? (model.b2[a] || 0) : 0;
    const row = model.W2[a];
    for (let i = 0; i < hDim; i++) s += row[i] * h[i];
    logits[a] = s;
  }
  const passLogit = outDim > cells ? logits[cells] : -999;
  return { moveLogits: logits.subarray(0, cells), waitScore: passLogit, source: 'MLP' };
}

function runRealtimeBotInference(room, botColor) {
  const size = normalizeBoardSize(room.boardSize, SIZE);
  const model = getRealtimeModelForSize(size);
  if (!model) return null;
  if (Array.isArray(model.W1) && Array.isArray(model.W2)) {
    return runMlpPolicyInference(model, room, botColor);
  }
  const w = model.weights;
  if (!w || !w['conv1.weight'] || !w['conv2.weight'] || !w['move_conv.weight']) return null;

  const expectedInCh = Number(model.in_ch) || w['conv1.weight'][0].length;
  const opp = botColor === 1 ? 2 : 1;
  const makePlane = (val) => Array.from({ length: size }, () => new Float32Array(size).fill(val));
  const myStones = makePlane(0), oppStones = makePlane(0), empty = makePlane(0);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const c = room.board[y][x];
      if (c === botColor) myStones[y][x] = 1;
      else if (c === opp) oppStones[y][x] = 1;
      else empty[y][x] = 1;
    }
  }
  const planes = [
    myStones, oppStones, empty,
    makePlane(room.teams[botColor].stamina / MAX_STAMINA),
    makePlane(room.teams[opp].stamina / MAX_STAMINA),
    makePlane(room.teams[botColor].isGenki ? 1.0 : 0.0),
    makePlane(room.teams[opp].isGenki ? 1.0 : 0.0)
  ];
  const obs = planes.slice(0, Math.min(expectedInCh, planes.length));
  if (obs.length !== w['conv1.weight'][0].length) return null;

  const h1 = conv2dRelu(obs, w['conv1.weight'], w['conv1.bias']);
  const h2 = conv2dRelu(h1, w['conv2.weight'], w['conv2.bias']);
  const C = h2.length, area = size * size;
  const pooled = new Float32Array(C);
  for (let c = 0; c < C; c++) {
    let s = 0;
    for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) s += h2[c][y][x];
    pooled[c] = s / area;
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
  return { moveLogits, waitScore, source: 'MLP' };
}

function runCardBotInference(room, botColor) {
  if (!cardBotModel || !cardBotModel.weights) return null;
  const w = cardBotModel.weights;
  if (!w['conv1.weight'] || !w['conv2.weight'] || !w['move_conv.weight']) return null;

  const size = normalizeBoardSize(room.settings.boardSize, SIZE);
  if (cardBotModel.board_size && Number(cardBotModel.board_size) !== size) return null;

  const opp = botColor === 1 ? 2 : 1;
  const expectedInCh = Number(cardBotModel.in_ch) || w['conv1.weight'][0].length;
  const makePlane = (val) => Array.from({ length: size }, () => new Float32Array(size).fill(val));
  const myStones = makePlane(0), oppStones = makePlane(0), empty = makePlane(0);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const c = room.board[y][x];
      if (c === botColor) myStones[y][x] = 1;
      else if (c === opp) oppStones[y][x] = 1;
      else empty[y][x] = 1;
    }
  }
  const myHand = room.hands[botColor] || [1, 2, 3];
  const oppHand = room.hands[opp] || [1, 2, 3];
  const planes = [
    myStones, oppStones, empty,
    makePlane(myHand.reduce((a, b) => a + b, 0) / 9.0),
    makePlane(oppHand.reduce((a, b) => a + b, 0) / 9.0),
    makePlane((room.remainingMoves || 0) / 3.0),
    makePlane(0), makePlane(0),
    makePlane(myHand.includes(1) ? 1 : 0),
    makePlane(myHand.includes(2) ? 1 : 0),
    makePlane(myHand.includes(3) ? 1 : 0)
  ];
  const obs = planes.slice(0, expectedInCh);
  if (obs.length !== w['conv1.weight'][0].length) return null;

  const h1 = conv2dRelu(obs, w['conv1.weight'], w['conv1.bias']);
  const h2 = conv2dRelu(h1, w['conv2.weight'], w['conv2.bias']);
  const C = h2.length, area = size * size;
  const pooled = new Float32Array(C);
  for (let c = 0; c < C; c++) {
    let s = 0;
    for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) s += h2[c][y][x];
    pooled[c] = s / area;
  }

  let cardLogits = null;
  if (w['card_fc.weight'] && w['card_fc.bias']) {
    cardLogits = new Float32Array(3);
    for (let i = 0; i < 3; i++) {
      let s = w['card_fc.bias'][i];
      for (let c = 0; c < C; c++) s += pooled[c] * w['card_fc.weight'][i][c];
      cardLogits[i] = s;
    }
  }

  const moveLogits = new Float32Array(area + 1);
  const mW = w['move_conv.weight'][0];
  const mB = w['move_conv.bias'] ? w['move_conv.bias'][0] : 0;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      let s = mB;
      for (let c = 0; c < C; c++) s += h2[c][y][x] * mW[c][0][0];
      moveLogits[y * size + x] = s;
    }
  }
  let passScore = -999;
  if (w['pass_fc.weight'] && w['pass_fc.bias']) {
    passScore = w['pass_fc.bias'][0];
    for (let c = 0; c < C; c++) passScore += pooled[c] * w['pass_fc.weight'][0][c];
  }
  moveLogits[area] = passScore;
  return { cardLogits, moveLogits };
}

const app = express();
const server = http.createServer(app);
const io = new Server(server);

app.use(express.static(path.join(__dirname, 'public')));
app.use(express.static(__dirname));
app.get('/healthz', (req, res) => res.status(200).send('ok'));

function sanitizeName(rawName, fallbackNum) {
  if (typeof rawName !== 'string') return `プレイヤー${fallbackNum}`;
  const trimmed = rawName.trim().slice(0, 16);
  return trimmed || `プレイヤー${fallbackNum}`;
}

function getGroupAndLibertiesGeneric(targetBoard, boardSize, startX, startY) {
  const color = targetBoard[startY][startX];
  const visited = Array.from({ length: boardSize }, () => Array(boardSize).fill(false));
  const stones = [], liberties = new Set(), queue = [[startX, startY]];
  visited[startY][startX] = true;
  while (queue.length > 0) {
    const [cx, cy] = queue.shift();
    stones.push([cx, cy]);
    for (const [dx, dy] of DIRS) {
      const nx = cx + dx, ny = cy + dy;
      if (nx < 0 || nx >= boardSize || ny < 0 || ny >= boardSize) continue;
      if (targetBoard[ny][nx] === 0) liberties.add(`${nx},${ny}`);
      else if (targetBoard[ny][nx] === color && !visited[ny][nx]) {
        visited[ny][nx] = true;
        queue.push([nx, ny]);
      }
    }
  }
  return { stones, liberties: liberties.size };
}

function classifyPointEye(board, boardSize, x, y, color) {
  for (const [dx, dy] of DIRS) {
    const nx = x + dx, ny = y + dy;
    if (nx < 0 || nx >= boardSize || ny < 0 || ny >= boardSize) continue;
    if (board[ny][nx] !== color) return 'none';
  }
  const opp = color === 1 ? 2 : 1;
  let diagEnemy = 0, diagTotal = 0;
  for (const [dx, dy] of DIAG_DIRS) {
    const nx = x + dx, ny = y + dy;
    if (nx < 0 || nx >= boardSize || ny < 0 || ny >= boardSize) continue;
    diagTotal++;
    if (board[ny][nx] === opp) diagEnemy++;
  }
  if (diagTotal === 0) return 'true';
  if (diagEnemy <= (diagTotal >= 3 ? 1 : 0)) return 'true';
  return 'false';
}

function isOwnEye(board, boardSize, x, y, color) {
  return classifyPointEye(board, boardSize, x, y, color) === 'true';
}

function countTrueEyes(board, boardSize, color) {
  let cnt = 0;
  for (let y = 0; y < boardSize; y++) {
    for (let x = 0; x < boardSize; x++) {
      if (board[y][x] === 0 && classifyPointEye(board, boardSize, x, y, color) === 'true') {
        cnt++;
      }
    }
  }
  return cnt;
}

function isFillingOwnEyeOrFalseEye(board, boardSize, x, y, color, nextBoard, eyeRegions) {
  const eyeSz = eyeRegions.get(`${x},${y}`) || 0;
  if (eyeSz >= 2 || isOwnEye(board, boardSize, x, y, color)) return true;
  const beforeEyes = countTrueEyes(board, boardSize, color);
  const afterEyes = countTrueEyes(nextBoard, boardSize, color);
  return afterEyes < beforeEyes;
}

function findEyeRegions(board, boardSize, color) {
  const visited = Array.from({ length: boardSize }, () => Array(boardSize).fill(false));
  const pointSize = new Map();
  const regions = [];

  for (let y = 0; y < boardSize; y++) {
    for (let x = 0; x < boardSize; x++) {
      if (board[y][x] !== 0 || visited[y][x]) continue;
      const queue = [[x, y]];
      const region = [];
      let surrounded = true;
      visited[y][x] = true;

      while (queue.length > 0) {
        const [cx, cy] = queue.shift();
        region.push([cx, cy]);
        for (const [dx, dy] of DIRS) {
          const nx = cx + dx, ny = cy + dy;
          if (nx < 0 || nx >= boardSize || ny < 0 || ny >= boardSize) continue;
          const v = board[ny][nx];
          if (v === 0) {
            if (!visited[ny][nx]) {
              visited[ny][nx] = true;
              queue.push([nx, ny]);
            }
          } else if (v !== color) {
            surrounded = false;
          }
        }
      }

      if (surrounded) {
        regions.push(region);
        for (const [px, py] of region) pointSize.set(`${px},${py}`, region.length);
      }
    }
  }
  return { pointSize, regions };
}

function computeTerritoryStats(board, boardSize) {
  const owner = Array.from({ length: boardSize }, () => Array(boardSize).fill(0));
  const visited = Array.from({ length: boardSize }, () => Array(boardSize).fill(false));
  const terr = { 1: 0, 2: 0 };
  for (let y = 0; y < boardSize; y++) {
    for (let x = 0; x < boardSize; x++) {
      if (board[y][x] !== 0 || visited[y][x]) continue;
      const queue = [[x, y]];
      const region = [];
      const border = new Set();
      visited[y][x] = true;
      while (queue.length > 0) {
        const [cx, cy] = queue.shift();
        region.push([cx, cy]);
        for (const [dx, dy] of DIRS) {
          const nx = cx + dx, ny = cy + dy;
          if (nx < 0 || nx >= boardSize || ny < 0 || ny >= boardSize) continue;
          const v = board[ny][nx];
          if (v === 0 && !visited[ny][nx]) {
            visited[ny][nx] = true;
            queue.push([nx, ny]);
          } else if (v !== 0) {
            border.add(v);
          }
        }
      }
      if (border.size === 1) {
        const c = [...border][0];
        terr[c] += region.length;
        for (const [rx, ry] of region) owner[ry][rx] = c;
      }
    }
  }
  return { owner, terr };
}

function evaluateLifeAndDeath(board, boardSize, color) {
  const opp = color === 1 ? 2 : 1;
  const seen = Array.from({ length: boardSize }, () => Array(boardSize).fill(false));
  const eyeCount = { 1: 0, 2: 0 };

  for (let y = 0; y < boardSize; y++) {
    for (let x = 0; x < boardSize; x++) {
      if (board[y][x] !== 0) continue;
      if (classifyPointEye(board, boardSize, x, y, 1) === 'true') eyeCount[1]++;
      if (classifyPointEye(board, boardSize, x, y, 2) === 'true') eyeCount[2]++;
    }
  }

  let score = (eyeCount[color] - eyeCount[opp]) * 18.0;

  for (let y = 0; y < boardSize; y++) {
    for (let x = 0; x < boardSize; x++) {
      const c = board[y][x];
      if (!c || seen[y][x]) continue;
      const g = getGroupAndLibertiesGeneric(board, boardSize, x, y);
      for (const [sx, sy] of g.stones) seen[sy][sx] = true;
      const sizeWeight = Math.min(8, g.stones.length);
      const sign = c === color ? 1 : -1;

      if (g.liberties === 1) score -= sign * (22.0 + sizeWeight * 8.0);
      else if (g.liberties === 2) score -= sign * (6.0 + sizeWeight * 2.5);
      else if (g.liberties >= 4) score += sign * (1.5 + sizeWeight * 0.4);
    }
  }
  return score;
}

function calcAreaScoreKomi0(board, boardSize, deadSet = new Set()) {
  let blackStones = 0, whiteStones = 0, deadBlack = 0, deadWhite = 0;
  const effectiveBoard = board.map((row, y) =>
    row.map((v, x) => {
      if (deadSet.has(`${x},${y}`)) {
        if (v === 1) deadBlack++;
        if (v === 2) deadWhite++;
        return 0;
      }
      if (v === 1) blackStones++;
      else if (v === 2) whiteStones++;
      return v;
    })
  );

  const { terr } = computeTerritoryStats(effectiveBoard, boardSize);
  const blackScore = blackStones + terr[1];
  const whiteScore = whiteStones + terr[2] + KOMI;
  const margin = blackScore - whiteScore;
  const winner = margin > 0 ? '黒勝ち' : margin < 0 ? '白勝ち' : '引き分け';
  return {
    blackStones, whiteStones, deadBlack, deadWhite,
    terrB: terr[1], terrW: terr[2], komi: KOMI, blackScore, whiteScore, margin, winner
  };
}

function buildCandidateCoords(board, boardSize, turn, limit = 64) {
  const opp = turn === 1 ? 2 : 1;
  const scoredPts = [];
  let hasStone = false;
  for (let y = 0; y < boardSize; y++) for (let x = 0; x < boardSize; x++) if (board[y][x] !== 0) hasStone = true;
  if (!hasStone) {
    const c = Math.floor(boardSize / 2);
    return boardSize === 19
      ? [[c, c], [3, 3], [boardSize - 4, boardSize - 4], [3, boardSize - 4], [boardSize - 4, 3]]
      : [[c, c], [c - 2, c - 2], [c + 2, c + 2]];
  }
  for (let y = 0; y < boardSize; y++) {
    for (let x = 0; x < boardSize; x++) {
      if (board[y][x] !== 0) continue;
      let weight = 0.1;
      for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) {
        const nx = x + dx, ny = y + dy;
        if (nx < 0 || nx >= boardSize || ny < 0 || ny >= boardSize) continue;
        const v = board[ny][nx];
        if (v === opp) weight += (Math.abs(dx) + Math.abs(dy) <= 1 ? 5 : 2.5);
        else if (v === turn) weight += (Math.abs(dx) + Math.abs(dy) <= 1 ? 2.5 : 1.2);
      }
      scoredPts.push([weight, x, y]);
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
        for (const [sx, sy] of group.stones) { nextBoard[sy][sx] = 0; capturedCount++; }
      }
    }
  }
  const myGroup = getGroupAndLibertiesGeneric(nextBoard, boardSize, x, y);
  if (myGroup.liberties === 0) return null;
  if (recentBoards && recentBoards.includes(JSON.stringify(nextBoard))) return null;
  return { nextBoard, capturedCount, myLibs: myGroup.liberties };
}

function hasAnyLegalMove(board, boardSize, color, recentBoards = null) {
  for (let y = 0; y < boardSize; y++) {
    for (let x = 0; x < boardSize; x++) {
      if (board[y][x] !== 0) continue;
      if (simulateBoardMove(board, boardSize, x, y, color, recentBoards)) return true;
    }
  }
  return false;
}

function analyzeLegalAndForbiddenMoves(board, boardSize, color, recentBoards = null) {
  let legal = 0;
  let forbidden = 0;
  for (let y = 0; y < boardSize; y++) {
    for (let x = 0; x < boardSize; x++) {
      if (board[y][x] !== 0) continue;
      if (simulateBoardMove(board, boardSize, x, y, color, recentBoards)) legal++;
      else forbidden++;
    }
  }
  return { legal, forbidden };
}

function evalOppBestCapture(board, boardSize, oppColor, limit = 24) {
  let maxCap = 0;
  const candCoords = buildCandidateCoords(board, boardSize, oppColor, limit);
  for (const [x, y] of candCoords) {
    const sim = simulateBoardMove(board, boardSize, x, y, oppColor, null);
    if (sim && sim.capturedCount > maxCap) maxCap = sim.capturedCount;
  }
  return maxCap;
}

function getMinGroupLibsForColor(board, boardSize, color) {
  const seen = Array.from({ length: boardSize }, () => Array(boardSize).fill(false));
  let minLibs = Infinity;
  for (let y = 0; y < boardSize; y++) {
    for (let x = 0; x < boardSize; x++) {
      if (board[y][x] !== color || seen[y][x]) continue;
      const g = getGroupAndLibertiesGeneric(board, boardSize, x, y);
      for (const [sx, sy] of g.stones) seen[sy][sx] = true;
      if (g.liberties < minLibs) minLibs = g.liberties;
    }
  }
  return minLibs === Infinity ? 4 : minLibs;
}

// ===== 1. リアルタイム囲碁 =====
const MAX_STAMINA = 10, NORMAL_INTERVAL = 5000, GENKI_INTERVAL = 4000, GENKI_THRESHOLD = 6000;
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
    consecutivePasses: 0,
    finished: false,
    endReason: '',
    deadKeys: [],
    score: null,
    lastModelSource: 'NONE',
    botMatch: { enabled: false, paused: false, intervalMs: 400, acc: 0, turn: 1 },
    users: {},
    teams: {
      1: { members: new Set(), stamina: 3, chargeProgress: 0, lastPlayTime: now, isGenki: false },
      2: { members: new Set(), stamina: 3, chargeProgress: 0, lastPlayTime: now, isGenki: false }
    },
    spectators: new Set(),
    lastTick: now,
    botThinkAcc: 0
  };
}

function resetRoomBoard(room, boardSize = null) {
  const size = normalizeBoardSize(boardSize || room.boardSize, SIZE);
  const now = Date.now();
  room.boardSize = size;
  room.board = Array.from({ length: size }, () => Array(size).fill(0));
  room.captures = { 1: 0, 2: 0 };
  room.recentBoards = [];
  room.lastMoves = { 1: null, 2: null };
  room.lastActors = { 1: null, 2: null };
  room.consecutivePasses = 0;
  room.finished = false;
  room.endReason = '';
  room.deadKeys = [];
  room.score = null;
  room.botMatch.acc = 0;
  room.botMatch.turn = 1;
  room.teams[1].stamina = 3;
  room.teams[1].chargeProgress = 0;
  room.teams[1].lastPlayTime = now;
  room.teams[1].isGenki = false;
  room.teams[2].stamina = 3;
  room.teams[2].chargeProgress = 0;
  room.teams[2].lastPlayTime = now;
  room.teams[2].isGenki = false;
}

function clearBotVsBotSeats(room) {
  room.teams[1].members.delete(BOT_BLACK_ID);
  room.teams[2].members.delete(BOT_WHITE_ID);
  delete room.users[BOT_BLACK_ID];
  delete room.users[BOT_WHITE_ID];
}

function activateBotVsBotMode(room, intervalMs = 400, boardSize = null) {
  const size = normalizeBoardSize(boardSize || room.boardSize, 9);
  resetRoomBoard(room, size);
  clearBotVsBotSeats(room);
  room.teams[1].members.add(BOT_BLACK_ID);
  room.teams[2].members.add(BOT_WHITE_ID);
  room.users[BOT_BLACK_ID] = { name: '🤖 AI黒', role: 1 };
  room.users[BOT_WHITE_ID] = { name: '🤖 AI白', role: 2 };
  room.botMatch.enabled = true;
  room.botMatch.paused = false;
  room.botMatch.intervalMs = Math.max(200, Math.min(2000, Number(intervalMs) || 400));
  room.botMatch.acc = 0;
  room.botMatch.turn = 1;
}

function serializeTeams(teams) {
  return {
    1: { count: teams[1].members.size, stamina: teams[1].stamina, chargeProgress: teams[1].chargeProgress, isGenki: teams[1].isGenki },
    2: { count: teams[2].members.size, stamina: teams[2].stamina, chargeProgress: teams[2].chargeProgress, isGenki: teams[2].isGenki }
  };
}
function serializeRoomSnapshot(room) {
  return {
    boardSize: room.boardSize,
    board: room.board,
    captures: room.captures,
    lastMoves: room.lastMoves,
    lastActors: room.lastActors,
    consecutivePasses: room.consecutivePasses,
    finished: room.finished,
    endReason: room.endReason,
    deadKeys: room.deadKeys || [],
    score: room.score,
    modelSource: room.lastModelSource,
    botMatch: {
      enabled: room.botMatch.enabled,
      paused: room.botMatch.paused,
      intervalMs: room.botMatch.intervalMs,
      turn: room.botMatch.turn
    },
    teams: serializeTeams(room.teams)
  };
}
function getMemberList(room, setObj) {
  return [...setObj].map(sid => room.users[sid] && { id: sid, name: room.users[sid].name }).filter(Boolean);
}
function broadcastRoomStatus(roomId) {
  const room = rooms[roomId]; if (!room) return;
  const blackMembers = getMemberList(room, room.teams[1].members);
  const whiteMembers = getMemberList(room, room.teams[2].members);
  const spectatorMembers = getMemberList(room, room.spectators);
  io.to(roomId).emit('playerStatus', {
    boardSize: room.boardSize || SIZE,
    blackCount: blackMembers.length, whiteCount: whiteMembers.length, spectatorCount: spectatorMembers.length,
    blackMembers, whiteMembers, spectatorMembers,
    modelSource: room.lastModelSource,
    botMatch: {
      enabled: room.botMatch.enabled,
      paused: room.botMatch.paused,
      intervalMs: room.botMatch.intervalMs,
      turn: room.botMatch.turn
    }
  });
}
function removeFromAllRoles(room, socketId) {
  room.teams[1].members.delete(socketId); room.teams[2].members.delete(socketId); room.spectators.delete(socketId);
}
function getSocketTeam(room, socketId) {
  return room.teams[1].members.has(socketId) ? 1 : room.teams[2].members.has(socketId) ? 2 : 0;
}

function finishRoomKomi0(roomId, reason) {
  const room = rooms[roomId]; if (!room || room.finished) return;
  room.finished = true;
  room.endReason = reason;
  room.deadKeys = [];
  room.botMatch.enabled = false;
  room.score = calcAreaScoreKomi0(room.board, room.boardSize, new Set());
  io.to(roomId).emit('gameFinished', {
    ...serializeRoomSnapshot(room),
    reason
  });
}

function finishRoomByNoMoves(roomId, loserColor) {
  const room = rooms[roomId]; if (!room || room.finished) return;
  const winnerColor = loserColor === 1 ? 2 : 1;
  const loserName = loserColor === 1 ? '黒' : '白';
  const winnerName = winnerColor === 1 ? '黒' : '白';
  room.finished = true;
  room.endReason = `${loserName}に打てる手がないため${winnerName}の勝ち`;
  room.deadKeys = [];
  room.botMatch.enabled = false;
  const baseScore = calcAreaScoreKomi0(room.board, room.boardSize, new Set());
  room.score = { ...baseScore, winner: `${winnerName}勝ち` };
  io.to(roomId).emit('gameFinished', {
    ...serializeRoomSnapshot(room),
    reason: room.endReason
  });
}

function pickGuardedMove(room, turn, pred, noiseScale = 0) {
  const size = normalizeBoardSize(room.boardSize, SIZE);
  const opp = turn === 1 ? 2 : 1;
  const center = (size - 1) / 2;
  const candCoords = buildCandidateCoords(room.board, size, turn, size === 9 ? 81 : 64);
  const baseLifeScore = evaluateLifeAndDeath(room.board, size, turn);
  const currentRisk = evalOppBestCapture(room.board, size, opp, 24);
  const baseTerrStats = computeTerritoryStats(room.board, size);
  const baseMyTerr = baseTerrStats.terr[turn];
  const baseOppTerr = baseTerrStats.terr[opp];
  const { pointSize: eyeRegions } = findEyeRegions(room.board, size, turn);

  const safeMoves = [];

  for (const [x, y] of candCoords) {
    const sim = simulateBoardMove(room.board, size, x, y, turn, room.recentBoards);
    if (!sim) continue;

    const nextTerrStats = computeTerritoryStats(sim.nextBoard, size);
    const myTerrDelta = nextTerrStats.terr[turn] - baseMyTerr;
    const oppTerrDelta = nextTerrStats.terr[opp] - baseOppTerr;
    const terrDelta = myTerrDelta - oppTerrDelta;

    const isMyTerritory = sim.capturedCount === 0 && baseTerrStats.owner[y][x] === turn;
    const ownEye = sim.capturedCount === 0 && isOwnEye(room.board, size, x, y, turn);
    const eyeRegionSize = eyeRegions.get(`${x},${y}`) || 0;
    const isMultiEyeFill = sim.capturedCount === 0 && eyeRegionSize >= 3;

    const nextLifeScore = evaluateLifeAndDeath(sim.nextBoard, size, turn);
    const lifeDelta = nextLifeScore - baseLifeScore;
    const nextRisk = evalOppBestCapture(sim.nextBoard, size, opp, 24);
    const riskIncrease = Math.max(0, nextRisk - currentRisk);
    const minMyLibs = getMinGroupLibsForColor(sim.nextBoard, size, turn);

    let score =
      lifeDelta +
      terrDelta * 6.0 +
      sim.capturedCount * 24.0 -
      ((x - center) ** 2 + (y - center) ** 2) * 0.03;

    if (myTerrDelta < 0 && sim.capturedCount === 0) score += myTerrDelta * 14.0;
    if (isMyTerritory) score -= 45.0;
    if (sim.myLibs === 1 && sim.capturedCount === 0) score -= 40.0;
    if (minMyLibs === 1 && sim.capturedCount === 0) score -= 35.0;
    if (ownEye) score -= 120.0;
    if (isMultiEyeFill) score -= 500.0;
    if (riskIncrease > 0 && sim.capturedCount < riskIncrease) {
      score -= riskIncrease * 24.0;
    }
    if (pred && pred.moveLogits) {
      score += Math.max(-2, Math.min(2, pred.moveLogits[y * size + x])) * 0.05;
    }
    if (noiseScale > 0) score += (Math.random() - 0.5) * noiseScale;

    const isSuicidal =
      isMultiEyeFill ||
      ownEye ||
      isMyTerritory ||
      (sim.capturedCount === 0 && myTerrDelta < -2) ||
      (sim.capturedCount === 0 && sim.myLibs === 1) ||
      (sim.capturedCount === 0 && nextRisk >= 2 && (nextRisk - sim.capturedCount) >= 2);

    if (!isSuicidal) {
      safeMoves.push({
        x, y, score, lifeDelta, myTerrDelta, oppTerrDelta, terrDelta,
        isMyTerritory, ownEye, isMultiEyeFill, riskIncrease, minMyLibs,
        nextBoard: sim.nextBoard, capturedCount: sim.capturedCount
      });
    }
  }

  if (!safeMoves.length) return null;
  safeMoves.sort((a, b) => b.score - a.score);
  return safeMoves[0];
}

function shouldSkipMoveForTerritoryAndStamina(chosen, team, occupiedCount) {
  if (!chosen) return true;
  if (chosen.capturedCount > 0) return false;
  if (occupiedCount < 4) return false;
  if (chosen.isMultiEyeFill || chosen.ownEye || chosen.isMyTerritory || chosen.myTerrDelta < 0) return true;
  if (chosen.lifeDelta <= 0 && chosen.terrDelta <= 0) return true;
  if (team.stamina < 5 && chosen.terrDelta < 2 && chosen.lifeDelta < 6) return true;
  return false;
}

function stepRealtimeBotAction(roomId) {
  const room = rooms[roomId]; if (!room || room.finished || room.botMatch.enabled) return;
  const botColor = room.teams[1].members.has(REALTIME_BOT_ID) ? 1 : room.teams[2].members.has(REALTIME_BOT_ID) ? 2 : 0;
  if (!botColor || !room.teams[1].members.size || !room.teams[2].members.size) return;

  if (!hasAnyLegalMove(room.board, room.boardSize, botColor, room.recentBoards)) {
    finishRoomByNoMoves(roomId, botColor);
    return;
  }

  const team = room.teams[botColor];
  if (team.stamina < 1) return;

  const pred = runRealtimeBotInference(room, botColor);
  room.lastModelSource = pred ? 'MLP' : 'HEURISTIC';
  const chosen = pickGuardedMove(room, botColor, pred, 0);
  if (!chosen) return;

  const occupiedCount = room.board.flat().filter(Boolean).length;
  if (shouldSkipMoveForTerritoryAndStamina(chosen, team, occupiedCount)) return;

  const actorName = room.users[REALTIME_BOT_ID]?.name || '🤖 CPUボット';
  room.consecutivePasses = 0;
  team.stamina -= 1; team.lastPlayTime = Date.now(); team.isGenki = false;
  room.recentBoards.push(JSON.stringify(room.board)); if (room.recentBoards.length > 2) room.recentBoards.shift();
  room.board = chosen.nextBoard; room.captures[botColor] += chosen.capturedCount;
  room.lastMoves[botColor] = { x: chosen.x, y: chosen.y }; room.lastActors[botColor] = actorName;
  io.to(roomId).emit('boardUpdated', {
    ...serializeRoomSnapshot(room),
    capturedCount: chosen.capturedCount,
    lastMoveInfo: { color: botColor, name: actorName, x: chosen.x, y: chosen.y, modelSource: room.lastModelSource }
  });
}

function stepBotVsBotAction(roomId) {
  const room = rooms[roomId];
  if (!room || room.finished || !room.botMatch.enabled || room.botMatch.paused) return;

  const turn = room.botMatch.turn === 2 ? 2 : 1;
  const opp = turn === 1 ? 2 : 1;
  const team = room.teams[turn];
  const pred = runRealtimeBotInference(room, turn);
  const modelSource = pred ? 'MLP' : 'HEURISTIC';
  room.lastModelSource = modelSource;

  const actorName = turn === 1 ? '🤖 AI黒' : '🤖 AI白';

  if (!hasAnyLegalMove(room.board, room.boardSize, turn, room.recentBoards)) {
    finishRoomByNoMoves(roomId, turn);
    return;
  }

  if (team.stamina < 1) {
    room.lastActors[turn] = `${actorName}(貯め 0)`;
    room.botMatch.turn = opp;
    return;
  }

  const chosen = pickGuardedMove(room, turn, pred, 0.0);
  const occupiedCount = room.board.flat().filter(Boolean).length;
  const bothStaminaFull =
    room.teams[1].stamina >= MAX_STAMINA &&
    room.teams[2].stamina >= MAX_STAMINA;

  if (!chosen || shouldSkipMoveForTerritoryAndStamina(chosen, team, occupiedCount)) {
    if (bothStaminaFull) {
      room.consecutivePasses += 1;
      room.lastActors[turn] = `${actorName}(満タンパス)`;
      if (room.consecutivePasses >= 2) {
        finishRoomKomi0(roomId, '双方スタミナ10でパス（コミ0）');
        return;
      }
      room.botMatch.turn = opp;
      io.to(roomId).emit('boardUpdated', {
        ...serializeRoomSnapshot(room),
        capturedCount: 0,
        lastMoveInfo: { color: turn, name: actorName, isPass: true, modelSource }
      });
      return;
    }

    room.lastActors[turn] = `${actorName}(貯め ${team.stamina}/地維持)`;
    room.botMatch.turn = opp;
    return;
  }

  room.consecutivePasses = 0;
  team.stamina = Math.max(0, team.stamina - 1);
  team.lastPlayTime = Date.now();
  team.isGenki = false;
  room.recentBoards.push(JSON.stringify(room.board));
  if (room.recentBoards.length > 2) room.recentBoards.shift();
  room.board = chosen.nextBoard;
  room.captures[turn] += chosen.capturedCount;
  room.lastMoves[turn] = { x: chosen.x, y: chosen.y };
  room.lastActors[turn] = chosen.capturedCount > 0 ? `${actorName}(捕獲!)` : actorName;
  room.botMatch.turn = opp;

  io.to(roomId).emit('boardUpdated', {
    ...serializeRoomSnapshot(room),
    capturedCount: chosen.capturedCount,
    lastMoveInfo: { color: turn, name: actorName, x: chosen.x, y: chosen.y, isPass: false, modelSource }
  });
}

// ===== 2. カード123碁 =====
const cardRooms = {};

function drawRandomSkills(count = 2) {
  return Array.from({ length: count }, () => SKILL_POOL[Math.floor(Math.random() * SKILL_POOL.length)]);
}

function createCardRoom(settings = {}) {
  const boardSize = [9, 13, 19].includes(Number(settings.boardSize)) ? Number(settings.boardSize) : 19;
  const byoyomiSec = [0, 10, 15, 20, 30, 60].includes(Number(settings.byoyomiSec)) ? Number(settings.byoyomiSec) : 30;
  const byoyomiLives = [1, 2, 3, 5].includes(Number(settings.byoyomiLives)) ? Number(settings.byoyomiLives) : 3;
  return {
    settings: { boardSize, byoyomiSec, byoyomiLives, noSkillCards: Boolean(settings.noSkillCards) },
    board: Array.from({ length: boardSize }, () => Array(boardSize).fill(0)),
    captures: { 1: 0, 2: 0 }, recentBoards: [], lastMoves: { 1: null, 2: null }, turnMoves: [], shieldedStones: [],
    hands: { 1: [1, 2, 3], 2: [1, 2, 3] }, skillHands: { 1: drawRandomSkills(2), 2: drawRandomSkills(2) },
    skillUsedThisTurn: false, currentTurn: 1, selectedCardIndex: null, remainingMoves: 0,
    consecutivePasses: 0, gameOver: false, resultData: null,
    playerTimers: { 1: { timeLeft: byoyomiSec, lives: byoyomiLives }, 2: { timeLeft: byoyomiSec, lives: byoyomiLives } },
    lastTick: Date.now(), botThinkAcc: 0, users: {}, seats: { 1: null, 2: null }, spectators: new Set()
  };
}

function isCardBotId(id) {
  return id === CARD_BOT_ID || id === CARD_BOT_BLACK_ID || id === CARD_BOT_WHITE_ID;
}

function clearCardBotSeats(room) {
  for (const seat of [1, 2]) {
    if (isCardBotId(room.seats[seat])) room.seats[seat] = null;
  }
  delete room.users[CARD_BOT_ID];
  delete room.users[CARD_BOT_BLACK_ID];
  delete room.users[CARD_BOT_WHITE_ID];
}

function activateCardBotVsBot(room, boardSize = 19) {
  const size = [9, 13, 19].includes(Number(boardSize)) ? Number(boardSize) : 19;
  const fresh = createCardRoom({ ...room.settings, boardSize: size });
  room.settings = fresh.settings;
  room.board = fresh.board;
  room.captures = fresh.captures;
  room.recentBoards = [];
  room.lastMoves = fresh.lastMoves;
  room.turnMoves = [];
  room.shieldedStones = [];
  room.hands = fresh.hands;
  room.skillHands = fresh.skillHands;
  room.skillUsedThisTurn = false;
  room.currentTurn = 1;
  room.selectedCardIndex = null;
  room.remainingMoves = 0;
  room.consecutivePasses = 0;
  room.gameOver = false;
  room.resultData = null;
  room.botThinkAcc = 0;

  clearCardBotSeats(room);
  room.seats[1] = CARD_BOT_BLACK_ID;
  room.seats[2] = CARD_BOT_WHITE_ID;
  room.users[CARD_BOT_BLACK_ID] = { name: '🤖 カードAI黒', role: 1 };
  room.users[CARD_BOT_WHITE_ID] = { name: '🤖 カードAI白', role: 2 };
}

function serializeCardRoom(room) {
  const p1 = room.seats[1] ? room.users[room.seats[1]] : null;
  const p2 = room.seats[2] ? room.users[room.seats[2]] : null;
  const spectatorMembers = [...room.spectators].map(sid => room.users[sid] && { id: sid, name: room.users[sid].name }).filter(Boolean);
  return {
    settings: room.settings, board: room.board, captures: room.captures, lastMoves: room.lastMoves,
    turnMoves: room.turnMoves, shieldedStones: room.shieldedStones, hands: room.hands, skillHands: room.skillHands,
    skillUsedThisTurn: room.skillUsedThisTurn, currentTurn: room.currentTurn, selectedCardIndex: room.selectedCardIndex,
    remainingMoves: room.remainingMoves, gameOver: room.gameOver, resultData: room.resultData, playerTimers: room.playerTimers,
    players: { 1: p1 && { id: room.seats[1], name: p1.name }, 2: p2 && { id: room.seats[2], name: p2.name } },
    spectatorCount: spectatorMembers.length, spectatorMembers
  };
}

function broadcastCardState(roomId, extraEvent = null, extraPayload = null) {
  const room = cardRooms[roomId]; if (!room) return;
  io.to(`card_${roomId}`).emit('cardState', serializeCardRoom(room));
  if (extraEvent) io.to(`card_${roomId}`).emit(extraEvent, extraPayload);
}

function endCardTurnServer(roomId, wasPass = false) {
  const room = cardRooms[roomId]; if (!room || room.gameOver) return;
  if (wasPass && ++room.consecutivePasses >= 2) {
    room.gameOver = true;
    const winnerText =
      room.captures[1] > room.captures[2] ? '黒の勝ち' :
      room.captures[2] > room.captures[1] ? '白の勝ち' : '引き分け';
    room.resultData = {
      title: `双方パスにより終局しました（${winnerText}）`,
      reason: `アゲハマ 黒: ${room.captures[1]} / 白: ${room.captures[2]}`
    };
    broadcastCardState(roomId);
    return;
  }
  if (!wasPass) room.consecutivePasses = 0;
  const nextTurn = room.currentTurn === 1 ? 2 : 1;
  room.shieldedStones = room.shieldedStones.filter(k => {
    const [sx, sy] = k.split(',').map(Number);
    return room.board[sy] && room.board[sy][sx] !== nextTurn;
  });
  room.currentTurn = nextTurn; room.selectedCardIndex = null; room.remainingMoves = 0;
  room.turnMoves = []; room.skillUsedThisTurn = false;
  if (room.settings.byoyomiSec > 0) room.playerTimers[nextTurn].timeLeft = room.settings.byoyomiSec;
  room.lastTick = Date.now();
  broadcastCardState(roomId);
}

function stepCardBotAction(roomId) {
  const room = cardRooms[roomId]; if (!room || room.gameOver) return;
  const botColor = isCardBotId(room.seats[1]) && room.currentTurn === 1 ? 1 : isCardBotId(room.seats[2]) && room.currentTurn === 2 ? 2 : 0;
  if (!botColor || room.currentTurn !== botColor) return;

  if (room.selectedCardIndex !== null && room.remainingMoves <= 0) {
    endCardTurnServer(roomId, false);
    return;
  }

  const boardSize = normalizeBoardSize(room.settings.boardSize, SIZE);
  const oppColor = botColor === 1 ? 2 : 1;
  const pred = runCardBotInference(room, botColor);
  const candCoords = buildCandidateCoords(room.board, boardSize, botColor, boardSize === 19 ? 64 : 48);

  const baseOppStats = analyzeLegalAndForbiddenMoves(room.board, boardSize, oppColor, room.recentBoards);
  const { pointSize: eyeRegions } = findEyeRegions(room.board, boardSize, botColor);

  const evaluated = candCoords
    .map(([x, y]) => {
      const sim = simulateBoardMove(room.board, boardSize, x, y, botColor, room.recentBoards);
      if (!sim) return null;

      const nextOppStats = analyzeLegalAndForbiddenMoves(sim.nextBoard, boardSize, oppColor, room.recentBoards);
      const legalShrink = Math.max(0, baseOppStats.legal - nextOppStats.legal);
      const forbiddenDelta = nextOppStats.forbidden - baseOppStats.forbidden;
      const isEyeFill =
        sim.capturedCount === 0 &&
        isFillingOwnEyeOrFalseEye(room.board, boardSize, x, y, botColor, sim.nextBoard, eyeRegions);

      const modelScore = pred && pred.moveLogits ? pred.moveLogits[y * boardSize + x] : 0;

      let score = modelScore * 2.0;
      if (nextOppStats.legal === 0) score += 2000.0;
      score += sim.capturedCount * 35.0;
      score += forbiddenDelta * 25.0;
      score += legalShrink * 12.0;
      score += evaluateLifeAndDeath(sim.nextBoard, boardSize, botColor) * 0.5;

      if (sim.myLibs === 1 && sim.capturedCount === 0) score -= 80.0;
      if (isEyeFill) score -= 10000.0;

      return {
        x, y, score, isEyeFill,
        nextBoard: sim.nextBoard,
        capturedCount: sim.capturedCount,
        nextOppLegal: nextOppStats.legal
      };
    })
    .filter(Boolean)
    .sort((a, b) => b.score - a.score);

  if (!evaluated.length) {
    endCardTurnServer(roomId, true);
    return;
  }

  if (room.selectedCardIndex === null) {
    let bestSlot = 0;
    let bestSlotScore = -Infinity;
    const baseLife = evaluateLifeAndDeath(room.board, boardSize, botColor);
    const baseTerr = computeTerritoryStats(room.board, boardSize).terr;
    const baseVal = baseLife + (baseTerr[botColor] - baseTerr[oppColor]) * 6.0;

    const simStates = [{
      board: room.board.map(r => [...r]),
      recent: [...room.recentBoards],
      oppLegal: baseOppStats.legal,
      oppForbidden: baseOppStats.forbidden,
      captured: 0,
      wastedMoves: 0
    }];

    for (let step = 1; step <= 3; step++) {
      const prev = simStates[step - 1];
      if (prev.oppLegal === 0) {
        simStates.push({ ...prev, wastedMoves: prev.wastedMoves + 1 });
        continue;
      }
      const cands = buildCandidateCoords(prev.board, boardSize, botColor, boardSize === 19 ? 48 : 36);
      const prevEyes = findEyeRegions(prev.board, boardSize, botColor).pointSize;
      let bestMove = null;
      let bestScore = -Infinity;

      for (const [cx, cy] of cands) {
        const s = simulateBoardMove(prev.board, boardSize, cx, cy, botColor, prev.recent);
        if (!s) continue;
        const nextStats = analyzeLegalAndForbiddenMoves(s.nextBoard, boardSize, oppColor, prev.recent);
        const shrink = Math.max(0, prev.oppLegal - nextStats.legal);
        const fDelta = nextStats.forbidden - prev.oppForbidden;
        const eyeFill =
          s.capturedCount === 0 &&
          isFillingOwnEyeOrFalseEye(prev.board, boardSize, cx, cy, botColor, s.nextBoard, prevEyes);
        const isWaste = eyeFill || (s.capturedCount === 0 && shrink === 0 && fDelta <= 0);

        let sc =
          (nextStats.legal === 0 ? 2000.0 : 0) +
          shrink * 25.0 +
          fDelta * 30.0 +
          s.capturedCount * 30.0 +
          evaluateLifeAndDeath(s.nextBoard, boardSize, botColor) * 0.5;
        if (eyeFill) sc -= 10000.0;
        else if (isWaste) sc -= 80.0;
        if (s.myLibs === 1 && s.capturedCount === 0) sc -= 35.0;

        if (sc > bestScore) {
          bestScore = sc;
          bestMove = { s, nextStats, isWaste };
        }
      }

      if (!bestMove) {
        simStates.push({ ...prev, wastedMoves: prev.wastedMoves + 1 });
        continue;
      }
      const nextRecent = [...prev.recent, JSON.stringify(prev.board)];
      if (nextRecent.length > 2) nextRecent.shift();

      simStates.push({
        board: bestMove.s.nextBoard,
        recent: nextRecent,
        oppLegal: bestMove.nextStats.legal,
        oppForbidden: bestMove.nextStats.forbidden,
        captured: prev.captured + bestMove.s.capturedCount,
        wastedMoves: prev.wastedMoves + (bestMove.isWaste ? 1 : 0)
      });
    }

    for (let idx = 0; idx < 3; idx++) {
      const val = room.hands[botColor][idx];
      const st = simStates[val] || simStates[simStates.length - 1];
      const afterLife = evaluateLifeAndDeath(st.board, boardSize, botColor);
      const afterTerr = computeTerritoryStats(st.board, boardSize).terr;
      const rawGain =
        (afterLife + (afterTerr[botColor] - afterTerr[oppColor]) * 6.0) - baseVal +
        st.captured * 30.0 +
        (st.oppForbidden - baseOppStats.forbidden) * 30.0 +
        Math.max(0, baseOppStats.legal - st.oppLegal) * 20.0 +
        (st.oppLegal === 0 ? 2000.0 : 0);

      const efficiency = rawGain / val;
      const wastePenalty = st.wastedMoves * 140.0;
      const overpayPenalty = (val === 3 && simStates[1].oppLegal === 0) ? 300.0 : 0;
      let sc = efficiency * 0.6 + rawGain * 0.4 - wastePenalty - overpayPenalty;
      if (pred && pred.cardLogits) sc += pred.cardLogits[idx] * 2.0;
      if (sc > bestSlotScore) {
        bestSlotScore = sc;
        bestSlot = idx;
      }
    }

    const cardVal = room.hands[botColor][bestSlot];
    room.selectedCardIndex = bestSlot;
    room.remainingMoves = cardVal;
    room.hands[botColor][bestSlot] = NEXT_CARD_MAP[cardVal];
    broadcastCardState(roomId, 'cardSound', { type: 'beep' });
    return;
  }

  const nonEyeMoves = evaluated.filter(m => !m.isEyeFill);
  const urgentMoves = evaluated.filter(m => m.nextOppLegal === 0 || m.capturedCount > 0);
  const chosen = (nonEyeMoves.length ? nonEyeMoves : (urgentMoves.length ? urgentMoves : evaluated))[0];

  room.recentBoards.push(JSON.stringify(room.board)); if (room.recentBoards.length > 2) room.recentBoards.shift();
  room.board = chosen.nextBoard; room.captures[botColor] += chosen.capturedCount;
  room.lastMoves[botColor] = { x: chosen.x, y: chosen.y }; room.turnMoves.push({ x: chosen.x, y: chosen.y });
  room.remainingMoves -= 1;
  if (room.settings.byoyomiSec > 0) room.playerTimers[botColor].timeLeft = room.settings.byoyomiSec;
  room.lastTick = Date.now();
  io.to(`card_${roomId}`).emit('cardSound', { type: 'stone', isCapture: chosen.capturedCount > 0 });
  if (room.remainingMoves <= 0) endCardTurnServer(roomId, false);
  else broadcastCardState(roomId);
}

setInterval(() => {
  const now = Date.now();
  for (const roomId in rooms) {
    const room = rooms[roomId]; const dt = now - room.lastTick; room.lastTick = now;

    if (room.botMatch && room.botMatch.enabled && !room.finished) {
      if (!room.botMatch.paused) {
        const regenMs = Math.max(700, (room.botMatch.intervalMs || 400) * 3);
        for (const tId of [1, 2]) {
          const t = room.teams[tId];
          t.isGenki = (now - t.lastPlayTime) >= GENKI_THRESHOLD;
          if (t.stamina < MAX_STAMINA) {
            t.chargeProgress += dt;
            while (t.chargeProgress >= regenMs && t.stamina < MAX_STAMINA) {
              t.stamina++;
              t.chargeProgress -= regenMs;
            }
            if (t.stamina >= MAX_STAMINA) t.chargeProgress = 0;
          } else {
            t.chargeProgress = 0;
          }
        }
        room.botMatch.acc = (room.botMatch.acc || 0) + dt;
        const interval = Math.max(200, Number(room.botMatch.intervalMs) || 400);
        if (room.botMatch.acc >= interval) {
          room.botMatch.acc = 0;
          stepBotVsBotAction(roomId);
        }
      }
      io.to(roomId).emit('syncState', {
        teams: serializeTeams(room.teams),
        captures: room.captures,
        consecutivePasses: room.consecutivePasses,
        finished: room.finished,
        modelSource: room.lastModelSource,
        botMatch: {
          enabled: room.botMatch.enabled,
          paused: room.botMatch.paused,
          intervalMs: room.botMatch.intervalMs,
          turn: room.botMatch.turn
        }
      });
      continue;
    }

    if (!room.teams[1].members.size || !room.teams[2].members.size) continue;
    for (const tId of [1, 2]) {
      const t = room.teams[tId]; t.isGenki = (now - t.lastPlayTime) >= GENKI_THRESHOLD;
      if (t.stamina < MAX_STAMINA) {
        const interval = t.isGenki ? GENKI_INTERVAL : NORMAL_INTERVAL;
        t.chargeProgress += dt;
        while (t.chargeProgress >= interval && t.stamina < MAX_STAMINA) { t.stamina++; t.chargeProgress -= interval; }
        if (t.stamina >= MAX_STAMINA) t.chargeProgress = 0;
      } else t.chargeProgress = 0;
    }
    if (!room.finished && (room.teams[1].members.has(REALTIME_BOT_ID) || room.teams[2].members.has(REALTIME_BOT_ID))) {
      room.botThinkAcc = (room.botThinkAcc || 0) + dt;
      if (room.botThinkAcc >= 800) { room.botThinkAcc = 0; stepRealtimeBotAction(roomId); }
    }
    io.to(roomId).emit('syncState', {
      teams: serializeTeams(room.teams),
      captures: room.captures,
      consecutivePasses: room.consecutivePasses,
      finished: room.finished,
      modelSource: room.lastModelSource
    });
  }

  for (const roomId in cardRooms) {
    const room = cardRooms[roomId];
    const bothBots = isCardBotId(room.seats[1]) && isCardBotId(room.seats[2]);
    const isBotTurn =
      (isCardBotId(room.seats[1]) && room.currentTurn === 1) ||
      (isCardBotId(room.seats[2]) && room.currentTurn === 2);
    if (!room.gameOver && isBotTurn) {
      room.botThinkAcc = (room.botThinkAcc || 0) + 100;
      const thinkMs = bothBots ? 350 : 700;
      if (room.botThinkAcc >= thinkMs) { room.botThinkAcc = 0; stepCardBotAction(roomId); }
      continue;
    }
    const dt = (now - room.lastTick) / 1000; room.lastTick = now;
    if (room.gameOver || room.settings.byoyomiSec <= 0 || !room.seats[1] || !room.seats[2]) continue;
    const t = room.playerTimers[room.currentTurn]; t.timeLeft -= dt;
    if (t.timeLeft <= 0) {
      if (--t.lives <= 0) {
        t.timeLeft = 0; room.gameOver = true;
        room.resultData = { title: `${room.currentTurn === 1 ? '白' : '黒'}の勝ち！`, reason: `${room.currentTurn === 1 ? '黒' : '白'}の秒読みがすべて切れました` };
        broadcastCardState(roomId);
      } else {
        t.timeLeft = room.settings.byoyomiSec;
        broadcastCardState(roomId, 'cardToast', `${room.currentTurn === 1 ? '黒' : '白'}の秒読み消費！残り${t.lives}回`);
      }
    } else {
      io.to(`card_${roomId}`).emit('cardTimerSync', { playerTimers: room.playerTimers, currentTurn: room.currentTurn });
    }
  }
}, 100);

io.on('connection', (socket) => {
  socket.on('joinRoom', ({ roomId, playerName, team = 'auto', boardSize = 19, mode = 'team' }) => {
    if (!roomId) return;
    socket.join(roomId); socket.roomId = roomId;
    if (!rooms[roomId]) rooms[roomId] = createRoomState(mode === 'bot_vs_bot' ? normalizeBoardSize(boardSize, 9) : boardSize);
    const room = rooms[roomId]; removeFromAllRoles(room, socket.id);
    const cleanName = sanitizeName(playerName, Object.keys(room.users).length + 1);
    room.users[socket.id] = { name: cleanName, role: 0 };

    let assignedColor = 0;
    if (mode === 'bot_vs_bot') {
      room.spectators.add(socket.id);
      activateBotVsBotMode(room, 400, normalizeBoardSize(boardSize, 9));
    } else {
      assignedColor = team === 0 ? 0 : (team === 1 || team === 2) ? team : (room.teams[1].members.size <= room.teams[2].members.size ? 1 : 2);
      room.users[socket.id].role = assignedColor;
      if (assignedColor === 0) room.spectators.add(socket.id);
      else room.teams[assignedColor].members.add(socket.id);
      if (mode === 'vs_bot' && assignedColor !== 0) {
        const botTeam = assignedColor === 1 ? 2 : 1;
        room.users[REALTIME_BOT_ID] = { name: '🤖 CPUボット', role: botTeam };
        room.teams[botTeam].members.add(REALTIME_BOT_ID);
      }
    }
    socket.emit('assigned', { color: assignedColor, myName: cleanName, room: serializeRoomSnapshot(room) });
    broadcastRoomStatus(roomId);
  });

  socket.on('updateName', (rawName) => {
    const room = rooms[socket.roomId]; if (!room || !room.users[socket.id]) return;
    room.users[socket.id].name = sanitizeName(rawName, 1);
    broadcastRoomStatus(socket.roomId);
  });

  socket.on('switchRole', (targetRole) => {
    const room = rooms[socket.roomId]; if (!room || !room.users[socket.id]) return;
    const role = targetRole === 1 || targetRole === 2 ? targetRole : 0;
    removeFromAllRoles(room, socket.id);
    room.users[socket.id].role = role;
    if (role === 0) room.spectators.add(socket.id);
    else {
      room.botMatch.enabled = false;
      clearBotVsBotSeats(room);
      room.teams[role].members.add(socket.id);
    }
    socket.emit('assigned', { color: role, myName: room.users[socket.id].name, room: serializeRoomSnapshot(room) });
    broadcastRoomStatus(socket.roomId);
  });

  socket.on('toggleBot', () => {
    const room = rooms[socket.roomId]; if (!room) return;
    if (room.teams[1].members.has(REALTIME_BOT_ID) || room.teams[2].members.has(REALTIME_BOT_ID)) {
      room.teams[1].members.delete(REALTIME_BOT_ID); room.teams[2].members.delete(REALTIME_BOT_ID); delete room.users[REALTIME_BOT_ID];
    } else {
      const targetTeam = getSocketTeam(room, socket.id) === 1 ? 2 : 1;
      room.users[REALTIME_BOT_ID] = { name: '🤖 CPUボット', role: targetTeam };
      room.teams[targetTeam].members.add(REALTIME_BOT_ID);
    }
    broadcastRoomStatus(socket.roomId);
  });

  socket.on('playMove', ({ x, y }) => {
    const room = rooms[socket.roomId]; if (!room || room.finished || room.botMatch.enabled) return;
    const color = getSocketTeam(room, socket.id); if (!color || room.teams[color].stamina < 1) return;
    const sim = simulateBoardMove(room.board, room.boardSize, x, y, color, room.recentBoards); if (!sim) return;
    const actorName = room.users[socket.id]?.name || 'プレイヤー';
    room.consecutivePasses = 0;
    room.teams[color].stamina -= 1; room.teams[color].lastPlayTime = Date.now(); room.teams[color].isGenki = false;
    room.recentBoards.push(JSON.stringify(room.board)); if (room.recentBoards.length > 2) room.recentBoards.shift();
    room.board = sim.nextBoard; room.captures[color] += sim.capturedCount;
    room.lastMoves[color] = { x, y }; room.lastActors[color] = actorName;
    io.to(socket.roomId).emit('boardUpdated', {
      ...serializeRoomSnapshot(room),
      capturedCount: sim.capturedCount,
      lastMoveInfo: { color, name: actorName, x, y, isPass: false, modelSource: room.lastModelSource }
    });
    const opp = color === 1 ? 2 : 1;
    if (!hasAnyLegalMove(room.board, room.boardSize, opp, room.recentBoards)) {
      finishRoomByNoMoves(socket.roomId, opp);
    }
  });

  socket.on('passMove', () => {
    const room = rooms[socket.roomId]; if (!room || room.finished || room.botMatch.enabled) return;
    const color = getSocketTeam(room, socket.id); if (!color) return;
    const actorName = room.users[socket.id]?.name || 'プレイヤー';
    room.consecutivePasses += 1;
    room.lastActors[color] = `${actorName}(パス)`;
    if (room.consecutivePasses >= 2) {
      finishRoomKomi0(socket.roomId, '双方パス（コミ0）');
      return;
    }
    io.to(socket.roomId).emit('boardUpdated', {
      ...serializeRoomSnapshot(room),
      capturedCount: 0,
      lastMoveInfo: { color, name: actorName, isPass: true, modelSource: room.lastModelSource }
    });
  });

  socket.on('recalcDeadStones', ({ deadKeys = [] } = {}) => {
    const room = rooms[socket.roomId];
    if (!room || !room.finished) return;
    const valid = new Set();
    for (const key of Array.isArray(deadKeys) ? deadKeys : []) {
      const parts = String(key).split(',');
      const x = Number(parts[0]), y = Number(parts[1]);
      if (Number.isInteger(x) && Number.isInteger(y) && y >= 0 && y < room.boardSize && x >= 0 && x < room.boardSize && room.board[y][x] !== 0) {
        valid.add(`${x},${y}`);
      }
    }
    room.deadKeys = [...valid];
    room.score = calcAreaScoreKomi0(room.board, room.boardSize, valid);
    io.to(socket.roomId).emit('deadStonesUpdated', {
      deadKeys: room.deadKeys,
      score: room.score
    });
  });

  socket.on('startBotVsBot', ({ intervalMs = 400, boardSize = null } = {}) => {
    const room = rooms[socket.roomId]; if (!room) return;
    activateBotVsBotMode(room, intervalMs, boardSize || room.boardSize);
    io.to(socket.roomId).emit('boardUpdated', {
      ...serializeRoomSnapshot(room),
      capturedCount: 0,
      lastMoveInfo: { color: 1, name: `AI同士対局（${room.boardSize}路盤）を開始`, isPass: false, modelSource: room.lastModelSource }
    });
    broadcastRoomStatus(socket.roomId);
  });

  socket.on('setBotMatchPaused', ({ paused } = {}) => {
    const room = rooms[socket.roomId]; if (!room || !room.botMatch.enabled) return;
    room.botMatch.paused = Boolean(paused);
    broadcastRoomStatus(socket.roomId);
  });

  socket.on('setBotMatchSpeed', ({ intervalMs } = {}) => {
    const room = rooms[socket.roomId]; if (!room) return;
    room.botMatch.intervalMs = Math.max(200, Math.min(2000, Number(intervalMs) || 400));
    broadcastRoomStatus(socket.roomId);
  });

  socket.on('resetGame', () => {
    const room = rooms[socket.roomId]; if (!room) return;
    room.botMatch.enabled = false;
    room.botMatch.paused = false;
    clearBotVsBotSeats(room);
    resetRoomBoard(room, room.boardSize);
    io.to(socket.roomId).emit('boardUpdated', {
      ...serializeRoomSnapshot(room),
      capturedCount: 0
    });
    broadcastRoomStatus(socket.roomId);
  });

  socket.on('rematchGame', () => {
    const room = rooms[socket.roomId]; if (!room) return;
    room.botMatch.enabled = false;
    room.botMatch.paused = false;
    clearBotVsBotSeats(room);
    resetRoomBoard(room, room.boardSize);
    io.to(socket.roomId).emit('boardUpdated', {
      ...serializeRoomSnapshot(room),
      capturedCount: 0
    });
    broadcastRoomStatus(socket.roomId);
  });

  socket.on('cardJoinRoom', ({ roomId, playerName, preferredRole = 'auto', settings = {} }) => {
    if (!roomId) return;
    socket.join(`card_${roomId}`); socket.cardRoomId = roomId;
    if (!cardRooms[roomId]) cardRooms[roomId] = createCardRoom(settings);
    const room = cardRooms[roomId];
    room.seats[1] === socket.id && (room.seats[1] = null); room.seats[2] === socket.id && (room.seats[2] = null); room.spectators.delete(socket.id);
    let role = 0;
    if ((preferredRole === 1 || preferredRole === 'auto') && !room.seats[1]) { room.seats[1] = socket.id; role = 1; }
    else if ((preferredRole === 2 || preferredRole === 'auto') && !room.seats[2]) { room.seats[2] = socket.id; role = 2; }
    else room.spectators.add(socket.id);
    const cleanName = sanitizeName(playerName, Object.keys(room.users).length + 1);
    room.users[socket.id] = { name: cleanName, role };
    socket.emit('cardAssigned', { role, myName: cleanName });
    broadcastCardState(roomId);
  });

  socket.on('cardSwitchRole', (targetRole) => {
    const room = cardRooms[socket.cardRoomId]; if (!room) return;
    const role = targetRole === 1 || targetRole === 2 ? targetRole : 0;
    room.seats[1] === socket.id && (room.seats[1] = null);
    room.seats[2] === socket.id && (room.seats[2] = null);
    room.spectators.delete(socket.id);

    if (role === 1 || role === 2) {
      if (room.seats[role] && room.seats[role] !== socket.id) {
        return socket.emit('cardError', `${role === 1 ? '黒' : '白'}の席は埋まっています`);
      }
      clearCardBotSeats(room);
      room.seats[role] = socket.id;
    } else {
      room.spectators.add(socket.id);
    }
    if (room.users[socket.id]) room.users[socket.id].role = role;
    socket.emit('cardAssigned', { role, myName: room.users[socket.id]?.name || 'プレイヤー' });
    broadcastCardState(socket.cardRoomId);
  });

  socket.on('cardToggleBot', () => {
    const room = cardRooms[socket.cardRoomId]; if (!room) return;
    if (isCardBotId(room.seats[1]) || isCardBotId(room.seats[2])) {
      clearCardBotSeats(room);
      broadcastCardState(socket.cardRoomId, 'cardToast', '🤖 CPUボットを解除しました');
      return;
    }
    const seat = !room.seats[2] ? 2 : !room.seats[1] ? 1 : 0;
    if (!seat) return socket.emit('cardError', '空いている席がありません');
    room.seats[seat] = CARD_BOT_ID; room.users[CARD_BOT_ID] = { name: '🤖 CPUボット', role: seat };
    broadcastCardState(socket.cardRoomId, 'cardToast', `🤖 ${seat === 1 ? '黒' : '白'}番にCPUボットを追加しました`);
  });

  socket.on('cardStartBotVsBot', ({ boardSize = 19 } = {}) => {
    const room = cardRooms[socket.cardRoomId]; if (!room) return;
    activateCardBotVsBot(room, boardSize);
    broadcastCardState(socket.cardRoomId, 'cardToast', `🤖 カード123碁 AI同士対局（${room.settings.boardSize}路）を開始`);
  });

  socket.on('cardStopBotVsBot', () => {
    const room = cardRooms[socket.cardRoomId]; if (!room) return;
    clearCardBotSeats(room);
    broadcastCardState(socket.cardRoomId, 'cardToast', 'AI同士対局を停止しました');
  });

  socket.on('cardSelectNumber', (slotIndex) => {
    const room = cardRooms[socket.cardRoomId]; if (!room || room.gameOver) return;
    const myColor = room.seats[1] === socket.id ? 1 : room.seats[2] === socket.id ? 2 : 0;
    if (!myColor || myColor !== room.currentTurn || room.selectedCardIndex !== null || ![0, 1, 2].includes(slotIndex)) return;
    const val = room.hands[myColor][slotIndex];
    room.selectedCardIndex = slotIndex; room.remainingMoves = val; room.hands[myColor][slotIndex] = NEXT_CARD_MAP[val];
    broadcastCardState(socket.cardRoomId, 'cardSound', { type: 'beep' });
  });

  socket.on('cardPlayMove', ({ x, y }) => {
    const room = cardRooms[socket.cardRoomId]; if (!room || room.gameOver) return;
    const myColor = room.seats[1] === socket.id ? 1 : room.seats[2] === socket.id ? 2 : 0;
    if (!myColor || myColor !== room.currentTurn || room.remainingMoves <= 0) return;
    const sim = simulateBoardMove(room.board, room.settings.boardSize, x, y, myColor, room.recentBoards);
    if (!sim) return socket.emit('cardError', '着手できない場所です');
    room.recentBoards.push(JSON.stringify(room.board)); if (room.recentBoards.length > 2) room.recentBoards.shift();
    room.board = sim.nextBoard; room.captures[myColor] += sim.capturedCount;
    room.lastMoves[myColor] = { x, y }; room.turnMoves.push({ x, y }); room.remainingMoves -= 1;
    io.to(`card_${socket.cardRoomId}`).emit('cardSound', { type: 'stone', isCapture: sim.capturedCount > 0 });
    if (room.remainingMoves <= 0) endCardTurnServer(socket.cardRoomId, false);
    else broadcastCardState(socket.cardRoomId);
  });

  socket.on('cardPass', () => {
    const room = cardRooms[socket.cardRoomId]; if (!room || room.gameOver) return;
    const myColor = room.seats[1] === socket.id ? 1 : room.seats[2] === socket.id ? 2 : 0;
    if (myColor && myColor === room.currentTurn) endCardTurnServer(socket.cardRoomId, true);
  });

  socket.on('cardNewGame', (newSettings) => {
    const room = cardRooms[socket.cardRoomId]; if (!room) return;
    const oldSeats = { ...room.seats }, oldSpec = new Set(room.spectators), oldUsers = { ...room.users };
    cardRooms[socket.cardRoomId] = createCardRoom(newSettings || room.settings);
    cardRooms[socket.cardRoomId].seats = oldSeats; cardRooms[socket.cardRoomId].spectators = oldSpec; cardRooms[socket.cardRoomId].users = oldUsers;
    broadcastCardState(socket.cardRoomId, 'cardToast', '新しい対局を開始しました');
  });

  socket.on('disconnect', () => {
    const r = rooms[socket.roomId];
    if (r) { removeFromAllRoles(r, socket.id); delete r.users[socket.id]; broadcastRoomStatus(socket.roomId); }
    const cr = cardRooms[socket.cardRoomId];
    if (cr) { cr.seats[1] === socket.id && (cr.seats[1] = null); cr.seats[2] === socket.id && (cr.seats[2] = null); cr.spectators.delete(socket.id); delete cr.users[socket.id]; broadcastCardState(socket.cardRoomId); }
  });
});

const PORT = Number(process.env.PORT) || 3000;
server.listen(PORT, '0.0.0.0', () => console.log(`Server running on port ${PORT}`));