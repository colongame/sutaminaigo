// cardGoAi.js - 学習済みJSONを使って連打コンボ込みで手数カード＆着手を選ぶ
const fs = require("fs");
const path = require("path");

const DIRS = [
  [1, 0],
  [-1, 0],
  [0, 1],
  [0, -1],
];

const DEFAULT_MODEL_PATHS = [
  path.join(__dirname, "models", "turn_card_go_9_best.json"),
  path.join(__dirname, "models", "turn_card_go_9.json"),
  path.join(__dirname, "models", "realtime_go_bot_9_best.json"),
];

function loadCardGoModel(customPath) {
  const candidates = customPath ? [customPath, ...DEFAULT_MODEL_PATHS] : DEFAULT_MODEL_PATHS;
  for (const p of candidates) {
    if (!p || !fs.existsSync(p)) continue;
    try {
      const raw = JSON.parse(fs.readFileSync(p, "utf8"));
      const w = raw.weights || {};
      if (!w["conv1.weight"] || !w["conv2.weight"] || !w["move_conv.weight"]) continue;
      return {
        path: p,
        boardSize: raw.board_size || 9,
        inCh: raw.in_ch || 11,
        channels: raw.channels || w["conv1.weight"].length,
        c1w: w["conv1.weight"],
        c1b: w["conv1.bias"],
        c2w: w["conv2.weight"],
        c2b: w["conv2.bias"],
        mw: w["move_conv.weight"][0].map((v) => v[0]),
        mb: Array.isArray(w["move_conv.bias"]) ? w["move_conv.bias"][0] : (w["move_conv.bias"] || 0),
      };
    } catch (_) {
      // 壊れたJSONはスキップ
    }
  }
  return null;
}

function getGroupAndLiberties(board, sx, sy, size) {
  const color = board[sy][sx];
  const visited = Array.from({ length: size }, () => Array(size).fill(false));
  const stones = [];
  const liberties = new Set();
  const stack = [[sx, sy]];
  visited[sy][sx] = true;

  while (stack.length > 0) {
    const [cx, cy] = stack.pop();
    stones.push([cx, cy]);
    for (const [dx, dy] of DIRS) {
      const nx = cx + dx;
      const ny = cy + dy;
      if (nx < 0 || nx >= size || ny < 0 || ny >= size) continue;
      const v = board[ny][nx];
      if (v === 0) liberties.add(`${nx},${ny}`);
      else if (v === color && !visited[ny][nx]) {
        visited[ny][nx] = true;
        stack.push([nx, ny]);
      }
    }
  }
  return { stones, liberties: liberties.size };
}

function computeTactics(board, color, size) {
  const opp = color === 1 ? 2 : 1;
  const myAt = Array.from({ length: size }, () => new Float32Array(size));
  const oppAt = Array.from({ length: size }, () => new Float32Array(size));
  const myLib = Array.from({ length: size }, () => new Float32Array(size));
  const oppLib = Array.from({ length: size }, () => new Float32Array(size));
  const visited = Array.from({ length: size }, () => Array(size).fill(false));

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const c = board[y][x];
      if (c === 0 || visited[y][x]) continue;
      const { stones, liberties } = getGroupAndLiberties(board, x, y, size);
      const val = Math.min(1, liberties / 4);
      for (const [sx, sy] of stones) {
        visited[sy][sx] = true;
        if (c === color) {
          myLib[sy][sx] = val;
          if (liberties === 1) myAt[sy][sx] = 1;
        } else {
          oppLib[sy][sx] = val;
          if (liberties === 1) oppAt[sy][sx] = 1;
        }
      }
    }
  }
  return { myAt, oppAt, myLib, oppLib };
}

function conv3x3ReLU(x, w, b, size) {
  const co = w.length;
  const ci = x.length;
  const out = Array.from({ length: co }, () =>
    Array.from({ length: size }, () => new Float32Array(size))
  );
  for (let o = 0; o < co; o++) {
    for (let y = 0; y < size; y++) {
      for (let xPos = 0; xPos < size; xPos++) {
        let sum = b[o] || 0;
        for (let c = 0; c < ci; c++) {
          for (let dy = -1; dy <= 1; dy++) {
            const ny = y + dy;
            if (ny < 0 || ny >= size) continue;
            for (let dx = -1; dx <= 1; dx++) {
              const nx = xPos + dx;
              if (nx < 0 || nx >= size) continue;
              sum += w[o][c][dy + 1][dx + 1] * x[c][ny][nx];
            }
          }
        }
        out[o][y][xPos] = sum > 0 ? sum : 0;
      }
    }
  }
  return out;
}

function buildObs(board, color, hand, remMoves, size, inCh) {
  const opp = color === 1 ? 2 : 1;
  const tac = computeTactics(board, color, size);
  const obs = Array.from({ length: inCh }, () =>
    Array.from({ length: size }, () => new Float32Array(size))
  );
  const remNorm = Math.min(1, (remMoves || 0) / 3);
  const h1 = hand.includes(1) ? 1 : 0;
  const h2 = hand.includes(2) ? 1 : 0;
  const h3 = hand.includes(3) ? 1 : 0;

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const v = board[y][x];
      obs[0][y][x] = v === color ? 1 : 0;
      obs[1][y][x] = v === opp ? 1 : 0;
      obs[2][y][x] = v === 0 ? 1 : 0;
      if (inCh > 3) obs[3][y][x] = tac.myAt[y][x];
      if (inCh > 4) obs[4][y][x] = tac.oppAt[y][x];
      if (inCh > 5) obs[5][y][x] = tac.myLib[y][x];
      if (inCh > 6) obs[6][y][x] = tac.oppLib[y][x];
      if (inCh > 7) obs[7][y][x] = remNorm;
      if (inCh > 8) obs[8][y][x] = h1;
      if (inCh > 9) obs[9][y][x] = h2;
      if (inCh > 10) obs[10][y][x] = h3;
    }
  }
  return obs;
}

function scoreCandidates(model, board, color, hand, remMoves, candidates) {
  if (!candidates || candidates.length === 0) return [];
  const size = board.length;
  if (!model || model.c1w[0].length !== model.inCh) {
    return candidates
      .map((cand) => ({
        cand,
        score: (cand.capturedCount || 0) * 10 - (cand.isEyeFill ? 999 : 0),
      }))
      .sort((a, b) => b.score - a.score);
  }

  const obs = buildObs(board, color, hand || [1, 2, 3], remMoves, size, model.inCh);
  const h1 = conv3x3ReLU(obs, model.c1w, model.c1b, size);
  const h2 = conv3x3ReLU(h1, model.c2w, model.c2b, size);

  const scored = candidates.map((cand) => {
    let logit = model.mb;
    for (let c = 0; c < model.mw.length; c++) {
      logit += model.mw[c] * h2[c][cand.y][cand.x];
    }
    const rushBonus = (cand.capturedCount || 0) * (remMoves >= 2 ? 1.5 : 0.9);
    const eyePenalty = cand.isEyeFill ? -999 : 0;
    return { cand, score: logit + rushBonus + eyePenalty };
  });

  scored.sort((a, b) => b.score - a.score);
  return scored;
}

function chooseCardIndex(hand, candidates) {
  if (!Array.isArray(hand) || hand.length === 0) return 0;
  const maxCap = Math.max(0, ...(candidates || []).map((c) => c.capturedCount || 0));
  const targetOrder = maxCap > 0 ? [3, 2, 1] : [2, 1, 3];
  for (const val of targetOrder) {
    const idx = hand.indexOf(val);
    if (idx !== -1) return idx;
  }
  return 0;
}

module.exports = { loadCardGoModel, scoreCandidates, chooseCardIndex };