// SUPERKO_ALL_HISTORY_ENABLED: 過去全盤面を記録し、同一盤面への着手を禁止。
'use strict';
const express = require('express');
const http = require('http');
const { Server } = require('socket.io');
const path = require('path');
const fs = require('fs');
const crypto = require('crypto');

process.on('uncaughtException', e => console.error('[uncaughtException]', e));
process.on('unhandledRejection', e => console.error('[unhandledRejection]', e));
const REALTIME_BOT_ID='BOT_REALTIME_AI', BOT_BLACK_ID='BOT_VS_BOT_BLACK', BOT_WHITE_ID='BOT_VS_BOT_WHITE';
const CARD_BOT_ID='BOT_CARD_AI', CARD_BOT_BLACK_ID='BOT_CARD_BLACK', CARD_BOT_WHITE_ID='BOT_CARD_WHITE';
const SIZE=19, KOMI=0, MAX_STAMINA=10, NORMAL_INTERVAL=5000, GENKI_INTERVAL=4000, GENKI_THRESHOLD=6000;
const DIRS=[[1,0],[-1,0],[0,1],[0,-1]], DIAG_DIRS=[[1,1],[1,-1],[-1,1],[-1,-1]];
const NEXT_CARD_MAP={1:3,2:2,3:1}, SKILL_POOL=['destroy','agehama','move','shield','swap'];
// 学習ログ（cycle 0..14）で card_rates[2] が ~0.85 付近まで寄るため軽く補正
const CARD_BIAS = { 1: 0.15, 2: -0.25, 3: 0.15 };
const normalizeBoardSize=(v,f=19)=>[9,13,19].includes(Number(v))?Number(v):f;
const other=c=>3-c, key=(x,y)=>`${x},${y}`;
const clone=b=>b.map(r=>r.slice());
const boardKey=b=>JSON.stringify(b);
function shortHash(raw) {
  return crypto.createHash('sha256').update(raw).digest('hex').slice(0, 12);
}
function normalizeWeightsDict(raw) {
  if (!raw || typeof raw!=='object') return null;
  return Object.fromEntries(Object.entries(raw).map(([k,v])=>[k.replace(/^(?:module\.|net\.|model\.)+/,''),v]));
}
function loadOptionalJsonModel(names,label,env='GO_BOT_MODEL_PATH',currentHolder=null) {
  const paths=[process.env[env],...(Array.isArray(names)?names:[names]).flatMap(n=>[path.join(__dirname,n),path.join(__dirname,'models',n)])].filter(Boolean);
  for(const p of paths) try {
    if(!fs.existsSync(p)) continue;
    const raw=fs.readFileSync(p,'utf8');
    const hash=shortHash(raw);
    const m=JSON.parse(raw);
    if(m.weights||m.state_dict) m.weights=normalizeWeightsDict(m.weights||m.state_dict);
    if(m.weights||(Array.isArray(m.W1)&&Array.isArray(m.W2))) {
      m._path=p; m._hash=hash;
      console.log(`${label} 読み込み完了: ${p} (sha256:${hash})`);
      return m;
    }
  } catch(e) {console.warn(`${label} 読込失敗: ${e.message}`);}
  if (currentHolder && currentHolder.model) {
    console.warn(`${label}: 新規読込失敗のため既存モデルを維持`);
    return currentHolder.model;
  }
  console.log(`${label}: モデル未配置、ルールベースで動作`);return null;
}
const cardModelHolder = { model: null };
const realtimeBotModel=loadOptionalJsonModel('realtime_go_bot_lite.json','リアルタイムAI(19路)');
const realtimeBotModel9=loadOptionalJsonModel(['stamina_go_3eye_trained.json','stamina_go_area_trained.json','realtime_go_bot_9.json','realtime_go_bot_lite_9.json','realtime_go_bot_9_best.json'],'リアルタイムAI(9路)','GO_BOT_9_MODEL_PATH');
let cardBotModel=loadOptionalJsonModel(['card_go_bot_lite.json','card_go_bot_lite_19.json','turn_card_go_9_best.json','turn_card_go_9.json','card_go_bot_lite_before_superko.json'],'カードAI','CARD_BOT_MODEL_PATH',cardModelHolder);
cardModelHolder.model = cardBotModel;

// 重みJSON差し替え時のホットリロード（書き込み途中のパース失敗は旧モデル維持）
setInterval(() => {
  const targetPath = cardBotModel?._path;
  if (!targetPath || !fs.existsSync(targetPath)) return;
  try {
    const raw = fs.readFileSync(targetPath, 'utf8');
    const hash = shortHash(raw);
    if (hash !== cardBotModel._hash) {
      const prev = cardBotModel._hash;
      const next = loadOptionalJsonModel([targetPath], 'カードAI(リロード)', 'CARD_BOT_MODEL_PATH', cardModelHolder);
      if (next && next._hash !== prev) {
        cardBotModel = next;
        cardModelHolder.model = next;
        console.log(`[card-ai] reloaded: ${prev} -> ${next._hash}`);
      }
    }
  } catch (e) {
    console.warn(`[card-ai] reload skipped: ${e.message}`);
  }
}, 5000);

function conv2dRelu(input,weight,bias) {
  const H=input[0].length,W=input[0][0].length;
  return weight.map((woc,oc)=>Array.from({length:H},(_,y)=>Float32Array.from({length:W},(_,x)=>{
    let sum=bias?bias[oc]:0;
    for(let ic=0;ic<woc.length;ic++)for(let ky=-1;ky<=1;ky++)for(let kx=-1;kx<=1;kx++){
      const yy=y+ky,xx=x+kx;if(yy>=0&&yy<H&&xx>=0&&xx<W)sum+=input[ic][yy][xx]*woc[ic][ky+1][kx+1];
    }return Math.max(0,sum);
  })));
}
function cnnInference(model,planes,size,card=false) {
  try {
    if(!model||!model.weights||model.board_size&&Number(model.board_size)!==size)return null;
    const w=model.weights;if(!w['conv1.weight']||!w['conv2.weight']||!w['move_conv.weight'])return null;
    const inCh=w['conv1.weight'][0].length;if(planes.length<inCh)return null;
    const h1=conv2dRelu(planes.slice(0,inCh),w['conv1.weight'],w['conv1.bias']);
    const h2=conv2dRelu(h1,w['conv2.weight'],w['conv2.bias']);
    const C=h2.length,area=size*size,pooled=new Float32Array(C);
    for(let c=0;c<C;c++)for(let y=0;y<size;y++)for(let x=0;x<size;x++)pooled[c]+=h2[c][y][x]/area;
    const moveLogits=new Float32Array(area+(card?1:0));
    for(let y=0;y<size;y++)for(let x=0;x<size;x++){
      let s=w['move_conv.bias']?.[0]||0;
      for(let c=0;c<C;c++)s+=h2[c][y][x]*w['move_conv.weight'][0][c][0][0];
      moveLogits[y*size+x]=s;
    }
    function fc(prefix,count) {
      if(!w[prefix+'.weight']||!w[prefix+'.bias'])return null;
      return Float32Array.from({length:count},(_,i)=>{
        let s=w[prefix+'.bias'][i];for(let c=0;c<C;c++)s+=pooled[c]*w[prefix+'.weight'][i][c];return s;
      });
    }
    const cardLogits=card?fc('card_fc',3):null;
    const pass=fc(card?'pass_fc':'wait_fc',1);
    if(card)moveLogits[area]=pass?pass[0]:-999;
    return {moveLogits,cardLogits,waitScore:pass?pass[0]:0,source:'CNN'};
  }catch(e){console.warn('CNN推論をスキップ:',e.message);return null;}
}
function planesFor(board,color,extra=[]) {
  const n=board.length,plane=v=>Array.from({length:n},()=>new Float32Array(n).fill(v));
  const a=plane(0),b=plane(0),empty=plane(0);
  for(let y=0;y<n;y++)for(let x=0;x<n;x++)(board[y][x]===color?a:board[y][x]===other(color)?b:empty)[y][x]=1;
  return [a,b,empty,...extra.map(plane)];
}
function runMlpPolicyInference(model,room,color) {
  const n=room.boardSize,cells=n*n;if(n!==9||!model||!Array.isArray(model.W1)||!Array.isArray(model.W2))return null;
  const inDim=model.W1[0].length;if(inDim<cells+3||model.W2.length<cells)return null;
  const x=new Float32Array(inDim),sign=color===1?1:-1;
  for(let y=0;y<n;y++)for(let col=0;col<n;col++)x[y*n+col]=(room.board[y][col]===1?1:room.board[y][col]===2?-1:0)*sign;
  x[cells]=sign;x[cells+1]=Math.min(1.5,room.teams[color].stamina/(Number(model.max_stamina)||24));
  x[cells+2]=Math.min(1.5,room.teams[other(color)].stamina/(Number(model.max_stamina)||24));
  const h=Float32Array.from(model.W1, (row,i)=>{
    let s=model.b1?.[i]||0;for(let j=0;j<inDim;j++)s+=row[j]*x[j];return Math.max(0,s);
  });
  const out=Float32Array.from(model.W2,(row,i)=>{
    let s=model.b2?.[i]||0;for(let j=0;j<h.length;j++)s+=row[j]*h[j];return s;
  });
  return {moveLogits:out.subarray(0,cells),waitScore:out[cells]||0,source:'MLP'};
}
function runRealtimeBotInference(room,color) {
  const n=room.boardSize,model=n===9&&realtimeBotModel9?realtimeBotModel9:realtimeBotModel;
  if(!model)return null;
  if(model.W1)return runMlpPolicyInference(model,room,color);
  return cnnInference(model,planesFor(room.board,color,[room.teams[color].stamina/MAX_STAMINA,room.teams[other(color)].stamina/MAX_STAMINA,Number(room.teams[color].isGenki),Number(room.teams[other(color)].isGenki)]),n);
}
function runCardBotInference(room,color) {
  const n=room.settings.boardSize,hand=room.hands[color],opp=room.hands[other(color)];
  return cnnInference(cardBotModel,planesFor(room.board,color,[hand.reduce((a,b)=>a+b,0)/9,opp.reduce((a,b)=>a+b,0)/9,room.remainingMoves/3,0,0,...[1,2,3].map(v=>Number(hand.includes(v)))]),n,true);
}
function getGroupAndLibertiesGeneric(board,n,x,y) {
  if(!Number.isInteger(x)||!Number.isInteger(y)||x<0||y<0||x>=n||y>=n||!board[y][x])return {stones:[],liberties:0,libertyPoints:new Set()};
  const color=board[y][x],seen=new Set([key(x,y)]),queue=[[x,y]],stones=[],libs=new Set();
  for(let i=0;i<queue.length;i++){
    const [cx,cy]=queue[i];stones.push([cx,cy]);
    for(const [dx,dy] of DIRS){const xx=cx+dx,yy=cy+dy;if(xx<0||yy<0||xx>=n||yy>=n)continue;
      if(board[yy][xx]===0)libs.add(key(xx,yy));
      else if(board[yy][xx]===color&&!seen.has(key(xx,yy))){seen.add(key(xx,yy));queue.push([xx,yy]);}
    }
  }
  return {stones,liberties:libs.size,libertyPoints:libs};
}
function classifyPointEye(board,n,x,y,color) {
  if(board[y][x]!==0)return 'none';
  for(const [dx,dy] of DIRS){const xx=x+dx,yy=y+dy;if(xx>=0&&yy>=0&&xx<n&&yy<n&&board[yy][xx]!==color)return 'none';}
  let bad=0,total=0;for(const [dx,dy] of DIAG_DIRS){const xx=x+dx,yy=y+dy;if(xx<0||yy<0||xx>=n||yy>=n)continue;total++;if(board[yy][xx]===other(color))bad++;}
  return bad<=(total>=3?1:0)?'true':'false';
}
const isOwnEye=(b,n,x,y,c)=>classifyPointEye(b,n,x,y,c)==='true';
function countTrueEyes(b,n,c){let t=0;for(let y=0;y<n;y++)for(let x=0;x<n;x++)if(isOwnEye(b,n,x,y,c))t++;return t;}
function findEyeRegions(board,n,color) {
  const visited=new Set(),pointSize=new Map(),regions=[];
  for(let y=0;y<n;y++)for(let x=0;x<n;x++){
    if(board[y][x]||visited.has(key(x,y)))continue;
    const queue=[[x,y]],region=[],border=new Set();visited.add(key(x,y));
    for(let i=0;i<queue.length;i++){
      const [cx,cy]=queue[i];region.push([cx,cy]);
      for(const [dx,dy] of DIRS){const xx=cx+dx,yy=cy+dy;if(xx<0||yy<0||xx>=n||yy>=n)continue;
        if(!board[yy][xx]&&!visited.has(key(xx,yy))){visited.add(key(xx,yy));queue.push([xx,yy]);}
        else if(board[yy][xx])border.add(board[yy][xx]);
      }
    }
    if(border.size===1&&border.has(color)){regions.push(region);for(const [px,py] of region)pointSize.set(key(px,py),region.length);}
  }
  return {pointSize,regions};
}
function computeTerritoryStats(board,n) {
  const owner=Array.from({length:n},()=>Array(n).fill(0)),terr={1:0,2:0},seen=new Set();
  for(let y=0;y<n;y++)for(let x=0;x<n;x++){
    if(board[y][x]||seen.has(key(x,y)))continue;
    const q=[[x,y]],border=new Set();seen.add(key(x,y));
    for(let i=0;i<q.length;i++)for(const [dx,dy] of DIRS){const xx=q[i][0]+dx,yy=q[i][1]+dy;
      if(xx<0||yy<0||xx>=n||yy>=n)continue;
      if(board[yy][xx])border.add(board[yy][xx]);
      else if(!seen.has(key(xx,yy))){seen.add(key(xx,yy));q.push([xx,yy]);}
    }
    if(border.size===1){const c=[...border][0];terr[c]+=q.length;for(const [px,py] of q)owner[py][px]=c;}
  }
  return {owner,terr};
}
function evaluateLifeAndDeath(board,n,color) {
  let score=(countTrueEyes(board,n,color)-countTrueEyes(board,n,other(color)))*18,seen=new Set();
  for(let y=0;y<n;y++)for(let x=0;x<n;x++){
    if(!board[y][x]||seen.has(key(x,y)))continue;
    const g=getGroupAndLibertiesGeneric(board,n,x,y);for(const [px,py] of g.stones)seen.add(key(px,py));
    const sign=board[y][x]===color?1:-1,w=Math.min(8,g.stones.length);
    if(g.liberties===1)score-=sign*(22+w*8);
    else if(g.liberties===2)score-=sign*(6+w*2.5);
    else if(g.liberties>=4)score+=sign*(1.5+w*.4);
  }return score;
}
function calcAreaScoreKomi0(board,n,deadSet=new Set()) {
  let blackStones=0,whiteStones=0,deadBlack=0,deadWhite=0;
  const effectiveBoard=board.map((row,y)=>row.map((v,x)=>{
    if(deadSet.has(key(x,y))){if(v===1)deadBlack++;if(v===2)deadWhite++;return 0;}
    if(v===1)blackStones++;if(v===2)whiteStones++;return v;
  }));
  const {terr}=computeTerritoryStats(effectiveBoard,n),blackScore=blackStones+terr[1],whiteScore=whiteStones+terr[2]+KOMI,margin=blackScore-whiteScore;
  return {blackStones,whiteStones,deadBlack,deadWhite,terrB:terr[1],terrW:terr[2],komi:KOMI,blackScore,whiteScore,margin,winner:margin>0?'黒勝ち':margin<0?'白勝ち':'引き分け'};
}
function simulateBoardMove(board,n,x,y,color,recentBoards=null) {
  if(!Number.isInteger(x)||!Number.isInteger(y)||x<0||y<0||x>=n||y>=n||board[y][x]!==0)return null;
  const nextBoard=clone(board);nextBoard[y][x]=color;let capturedCount=0,seen=new Set();
  for(const [dx,dy] of DIRS){const xx=x+dx,yy=y+dy;if(xx<0||yy<0||xx>=n||yy>=n||nextBoard[yy][xx]!==other(color)||seen.has(key(xx,yy)))continue;
    const g=getGroupAndLibertiesGeneric(nextBoard,n,xx,yy);
    for(const [px,py] of g.stones)seen.add(key(px,py));
    if(g.liberties===0)for(const [px,py] of g.stones){nextBoard[py][px]=0;capturedCount++;}
  }
  const myGroup=getGroupAndLibertiesGeneric(nextBoard,n,x,y);
  if(myGroup.liberties===0||(recentBoards&&recentBoards.includes(boardKey(nextBoard))))return null;
  return {nextBoard,capturedCount,myLibs:myGroup.liberties};
}
function hasAnyLegalMove(board,n,color,recent=null){for(let y=0;y<n;y++)for(let x=0;x<n;x++)if(!board[y][x]&&simulateBoardMove(board,n,x,y,color,recent))return true;return false;}
function analyzeLegalAndForbiddenMoves(board,n,color,recent=null) {
  let legal=0,forbidden=0;for(let y=0;y<n;y++)for(let x=0;x<n;x++)if(!board[y][x]){
    if(simulateBoardMove(board,n,x,y,color,recent))legal++;else forbidden++;
  }return {legal,forbidden};
}
function compareOpponentFreedom(before,after,n,opp,recentBefore,recentAfter) {
  let lostLegal=0,gainedLegal=0,newForbidden=0,legalAfter=0;
  for(let y=0;y<n;y++)for(let x=0;x<n;x++){
    if(after[y][x]!==0)continue;
    const a=!!simulateBoardMove(after,n,x,y,opp,recentAfter);
    if(a)legalAfter++;
    if(before[y][x]!==0)continue;
    const b=!!simulateBoardMove(before,n,x,y,opp,recentBefore);
    if(b&&!a){lostLegal++;newForbidden++;}
    if(!b&&a)gainedLegal++;
  }
  return {lostLegal,gainedLegal,newForbidden,legalAfter,net:lostLegal-gainedLegal};
}
function protectedEyeMove(board,n,x,y,color,eyeRegions) {
  return isOwnEye(board,n,x,y,color)||(eyeRegions.get(key(x,y))||0)>=2;
}
function groupRisk(board,n,color) {
  const seen=new Set(),groups=[];
  for(let y=0;y<n;y++)for(let x=0;x<n;x++)if(board[y][x]===color&&!seen.has(key(x,y))){
    const g=getGroupAndLibertiesGeneric(board,n,x,y);for(const [px,py] of g.stones)seen.add(key(px,py));groups.push(g);
  }return groups;
}
function isSelfDestructive(before,sim,n,color) {
  if(sim.myLibs<=1)return true;
  const after=sim.nextBoard;
  for(const g of groupRisk(before,n,color)){
    if(g.liberties<2)continue;
    const [x,y]=g.stones[0];if(after[y][x]!==color)continue;
    const a=getGroupAndLibertiesGeneric(after,n,x,y);
    if(a.liberties===1)return true;
  }
  return false;
}
function buildCandidateCoords(board,n,color,limit=n*n) {
  const pts=[];for(let y=0;y<n;y++)for(let x=0;x<n;x++)if(!board[y][x]){
    let weight=0;for(let dy=-2;dy<=2;dy++)for(let dx=-2;dx<=2;dx++){
      const xx=x+dx,yy=y+dy;if(xx<0||yy<0||xx>=n||yy>=n)continue;
      if(board[yy][xx])weight+=(board[yy][xx]===other(color)?5:2)/(1+Math.abs(dx)+Math.abs(dy));
    }pts.push([weight,x,y]);
  }
  pts.sort((a,b)=>b[0]-a[0]);return pts.slice(0,limit).map(p=>[p[1],p[2]]);
}
function evaluateSafeCandidates(board,n,color,recent,pred,options={}) {
  const eyes=findEyeRegions(board,n,color).pointSize;
  const beforeTerr=computeTerritoryStats(board,n),baseLife=evaluateLifeAndDeath(board,n,color);
  const preliminary=[];
  for(const [x,y] of buildCandidateCoords(board,n,color,n*n)){
    if(protectedEyeMove(board,n,x,y,color,eyes))continue;
    const sim=simulateBoardMove(board,n,x,y,color,recent);if(!sim||isSelfDestructive(board,sim,n,color))continue;
    const afterTerr=computeTerritoryStats(sim.nextBoard,n);
    const myTerrDelta=afterTerr.terr[color]-beforeTerr.terr[color];
    const oppTerrDelta=afterTerr.terr[other(color)]-beforeTerr.terr[other(color)];
    const lifeDelta=evaluateLifeAndDeath(sim.nextBoard,n,color)-baseLife;
    const model=pred?.moveLogits?.[y*n+x]||0;
    const local=sim.capturedCount*50+lifeDelta*0.65+(myTerrDelta-oppTerrDelta)*6+Math.max(-5,Math.min(5,model))*.2;
    preliminary.push({x,y,sim,local,lifeDelta,myTerrDelta,oppTerrDelta,terrDelta:myTerrDelta-oppTerrDelta,
      capturedCount:sim.capturedCount,isMyTerritory:beforeTerr.owner[y][x]===color,ownEye:false,isMultiEyeFill:false});
  }
  preliminary.sort((a,b)=>b.local-a.local);
  const maxDeep=options.maxDeep|| (n===19?Math.min(32,preliminary.length):preliminary.length);
  const shortlist=preliminary.slice(0,maxDeep);
  const opp=other(color),recentBefore=recent||[];
  for(const m of shortlist){
    const recentAfter=[...recentBefore, boardKey(board)];
    const freedom=compareOpponentFreedom(board,m.sim.nextBoard,n,opp,recentBefore,recentAfter);
    m.freedom=freedom;
    m.score=m.local+freedom.newForbidden*180+freedom.net*75-freedom.gainedLegal*80;
    if(freedom.legalAfter===0)m.score+=100000;
  }
  shortlist.sort((a,b)=>b.score-a.score);
  return shortlist;
}
const app=express(),server=http.createServer(app),io=new Server(server);
app.use(express.static(path.join(__dirname,'public')));app.use(express.static(__dirname));
app.get('/healthz',(_req,res)=>res.status(200).json({
  ok: true,
  cardModel: cardBotModel ? { path: cardBotModel._path, hash: cardBotModel._hash } : null,
}));
app.post('/api/reload-card-model',(_req,res)=>{
  try {
    const next = loadOptionalJsonModel(['card_go_bot_lite.json','card_go_bot_lite_19.json','turn_card_go_9_best.json','turn_card_go_9.json','card_go_bot_lite_before_superko.json'],'カードAI(手動リロード)','CARD_BOT_MODEL_PATH',cardModelHolder);
    if (next) { cardBotModel = next; cardModelHolder.model = next; }
    res.json({ ok: true, model: cardBotModel ? { path: cardBotModel._path, hash: cardBotModel._hash } : null });
  } catch (e) {
    res.status(500).json({ ok: false, error: e.message });
  }
});
const sanitizeName=(s,i)=>typeof s==='string'&&s.trim()?s.trim().slice(0,16):`プレイヤー${i}`;
const rooms={},cardRooms={};
function createRoomState(boardSize=SIZE){
  const n=normalizeBoardSize(boardSize),now=Date.now();
  return {boardSize:n,board:Array.from({length:n},()=>Array(n).fill(0)),captures:{1:0,2:0},recentBoards:[],lastMoves:{1:null,2:null},lastActors:{1:null,2:null},consecutivePasses:0,finished:false,endReason:'',deadKeys:[],score:null,lastModelSource:'NONE',botMatch:{enabled:false,paused:false,intervalMs:400,acc:0,turn:1},users:{},teams:{1:{members:new Set(),stamina:3,chargeProgress:0,lastPlayTime:now,isGenki:false},2:{members:new Set(),stamina:3,chargeProgress:0,lastPlayTime:now,isGenki:false}},spectators:new Set(),lastTick:now,botThinkAcc:0};
}
function resetRoomBoard(room,boardSize=null){
  const fresh=createRoomState(boardSize||room.boardSize);
  for(const k of ['boardSize','board','captures','recentBoards','lastMoves','lastActors','consecutivePasses','finished','endReason','deadKeys','score','lastModelSource','lastTick','botThinkAcc'])room[k]=fresh[k];
  room.botMatch.acc=0;room.botMatch.turn=1;
  for(const c of [1,2])Object.assign(room.teams[c],{stamina:3,chargeProgress:0,lastPlayTime:Date.now(),isGenki:false});
}
function clearBotVsBotSeats(room){for(const [c,id] of [[1,BOT_BLACK_ID],[2,BOT_WHITE_ID]]){room.teams[c].members.delete(id);delete room.users[id];}}
function activateBotVsBotMode(room,intervalMs=400,boardSize=null){
  resetRoomBoard(room,normalizeBoardSize(boardSize||room.boardSize,9));clearBotVsBotSeats(room);
  for(const [c,id] of [[1,BOT_BLACK_ID],[2,BOT_WHITE_ID]]){room.teams[c].members.add(id);room.users[id]={name:c===1?'🤖 AI黒':'🤖 AI白',role:c};}
  Object.assign(room.botMatch,{enabled:true,paused:false,intervalMs:Math.max(200,Math.min(2000,Number(intervalMs)||400)),acc:0,turn:1});
}
function serializeTeams(t){return Object.fromEntries([1,2].map(c=>[c,{count:t[c].members.size,stamina:t[c].stamina,chargeProgress:t[c].chargeProgress,isGenki:t[c].isGenki}]));}
function serializeRoomSnapshot(r){return {boardSize:r.boardSize,board:r.board,captures:r.captures,lastMoves:r.lastMoves,lastActors:r.lastActors,consecutivePasses:r.consecutivePasses,finished:r.finished,endReason:r.endReason,deadKeys:r.deadKeys,score:r.score,modelSource:r.lastModelSource,botMatch:{...r.botMatch},teams:serializeTeams(r.teams)};}
function getMemberList(r,s){return [...s].map(id=>r.users[id]&&{id,name:r.users[id].name}).filter(Boolean);}
function broadcastRoomStatus(id){const r=rooms[id];if(!r)return;const blackMembers=getMemberList(r,r.teams[1].members),whiteMembers=getMemberList(r,r.teams[2].members),spectatorMembers=getMemberList(r,r.spectators);
  io.to(id).emit('playerStatus',{boardSize:r.boardSize,blackCount:blackMembers.length,whiteCount:whiteMembers.length,spectatorCount:spectatorMembers.length,blackMembers,whiteMembers,spectatorMembers,modelSource:r.lastModelSource,botMatch:{...r.botMatch}});
}
function removeFromAllRoles(r,id){r.teams[1].members.delete(id);r.teams[2].members.delete(id);r.spectators.delete(id);}
function getSocketTeam(r,id){return r.teams[1].members.has(id)?1:r.teams[2].members.has(id)?2:0;}
function finishRoomKomi0(id,reason){const r=rooms[id];if(!r||r.finished)return;r.finished=true;r.endReason=reason;r.deadKeys=[];r.botMatch.enabled=false;r.score=calcAreaScoreKomi0(r.board,r.boardSize);io.to(id).emit('gameFinished',{...serializeRoomSnapshot(r),reason});}
function finishRoomByNoMoves(id,loser){const r=rooms[id];if(!r||r.finished)return;const name=loser===1?'黒':'白',winner=loser===1?'白':'黒';r.finished=true;r.endReason=`${name}に打てる手がないため${winner}の勝ち`;r.deadKeys=[];r.botMatch.enabled=false;r.score={...calcAreaScoreKomi0(r.board,r.boardSize),winner:`${winner}勝ち`};io.to(id).emit('gameFinished',{...serializeRoomSnapshot(r),reason:r.endReason});}
function pickGuardedMove(room,turn,pred,noiseScale=0){const moves=evaluateSafeCandidates(room.board,room.boardSize,turn,room.recentBoards,pred);
  if(!moves.length)return null;return moves[0];
}
function shouldSkipMoveForTerritoryAndStamina(chosen,team,occupiedCount){
  if(!chosen)return true;if(chosen.capturedCount>0||chosen.freedom?.newForbidden>0)return false;
  if(occupiedCount<4)return false;
  if(chosen.isMyTerritory&&chosen.myTerrDelta<0)return true;
  if(chosen.lifeDelta<=0&&chosen.terrDelta<=0)return true;
  if(team.stamina<5&&chosen.terrDelta<2&&chosen.lifeDelta<6)return true;
  return false;
}
function applyRealtimeMove(id,color,chosen,name){const r=rooms[id],team=r.teams[color];r.consecutivePasses=0;team.stamina--;team.lastPlayTime=Date.now();team.isGenki=false;
  r.recentBoards.push(boardKey(r.board));r.board=chosen.sim.nextBoard;r.captures[color]+=chosen.capturedCount;
  r.lastMoves[color]={x:chosen.x,y:chosen.y};r.lastActors[color]=name;
  io.to(id).emit('boardUpdated',{...serializeRoomSnapshot(r),capturedCount:chosen.capturedCount,lastMoveInfo:{color,name,x:chosen.x,y:chosen.y,isPass:false,modelSource:r.lastModelSource}});
}
function stepRealtimeBotAction(id){const r=rooms[id];if(!r||r.finished||r.botMatch.enabled)return;const color=r.teams[1].members.has(REALTIME_BOT_ID)?1:r.teams[2].members.has(REALTIME_BOT_ID)?2:0;
  if(!color||!r.teams[1].members.size||!r.teams[2].members.size)return;
  if(!hasAnyLegalMove(r.board,r.boardSize,color,r.recentBoards))return finishRoomByNoMoves(id,color);
  if(r.teams[color].stamina<1)return;const pred=runRealtimeBotInference(r,color);r.lastModelSource=pred?.source||'HEURISTIC';
  const chosen=pickGuardedMove(r,color,pred);if(!chosen||shouldSkipMoveForTerritoryAndStamina(chosen,r.teams[color],r.board.flat().filter(Boolean).length))return;
  applyRealtimeMove(id,color,chosen,r.users[REALTIME_BOT_ID]?.name||'🤖 CPUボット');
}
function stepBotVsBotAction(id){const r=rooms[id];if(!r||r.finished||!r.botMatch.enabled||r.botMatch.paused)return;
  const color=r.botMatch.turn===2?2:1,opp=other(color),team=r.teams[color],name=color===1?'🤖 AI黒':'🤖 AI白';
  if(!hasAnyLegalMove(r.board,r.boardSize,color,r.recentBoards))return finishRoomByNoMoves(id,color);
  if(team.stamina<1){r.lastActors[color]=`${name}(貯め 0)`;r.botMatch.turn=opp;return;}
  const pred=runRealtimeBotInference(r,color);r.lastModelSource=pred?.source||'HEURISTIC';
  const chosen=pickGuardedMove(r,color,pred),occupied=r.board.flat().filter(Boolean).length;
  if(!chosen||shouldSkipMoveForTerritoryAndStamina(chosen,team,occupied)){
    if(r.teams[1].stamina>=MAX_STAMINA&&r.teams[2].stamina>=MAX_STAMINA){r.consecutivePasses++;r.lastActors[color]=`${name}(満タンパス)`;
      if(r.consecutivePasses>=2)return finishRoomKomi0(id,'双方スタミナ10でパス（コミ0）');
      r.botMatch.turn=opp;io.to(id).emit('boardUpdated',{...serializeRoomSnapshot(r),capturedCount:0,lastMoveInfo:{color,name,isPass:true,modelSource:r.lastModelSource}});return;
    }r.lastActors[color]=`${name}(貯め ${team.stamina}/地維持)`;r.botMatch.turn=opp;return;
  }
  r.botMatch.turn=opp;applyRealtimeMove(id,color,chosen,chosen.capturedCount?`${name}(捕獲!)`:name);
}
function drawRandomSkills(count=2){return Array.from({length:count},()=>SKILL_POOL[Math.floor(Math.random()*SKILL_POOL.length)]);}
function createCardRoom(settings={}){const boardSize=normalizeBoardSize(settings.boardSize),byoyomiSec=[0,10,15,20,30,60].includes(Number(settings.byoyomiSec))?Number(settings.byoyomiSec):30,byoyomiLives=[1,2,3,5].includes(Number(settings.byoyomiLives))?Number(settings.byoyomiLives):3;
  return {settings:{boardSize,byoyomiSec,byoyomiLives,noSkillCards:Boolean(settings.noSkillCards)},board:Array.from({length:boardSize},()=>Array(boardSize).fill(0)),captures:{1:0,2:0},recentBoards:[],lastMoves:{1:null,2:null},turnMoves:[],shieldedStones:[],hands:{1:[1,2,3],2:[1,2,3]},skillHands:{1:drawRandomSkills(),2:drawRandomSkills()},skillUsedThisTurn:false,currentTurn:1,selectedCardIndex:null,remainingMoves:0,consecutivePasses:0,gameOver:false,resultData:null,playerTimers:{1:{timeLeft:byoyomiSec,lives:byoyomiLives},2:{timeLeft:byoyomiSec,lives:byoyomiLives}},lastTick:Date.now(),botThinkAcc:0,users:{},seats:{1:null,2:null},spectators:new Set()};
}
const isCardBotId=id=>[CARD_BOT_ID,CARD_BOT_BLACK_ID,CARD_BOT_WHITE_ID].includes(id);
function clearCardBotSeats(r){for(const c of [1,2])if(isCardBotId(r.seats[c]))r.seats[c]=null;for(const id of [CARD_BOT_ID,CARD_BOT_BLACK_ID,CARD_BOT_WHITE_ID])delete r.users[id];}
function activateCardBotVsBot(r,size=19){const fresh=createCardRoom({...r.settings,boardSize:size}),users=r.users,spectators=r.spectators;Object.assign(r,fresh,{users,spectators});clearCardBotSeats(r);
  r.seats[1]=CARD_BOT_BLACK_ID;r.seats[2]=CARD_BOT_WHITE_ID;r.users[CARD_BOT_BLACK_ID]={name:'🤖 カードAI黒',role:1};r.users[CARD_BOT_WHITE_ID]={name:'🤖 カードAI白',role:2};
}
function serializeCardRoom(r){const p1=r.seats[1]?r.users[r.seats[1]]:null,p2=r.seats[2]?r.users[r.seats[2]]:null,spectatorMembers=[...r.spectators].map(id=>r.users[id]&&{id,name:r.users[id].name}).filter(Boolean);
  return {settings:r.settings,board:r.board,captures:r.captures,lastMoves:r.lastMoves,turnMoves:r.turnMoves,shieldedStones:r.shieldedStones,hands:r.hands,skillHands:r.skillHands,skillUsedThisTurn:r.skillUsedThisTurn,currentTurn:r.currentTurn,selectedCardIndex:r.selectedCardIndex,remainingMoves:r.remainingMoves,gameOver:r.gameOver,resultData:r.resultData,playerTimers:r.playerTimers,players:{1:p1&&{id:r.seats[1],name:p1.name},2:p2&&{id:r.seats[2],name:p2.name}},spectatorCount:spectatorMembers.length,spectatorMembers};
}
function broadcastCardState(id,event=null,payload=null){const r=cardRooms[id];if(!r)return;io.to(`card_${id}`).emit('cardState',serializeCardRoom(r));if(event)io.to(`card_${id}`).emit(event,payload);}
function endCardTurnServer(id,wasPass=false){const r=cardRooms[id];if(!r||r.gameOver)return;
  if(wasPass&&++r.consecutivePasses>=2){r.gameOver=true;const winner=r.captures[1]>r.captures[2]?'黒の勝ち':r.captures[2]>r.captures[1]?'白の勝ち':'引き分け';r.resultData={title:`双方パスにより終局しました（${winner}）`,reason:`アゲハマ 黒: ${r.captures[1]} / 白: ${r.captures[2]}`};return broadcastCardState(id);}
  if(!wasPass)r.consecutivePasses=0;const next=other(r.currentTurn);
  r.shieldedStones=r.shieldedStones.filter(k=>{const [x,y]=k.split(',').map(Number);return r.board[y]&&r.board[y][x]!==next;});
  r.currentTurn=next;r.selectedCardIndex=null;r.remainingMoves=0;r.turnMoves=[];r.skillUsedThisTurn=false;
  if(r.settings.byoyomiSec>0)r.playerTimers[next].timeLeft=r.settings.byoyomiSec;r.lastTick=Date.now();broadcastCardState(id);
}
function stepCardBotAction(roomId) {
  const room = cardRooms[roomId];
  if (!room || room.gameOver) return;
  const color = room.currentTurn;
  if (!isCardBotId(room.seats[color])) return;
  const n = normalizeBoardSize(room.settings.boardSize, SIZE);
  const opp = color === 1 ? 2 : 1;
  const pred = runCardBotInference(room, color);
  const useModel = n === 9 && pred && pred.moveLogits && pred.cardLogits;

  // カード選択は学習済みモデル＋card_rates[2]偏り補正を反映する
  if (room.selectedCardIndex === null) {
    let slot = 0;
    if (useModel) {
      let best = -Infinity;
      for (let i = 0; i < 3; i++) {
        const cardNum = room.hands[color][i];
        const bias = CARD_BIAS[cardNum] ?? 0;
        const v = Number(pred.cardLogits[i]) + bias;
        if (Number.isFinite(v) && v > best) { best = v; slot = i; }
      }
    } else {
      slot = room.hands[color].indexOf(Math.max(...room.hands[color]));
    }
    const value = room.hands[color][slot];
    room.selectedCardIndex = slot;
    room.remainingMoves = value;
    room.hands[color][slot] = NEXT_CARD_MAP[value];
    broadcastCardState(roomId, 'cardSound', { type: 'beep' });
    return;
  }

  const board = room.board;
  const history = room.recentBoards;
  const oldTerr = computeTerritoryStats(board, n);
  const eyeSizes = findEyeRegions(board, n, color).pointSize;
  const oldLife = evaluateLifeAndDeath(board, n, color);
  const oldGroups = [];
  const seen = new Set();
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    if (board[y][x] !== color || seen.has(`${x},${y}`)) continue;
    const g = getGroupAndLibertiesGeneric(board, n, x, y);
    for (const [gx, gy] of g.stones) seen.add(`${gx},${gy}`);
    oldGroups.push(g);
  }
  const beforeLegal = new Uint8Array(n * n);
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    if (board[y][x] === 0 && simulateBoardMove(board, n, x, y, opp, history))
      beforeLegal[y * n + x] = 1;
  }
  let chosen = null, bestScore = -Infinity;
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    if (board[y][x] !== 0) continue;
    if (isOwnEye(board, n, x, y, color) || (eyeSizes.get(`${x},${y}`) || 0) >= 2) continue;
    const sim = simulateBoardMove(board, n, x, y, color, history);
    if (!sim || sim.myLibs <= 1) continue;
    const next = sim.nextBoard;
    let dangerous = false;
    for (const g of oldGroups) {
      if (g.liberties < 2) continue;
      const [gx, gy] = g.stones[0];
      if (next[gy][gx] !== color) continue;
      if (getGroupAndLibertiesGeneric(next, n, gx, gy).liberties <= 1) {
        dangerous = true; break;
      }
    }
    if (dangerous) continue;
    const nextTerr = computeTerritoryStats(next, n);
    const myTerrDelta = nextTerr.terr[color] - oldTerr.terr[color];
    const oppTerrDelta = nextTerr.terr[opp] - oldTerr.terr[opp];
    const nextHistory = [...history, JSON.stringify(board)];
    let newForbidden = 0, newlyLegal = 0, oppLegal = 0;
    for (let yy = 0; yy < n; yy++) for (let xx = 0; xx < n; xx++) {
      if (next[yy][xx] !== 0) continue;
      const idx = yy * n + xx;
      const legal = !!simulateBoardMove(next, n, xx, yy, opp, nextHistory);
      if (legal) oppLegal++;
      if (board[yy][xx] !== 0) continue;
      if (beforeLegal[idx] && !legal) newForbidden++;
      if (!beforeLegal[idx] && legal) newlyLegal++;
    }
    const lifeDelta = evaluateLifeAndDeath(next, n, color) - oldLife;
    const modelLogit = useModel ? Number(pred.moveLogits[y * n + x]) : 0;
    const modelScore = Number.isFinite(modelLogit) ? Math.max(-10, Math.min(10, modelLogit)) * 2 : 0;
    const score =
      (oppLegal === 0 ? 100000 : 0) +
      newForbidden * 150 - newlyLegal * 100 +
      sim.capturedCount * 35 +
      (myTerrDelta - oppTerrDelta) * 6 +
      lifeDelta * 0.6 + modelScore -
      (oldTerr.owner[y][x] === color && sim.capturedCount === 0 ? 60 : 0);
    if (score > bestScore) { bestScore = score; chosen = { x, y, sim }; }
  }
  if (!chosen) return endCardTurnServer(roomId, true);
  room.recentBoards.push(JSON.stringify(room.board));
  room.board = chosen.sim.nextBoard;
  room.captures[color] += chosen.sim.capturedCount;
  room.lastMoves[color] = { x: chosen.x, y: chosen.y };
  room.turnMoves.push({ x: chosen.x, y: chosen.y });
  room.remainingMoves--;
  if (room.settings.byoyomiSec > 0)
    room.playerTimers[color].timeLeft = room.settings.byoyomiSec;
  room.lastTick = Date.now();
  io.to(`card_${roomId}`).emit('cardSound', {
    type: 'stone', isCapture: chosen.sim.capturedCount > 0
  });
  if (room.remainingMoves <= 0) endCardTurnServer(roomId, false);
  else broadcastCardState(roomId);
}
setInterval(()=>{
  const now=Date.now();
  for(const id of Object.keys(rooms)){
    const r=rooms[id],dt=now-r.lastTick;r.lastTick=now;
    if(r.botMatch.enabled&&!r.finished){
      if(!r.botMatch.paused){
        const regen=Math.max(700,r.botMatch.intervalMs*3);
        for(const c of [1,2]){const t=r.teams[c];t.isGenki=now-t.lastPlayTime>=GENKI_THRESHOLD;
          if(t.stamina<MAX_STAMINA){t.chargeProgress+=dt;while(t.chargeProgress>=regen&&t.stamina<MAX_STAMINA){t.stamina++;t.chargeProgress-=regen;}}
          else t.chargeProgress=0;
        }
        r.botMatch.acc+=dt;if(r.botMatch.acc>=r.botMatch.intervalMs){r.botMatch.acc=0;stepBotVsBotAction(id);}
      }
      io.to(id).emit('syncState',{teams:serializeTeams(r.teams),captures:r.captures,consecutivePasses:r.consecutivePasses,finished:r.finished,modelSource:r.lastModelSource,botMatch:{...r.botMatch}});
      continue;
    }
    if(!r.teams[1].members.size||!r.teams[2].members.size)continue;
    for(const c of [1,2]){const t=r.teams[c];t.isGenki=now-t.lastPlayTime>=GENKI_THRESHOLD;
      if(t.stamina<MAX_STAMINA){t.chargeProgress+=dt;const interval=t.isGenki?GENKI_INTERVAL:NORMAL_INTERVAL;
        while(t.chargeProgress>=interval&&t.stamina<MAX_STAMINA){t.stamina++;t.chargeProgress-=interval;}}
      else t.chargeProgress=0;
    }
    if(!r.finished&&(r.teams[1].members.has(REALTIME_BOT_ID)||r.teams[2].members.has(REALTIME_BOT_ID))){
      r.botThinkAcc+=dt;if(r.botThinkAcc>=800){r.botThinkAcc=0;stepRealtimeBotAction(id);}
    }
    io.to(id).emit('syncState',{teams:serializeTeams(r.teams),captures:r.captures,consecutivePasses:r.consecutivePasses,finished:r.finished,modelSource:r.lastModelSource});
  }
  for(const id of Object.keys(cardRooms)){
    const r=cardRooms[id],both=isCardBotId(r.seats[1])&&isCardBotId(r.seats[2]);
    if(!r.gameOver&&isCardBotId(r.seats[r.currentTurn])){
      r.botThinkAcc+=100;if(r.botThinkAcc>=(both?350:700)){r.botThinkAcc=0;stepCardBotAction(id);}continue;
    }
    const dt=(now-r.lastTick)/1000;r.lastTick=now;
    if(r.gameOver||r.settings.byoyomiSec<=0||!r.seats[1]||!r.seats[2])continue;
    const t=r.playerTimers[r.currentTurn];t.timeLeft-=dt;
    if(t.timeLeft<=0){
      if(--t.lives<=0){t.timeLeft=0;r.gameOver=true;r.resultData={title:`${r.currentTurn===1?'白':'黒'}の勝ち！`,reason:`${r.currentTurn===1?'黒':'白'}の秒読みがすべて切れました`};broadcastCardState(id);}
      else {t.timeLeft=r.settings.byoyomiSec;broadcastCardState(id,'cardToast',`${r.currentTurn===1?'黒':'白'}の秒読み消費！残り${t.lives}回`);}
    }else io.to(`card_${id}`).emit('cardTimerSync',{playerTimers:r.playerTimers,currentTurn:r.currentTurn});
  }
},100);
io.on('connection',socket=>{
  socket.on('joinRoom',({roomId,playerName,team='auto',boardSize=19,mode='team'}={})=>{
    if(typeof roomId!=='string'||!roomId)return;
    if(socket.roomId&&socket.roomId!==roomId)socket.leave(socket.roomId);
    socket.join(roomId);socket.roomId=roomId;
    if(!rooms[roomId])rooms[roomId]=createRoomState(mode==='bot_vs_bot'?normalizeBoardSize(boardSize,9):boardSize);
    const r=rooms[roomId];removeFromAllRoles(r,socket.id);
    const name=sanitizeName(playerName,Object.keys(r.users).length+1);r.users[socket.id]={name,role:0};
    let assignedColor=0;
    if(mode==='bot_vs_bot'){r.spectators.add(socket.id);activateBotVsBotMode(r,400,normalizeBoardSize(boardSize,9));}
    else {assignedColor=team===0?0:[1,2].includes(team)?team:r.teams[1].members.size<=r.teams[2].members.size?1:2;
      r.users[socket.id].role=assignedColor;if(assignedColor===0)r.spectators.add(socket.id);else r.teams[assignedColor].members.add(socket.id);
      if(mode==='vs_bot'&&assignedColor){const bot=other(assignedColor);r.users[REALTIME_BOT_ID]={name:'🤖 CPUボット',role:bot};r.teams[bot].members.add(REALTIME_BOT_ID);}
    }
    socket.emit('assigned',{color:assignedColor,myName:name,room:serializeRoomSnapshot(r)});broadcastRoomStatus(roomId);
  });
  socket.on('updateName',name=>{const r=rooms[socket.roomId];if(!r||!r.users[socket.id])return;r.users[socket.id].name=sanitizeName(name,1);broadcastRoomStatus(socket.roomId);});
  socket.on('switchRole',target=>{const r=rooms[socket.roomId];if(!r||!r.users[socket.id])return;
    const role=[1,2].includes(target)?target:0;removeFromAllRoles(r,socket.id);r.users[socket.id].role=role;
    if(!role)r.spectators.add(socket.id);else{r.botMatch.enabled=false;clearBotVsBotSeats(r);r.teams[role].members.add(socket.id);}
    socket.emit('assigned',{color:role,myName:r.users[socket.id].name,room:serializeRoomSnapshot(r)});broadcastRoomStatus(socket.roomId);
  });
  socket.on('toggleBot',()=>{const r=rooms[socket.roomId];if(!r)return;
    if(r.teams[1].members.has(REALTIME_BOT_ID)||r.teams[2].members.has(REALTIME_BOT_ID)){r.teams[1].members.delete(REALTIME_BOT_ID);r.teams[2].members.delete(REALTIME_BOT_ID);delete r.users[REALTIME_BOT_ID];}
    else{const bot=getSocketTeam(r,socket.id)===1?2:1;r.users[REALTIME_BOT_ID]={name:'🤖 CPUボット',role:bot};r.teams[bot].members.add(REALTIME_BOT_ID);}
    broadcastRoomStatus(socket.roomId);
  });
  socket.on('playMove',({x,y}={})=>{const r=rooms[socket.roomId];if(!r||r.finished||r.botMatch.enabled)return;
    const color=getSocketTeam(r,socket.id);if(!color||r.teams[color].stamina<1)return;
    const sim=simulateBoardMove(r.board,r.boardSize,x,y,color,r.recentBoards);if(!sim)return;
    const name=r.users[socket.id]?.name||'プレイヤー';r.consecutivePasses=0;
    r.teams[color].stamina--;r.teams[color].lastPlayTime=Date.now();r.teams[color].isGenki=false;
    r.recentBoards.push(boardKey(r.board));r.board=sim.nextBoard;r.captures[color]+=sim.capturedCount;
    r.lastMoves[color]={x,y};r.lastActors[color]=name;
    io.to(socket.roomId).emit('boardUpdated',{...serializeRoomSnapshot(r),capturedCount:sim.capturedCount,lastMoveInfo:{color,name,x,y,isPass:false,modelSource:r.lastModelSource}});
    if(!hasAnyLegalMove(r.board,r.boardSize,other(color),r.recentBoards))finishRoomByNoMoves(socket.roomId,other(color));
  });
  socket.on('passMove',()=>{const r=rooms[socket.roomId];if(!r||r.finished||r.botMatch.enabled)return;
    const color=getSocketTeam(r,socket.id);if(!color)return;
    const name=r.users[socket.id]?.name||'プレイヤー';r.consecutivePasses++;r.lastActors[color]=`${name}(パス)`;
    if(r.consecutivePasses>=2)return finishRoomKomi0(socket.roomId,'双方パス（コミ0）');
    io.to(socket.roomId).emit('boardUpdated',{...serializeRoomSnapshot(r),capturedCount:0,lastMoveInfo:{color,name,isPass:true,modelSource:r.lastModelSource}});
  });
  socket.on('recalcDeadStones',({deadKeys=[]}={})=>{const r=rooms[socket.roomId];if(!r||!r.finished)return;
    const valid=new Set();for(const k of Array.isArray(deadKeys)?deadKeys:[]){const [x,y]=String(k).split(',').map(Number);
      if(Number.isInteger(x)&&Number.isInteger(y)&&x>=0&&y>=0&&x<r.boardSize&&y<r.boardSize&&r.board[y][x])valid.add(key(x,y));
    }r.deadKeys=[...valid];r.score=calcAreaScoreKomi0(r.board,r.boardSize,valid);io.to(socket.roomId).emit('deadStonesUpdated',{deadKeys:r.deadKeys,score:r.score});
  });
  socket.on('startBotVsBot',({intervalMs=400,boardSize=null}={})=>{const r=rooms[socket.roomId];if(!r)return;
    activateBotVsBotMode(r,intervalMs,boardSize||r.boardSize);
    io.to(socket.roomId).emit('boardUpdated',{...serializeRoomSnapshot(r),capturedCount:0,lastMoveInfo:{color:1,name:`AI同士対局（${r.boardSize}路盤）を開始`,isPass:false,modelSource:r.lastModelSource}});broadcastRoomStatus(socket.roomId);
  });
  socket.on('setBotMatchPaused',({paused}={})=>{const r=rooms[socket.roomId];if(!r||!r.botMatch.enabled)return;r.botMatch.paused=Boolean(paused);broadcastRoomStatus(socket.roomId);});
  socket.on('setBotMatchSpeed',({intervalMs}={})=>{const r=rooms[socket.roomId];if(!r)return;r.botMatch.intervalMs=Math.max(200,Math.min(2000,Number(intervalMs)||400));broadcastRoomStatus(socket.roomId);});
  for(const event of ['resetGame','rematchGame'])socket.on(event,()=>{const r=rooms[socket.roomId];if(!r)return;
    r.botMatch.enabled=false;r.botMatch.paused=false;clearBotVsBotSeats(r);resetRoomBoard(r);
    io.to(socket.roomId).emit('boardUpdated',{...serializeRoomSnapshot(r),capturedCount:0});broadcastRoomStatus(socket.roomId);
  });
  socket.on('cardJoinRoom',({roomId,playerName,preferredRole='auto',settings={}}={})=>{
    if(typeof roomId!=='string'||!roomId)return;
    if(socket.cardRoomId&&socket.cardRoomId!==roomId)socket.leave(`card_${socket.cardRoomId}`);
    socket.join(`card_${roomId}`);socket.cardRoomId=roomId;
    if(!cardRooms[roomId])cardRooms[roomId]=createCardRoom(settings);
    const r=cardRooms[roomId];if(r.seats[1]===socket.id)r.seats[1]=null;if(r.seats[2]===socket.id)r.seats[2]=null;r.spectators.delete(socket.id);
    let role=0;if((preferredRole===1||preferredRole==='auto')&&!r.seats[1]){r.seats[1]=socket.id;role=1;}
    else if((preferredRole===2||preferredRole==='auto')&&!r.seats[2]){r.seats[2]=socket.id;role=2;}else r.spectators.add(socket.id);
    const name=sanitizeName(playerName,Object.keys(r.users).length+1);r.users[socket.id]={name,role};socket.emit('cardAssigned',{role,myName:name});broadcastCardState(roomId);
  });
  socket.on('cardSwitchRole',target=>{const r=cardRooms[socket.cardRoomId];if(!r)return;const role=[1,2].includes(target)?target:0;
    if(role&&r.seats[role]&&r.seats[role]!==socket.id&&!isCardBotId(r.seats[role]))return socket.emit('cardError',`${role===1?'黒':'白'}の席は埋まっています`);
    if(r.seats[1]===socket.id)r.seats[1]=null;if(r.seats[2]===socket.id)r.seats[2]=null;r.spectators.delete(socket.id);
    if(role){clearCardBotSeats(r);r.seats[role]=socket.id;}else r.spectators.add(socket.id);
    if(r.users[socket.id])r.users[socket.id].role=role;
    socket.emit('cardAssigned',{role,myName:r.users[socket.id]?.name||'プレイヤー'});broadcastCardState(socket.cardRoomId);
  });
  socket.on('cardToggleBot',()=>{const r=cardRooms[socket.cardRoomId];if(!r)return;
    if(isCardBotId(r.seats[1])||isCardBotId(r.seats[2])){clearCardBotSeats(r);return broadcastCardState(socket.cardRoomId,'cardToast','🤖 CPUボットを解除しました');}
    const seat=!r.seats[2]?2:!r.seats[1]?1:0;if(!seat)return socket.emit('cardError','空いている席がありません');
    r.seats[seat]=CARD_BOT_ID;r.users[CARD_BOT_ID]={name:'🤖 CPUボット',role:seat};broadcastCardState(socket.cardRoomId,'cardToast',`🤖 ${seat===1?'黒':'白'}番にCPUボットを追加しました`);
  });
  socket.on('cardStartBotVsBot',({boardSize=19}={})=>{const r=cardRooms[socket.cardRoomId];if(!r)return;
    activateCardBotVsBot(r,normalizeBoardSize(boardSize));broadcastCardState(socket.cardRoomId,'cardToast',`🤖 カード123碁 AI同士対局（${r.settings.boardSize}路）を開始`);
  });
  socket.on('cardStopBotVsBot',()=>{const r=cardRooms[socket.cardRoomId];if(!r)return;clearCardBotSeats(r);broadcastCardState(socket.cardRoomId,'cardToast','AI同士対局を停止しました');});
  socket.on('cardSelectNumber',slot=>{const r=cardRooms[socket.cardRoomId];if(!r||r.gameOver)return;
    const color=r.seats[1]===socket.id?1:r.seats[2]===socket.id?2:0;
    if(!color||color!==r.currentTurn||r.selectedCardIndex!==null||![0,1,2].includes(slot))return;
    const val=r.hands[color][slot];r.selectedCardIndex=slot;r.remainingMoves=val;r.hands[color][slot]=NEXT_CARD_MAP[val];broadcastCardState(socket.cardRoomId,'cardSound',{type:'beep'});
  });
  socket.on('cardPlayMove',({x,y}={})=>{const r=cardRooms[socket.cardRoomId];if(!r||r.gameOver)return;
    const color=r.seats[1]===socket.id?1:r.seats[2]===socket.id?2:0;if(!color||color!==r.currentTurn||r.remainingMoves<=0)return;
    const sim=simulateBoardMove(r.board,r.settings.boardSize,x,y,color,r.recentBoards);if(!sim)return socket.emit('cardError','着手できない場所です');
    r.recentBoards.push(boardKey(r.board));r.board=sim.nextBoard;r.captures[color]+=sim.capturedCount;
    r.lastMoves[color]={x,y};r.turnMoves.push({x,y});r.remainingMoves--;
    io.to(`card_${socket.cardRoomId}`).emit('cardSound',{type:'stone',isCapture:sim.capturedCount>0});
    if(r.remainingMoves<=0)endCardTurnServer(socket.cardRoomId,false);else broadcastCardState(socket.cardRoomId);
  });
  socket.on('cardPass',()=>{const r=cardRooms[socket.cardRoomId];if(!r||r.gameOver)return;const color=r.seats[1]===socket.id?1:r.seats[2]===socket.id?2:0;if(color===r.currentTurn)endCardTurnServer(socket.cardRoomId,true);});
  socket.on('cardNewGame',settings=>{const r=cardRooms[socket.cardRoomId];if(!r)return;
    const fresh=createCardRoom(settings||r.settings);fresh.seats={...r.seats};fresh.spectators=new Set(r.spectators);fresh.users={...r.users};cardRooms[socket.cardRoomId]=fresh;broadcastCardState(socket.cardRoomId,'cardToast','新しい対局を開始しました');
  });
  socket.on('disconnect',()=>{const r=rooms[socket.roomId];if(r){removeFromAllRoles(r,socket.id);delete r.users[socket.id];broadcastRoomStatus(socket.roomId);}
    const c=cardRooms[socket.cardRoomId];if(c){if(c.seats[1]===socket.id)c.seats[1]=null;if(c.seats[2]===socket.id)c.seats[2]=null;c.spectators.delete(socket.id);delete c.users[socket.id];broadcastCardState(socket.cardRoomId);}
  });
});
const PORT=Number(process.env.PORT)||3000;
server.listen(PORT,'0.0.0.0',()=>console.log(`Server running on port ${PORT}`));
