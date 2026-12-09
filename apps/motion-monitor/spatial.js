// A planar homography from four correspondences; a fifth is held out for validation.
// Coordinates are always source-image pixels, never CSS pixels.
(() => {
  'use strict';
  const dvs = document.getElementById('dvsView');
  const camera = document.getElementById('cam');
  const overlay = document.getElementById('spatialOverlay');
  const status = document.getElementById('cal-status');
  const result = document.getElementById('spatial-result');
  const key = 'motion-lab-planar-calibration-v1';
  let points = [], pending = null, active = null, calibrating = false;
  let originalDvs = null, collecting = false, cancelRequested = false;
  let autoRunning = false, autoCancelled = false, markerRunning = false, markerCancelled = false;

  function solve(matrix, rhs) {
    const n = rhs.length, a = matrix.map((row, i) => [...row, rhs[i]]);
    for (let c = 0; c < n; c++) {
      let pivot = c;
      for (let r = c + 1; r < n; r++) if (Math.abs(a[r][c]) > Math.abs(a[pivot][c])) pivot = r;
      if (Math.abs(a[pivot][c]) < 1e-9) throw Error('점이 일직선이거나 너무 가까워 계산할 수 없습니다.');
      [a[c], a[pivot]] = [a[pivot], a[c]];
      const d = a[c][c];
      for (let j = c; j <= n; j++) a[c][j] /= d;
      for (let r = 0; r < n; r++) if (r !== c) {
        const v = a[r][c];
        for (let j = c; j <= n; j++) a[r][j] -= v * a[c][j];
      }
    }
    return a.map(row => row[n]);
  }
  function fit(pairs) {
    const a = [], b = [];
    for (const {src, dst} of pairs) {
      // Normalize coordinates to [0,1] to improve numerical conditioning.
      const x = src[0] / 960, y = src[1] / 720, u = dst[0] / 640, v = dst[1] / 480;
      a.push([x,y,1,0,0,0,-u*x,-u*y], [0,0,0,x,y,1,-v*x,-v*y]);
      b.push(u,v);
    }
    return [...solve(a,b), 1];
  }
  function fitLeastSquares(pairs) {
    const normal=Array.from({length:8},()=>Array(8).fill(0)), rhs=Array(8).fill(0);
    for(const {src,dst} of pairs) {
      const x=src[0]/960,y=src[1]/720,u=dst[0]/640,v=dst[1]/480;
      for(const [row,value] of [[[x,y,1,0,0,0,-u*x,-u*y],u],[[0,0,0,x,y,1,-v*x,-v*y],v]]) {
        for(let i=0;i<8;i++){rhs[i]+=row[i]*value;for(let j=0;j<8;j++)normal[i][j]+=row[i]*row[j];}
      }
    }
    return [...solve(normal,rhs),1];
  }
  function project(h, x, y) {
    x /= 960; y /= 720;
    const z = h[6]*x + h[7]*y + h[8];
    if (!Number.isFinite(z) || Math.abs(z) < 1e-6) return null;
    const u = (h[0]*x+h[1]*y+h[2])/z*640, v = (h[3]*x+h[4]*y+h[5])/z*480;
    return Number.isFinite(u) && Number.isFinite(v) ? [u,v] : null;
  }
  function hull(points) {
    const p = points.map(x => x.src).sort((a,b) => a[0]-b[0] || a[1]-b[1]);
    const cross = (o,a,b) => (a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0]);
    const lower = [], upper = [];
    for (const v of p) { while (lower.length >= 2 && cross(lower.at(-2),lower.at(-1),v) <= 0) lower.pop(); lower.push(v); }
    for (const v of [...p].reverse()) { while (upper.length >= 2 && cross(upper.at(-2),upper.at(-1),v) <= 0) upper.pop(); upper.push(v); }
    return lower.slice(0,-1).concat(upper.slice(0,-1));
  }
  function inside(p, poly) {
    let answer = false;
    for (let i=0,j=poly.length-1;i<poly.length;j=i++) {
      const [xi,yi]=poly[i], [xj,yj]=poly[j];
      if ((yi>p[1]) !== (yj>p[1]) && p[0] < (xj-xi)*(p[1]-yi)/(yj-yi)+xi) answer=!answer;
    }
    return answer;
  }
  function coords(event, element, width, height) {
    const r=element.getBoundingClientRect();
    return [(event.clientX-r.left)*width/r.width,(event.clientY-r.top)*height/r.height];
  }
  function dot(ctx, point, text) {
    ctx.beginPath(); ctx.arc(point[0],point[1],8,0,Math.PI*2); ctx.fillStyle='#00e5a4';ctx.fill();
    ctx.fillStyle='#00120e';ctx.font='bold 16px sans-serif';ctx.fillText(text,point[0]+10,point[1]-8);
  }
  function showPoints() {
    const dc=dvs.getContext('2d'), cc=overlay.getContext('2d');
    if (originalDvs) dc.putImageData(originalDvs,0,0);
    cc.clearRect(0,0,640,480);
    points.forEach((p,i) => {dot(dc,p.src,String(i+1));dot(cc,p.dst,String(i+1));});
    if (pending) dot(dc,pending,String(points.length+1));
  }
  // Track a single compact moving region in each modality. Large, fragmented,
  // or weak responses are deliberately rejected rather than guessed.
  function component(mask, width, height, minSize, maxFraction) {
    const seen=new Uint8Array(mask.length), queue=new Int32Array(mask.length);
    let best=null;
    for(let i=0;i<mask.length;i++) {
      if(!mask[i] || seen[i]) continue;
      let head=0,tail=0,sx=0,sy=0;queue[tail++]=i;seen[i]=1;
      while(head<tail) {
        const index=queue[head++],x=index%width,y=Math.floor(index/width);sx+=x;sy+=y;
        for(let dy=-1;dy<=1;dy++) for(let dx=-1;dx<=1;dx++) {
          const xx=x+dx,yy=y+dy;
          if(xx<0||xx>=width||yy<0||yy>=height)continue;
          const n=yy*width+xx;
          if(mask[n]&&!seen[n]){seen[n]=1;queue[tail++]=n;}
        }
      }
      if(tail>=minSize && tail<=mask.length*maxFraction && (!best||tail>best.size))
        best={x:sx/tail,y:sy/tail,size:tail};
    }
    return best;
  }
  function eventGrid(packed) {
    const grid=new Uint8Array(60*45);
    for(let gy=0;gy<45;gy++) for(let gx=0;gx<60;gx++) {
      let sum=0;
      for(let dy=2;dy<16;dy+=4) for(let dx=2;dx<16;dx+=4) {
        const i=(gy*16+dy)*960+gx*16+dx, v=(packed[i>>2]>>((i&3)*2))&3;
        if(v===1||v===2)sum++;
      }
      grid[gy*60+gx]=sum;
    }
    return grid;
  }
  function extractTracks(frames) {
    const baseline=new Uint8Array(60*45);
    for(let i=0;i<baseline.length;i++) {
      const sorted=frames.map(f=>f.event[i]).sort((a,b)=>a-b);
      baseline[i]=sorted[Math.floor(sorted.length/2)];
    }
    const pairs=[];
    for(let i=1;i<frames.length;i++) {
      const emask=new Uint8Array(60*45), cmask=new Uint8Array(80*60);
      for(let j=0;j<emask.length;j++) if(frames[i].event[j]>=baseline[j]+3)emask[j]=1;
      for(let j=0;j<cmask.length;j++) if(Math.abs(frames[i].gray[j]-frames[i-1].gray[j])>=22)cmask[j]=1;
      const e=component(emask,60,45,4,.18), c=component(cmask,80,60,8,.25);
      if(e&&c)pairs.push({src:[(e.x+.5)*16,(e.y+.5)*16],dst:[(c.x+.5)*8,(c.y+.5)*8],time:frames[i].time});
    }
    return pairs;
  }
  function percentile(values, fraction) {
    const a=[...values].sort((x,y)=>x-y);
    if(fraction===.5 && a.length%2===0)return (a[a.length/2-1]+a[a.length/2])/2;
    return a[Math.max(0,Math.min(a.length-1,Math.ceil(a.length*fraction)-1))];
  }
  function estimateAuto(pairs) {
    if(pairs.length<20)throw Error('두 영상에서 같은 움직임을 충분히 찾지 못했습니다.');
    const range=(arr,k)=>Math.max(...arr.map(p=>p[k]))-Math.min(...arr.map(p=>p[k]));
    if(range(pairs.map(p=>p.src),0)<180 || range(pairs.map(p=>p.src),1)<120 ||
       range(pairs.map(p=>p.dst),0)<70 || range(pairs.map(p=>p.dst),1)<50)
      throw Error('움직인 범위가 좁습니다. 화면의 여러 위치로 움직여 주세요.');
    // Every fifth observation is held out by time; it never selects the model.
    const train=pairs.filter((_,i)=>i%5!==0), test=pairs.filter((_,i)=>i%5===0);
    let best=null;
    for(let attempt=0;attempt<450;attempt++) {
      const indices=new Set();while(indices.size<4)indices.add(Math.floor(Math.random()*train.length));
      const chosen=[...indices].map(i=>train[i]);
      try {
        const poly=hull(chosen);
        if(poly.length!==4)continue;
        const h=fit(chosen);
        const errors=train.map(p=>{const q=project(h,...p.src);return q?Math.hypot(q[0]-p.dst[0],q[1]-p.dst[1]):Infinity;});
        const inliers=errors.filter(e=>e<=18).length, median=percentile(errors,.5);
        if(!best||inliers>best.inliers||(inliers===best.inliers&&median<best.median))best={h,errors,inliers,median};
      } catch (_) { /* Degenerate points cannot define a homography. */ }
    }
    if(!best || best.inliers < Math.max(12,Math.ceil(train.length*.75)))
      throw Error('두 영상의 움직임이 일관되게 일치하지 않습니다. 기존 보정은 유지됩니다.');
    const inliers=train.filter((_,i)=>best.errors[i]<=18), polygon=hull(inliers);
    if(polygon.length<3)throw Error('보정 영역을 계산할 수 없습니다.');
    const area=Math.abs(polygon.reduce((s,p,i)=>s+p[0]*polygon[(i+1)%polygon.length][1]-polygon[(i+1)%polygon.length][0]*p[1],0))/2;
    if(area<960*720*.025)throw Error('검증된 보정 영역이 너무 작습니다.');
    if(range(inliers.map(p=>p.src),0)<180 || range(inliers.map(p=>p.src),1)<120 ||
       range(inliers.map(p=>p.dst),0)<70 || range(inliers.map(p=>p.dst),1)<50)
      throw Error('일치한 움직임의 범위가 너무 좁습니다.');
    const h=fitLeastSquares(inliers);
    if(polygon.some(p=>{const q=project(h,...p);return !q||q[0]<-32||q[0]>672||q[1]<-24||q[1]>504;}))
      throw Error('보정 결과가 카메라 범위를 벗어났습니다.');
    if(test.filter(p=>inside(p.src,polygon)).length < Math.ceil(test.length*.7))
      throw Error('검증점이 보정 범위를 벗어났습니다.');
    const errors=test.map(p=>{const q=project(h,...p.src);return q?Math.hypot(q[0]-p.dst[0],q[1]-p.dst[1]):Infinity;});
    const median=percentile(errors,.5), p90=percentile(errors,.9);
    if(test.length<4 || median>12 || p90>22)
      throw Error(`별도 검증 실패 (중앙값 ${median.toFixed(1)}px, 90% ${p90.toFixed(1)}px).`);
    return {h,polygon,error:median,validation_p90:p90,validation_count:test.length,
            inliers:best.inliers, pairs:pairs.length, method:'motion-auto-v1',version:1};
  }
  document.getElementById('cal-auto').onclick=async()=>{
    if(autoRunning||markerRunning||collecting||calibrating)return;
    if(!window.motionCamera?.status?.camera_on || !window.motionDvs || window.motionDvs.metadata.state!=='live') {
      status.textContent='두 카메라가 연결된 뒤 다시 시도하세요.';return;
    }
    autoRunning=true;autoCancelled=false;document.getElementById('cal-auto').disabled=true;
    const frames=[], canvas=document.createElement('canvas');canvas.width=80;canvas.height=60;
    const ctx=canvas.getContext('2d',{willReadFrequently:true}), end=performance.now()+16000;
    let lastId=null;
    try {
      while(performance.now()<end) {
        if(autoCancelled)throw Error('자동 보정이 취소되었습니다.');
        const begin=performance.now(), response=await fetch('/camera?t='+Date.now(),{cache:'no-store'});
        if(!response.ok)throw Error('카메라 영상을 가져오지 못했습니다.');
        const bitmap=await createImageBitmap(await response.blob());ctx.drawImage(bitmap,0,0,80,60);bitmap.close();
        const d=window.motionDvs, now=performance.now();
        if(!d || d.metadata.state!=='live' || d.metadata.last_good_age>=3 || now-d.received>400 || now-begin>500)
          throw Error('영상 수신이 늦거나 끊겼습니다.');
        if(d.metadata.snapshot_id!==lastId) {
          const rgba=ctx.getImageData(0,0,80,60).data,gray=new Uint8Array(80*60);
          for(let i=0;i<gray.length;i++)gray[i]=Math.round(.299*rgba[i*4]+.587*rgba[i*4+1]+.114*rgba[i*4+2]);
          frames.push({event:eventGrid(d.packed),gray,time:now});lastId=d.metadata.snapshot_id;
        }
        status.textContent=`자동 보정 중 · ${Math.max(0,Math.ceil((end-now)/1000))}초 남음`;
        await new Promise(resolve=>setTimeout(resolve,Math.max(0,200-(performance.now()-begin))));
      }
      if(frames.length<40)throw Error('새 영상이 충분하지 않습니다.');
      status.textContent='움직임을 비교하고 검증하는 중입니다.';
      await new Promise(resolve=>setTimeout(resolve,0));
      const pairs=extractTracks(frames), candidate=estimateAuto(pairs);
      if(autoCancelled)throw Error('자동 보정이 취소되었습니다.');
      active=candidate;localStorage.setItem(key,JSON.stringify(active));
      document.getElementById('cal-export').textContent=JSON.stringify(active);
      status.textContent=`자동 보정 적용 · 검증 중앙값 ${candidate.error.toFixed(1)}px (${candidate.validation_count}개)`;
    } catch(e) {
      status.textContent=`자동 보정 실패: ${e.message} 기존 보정은 유지됩니다.`;
    } finally {autoRunning=false;document.getElementById('cal-auto').disabled=false;}
  };
  document.getElementById('cal-marker').onclick=async()=>{
    if(markerRunning||autoRunning||collecting||calibrating)return;
    if(!window.motionCamera?.status?.camera_on || !window.motionDvs || window.motionDvs.metadata.state!=='live') {
      status.textContent='두 카메라가 연결된 뒤 다시 시도하세요.';return;
    }
    markerRunning=true;markerCancelled=false;document.getElementById('cal-marker').disabled=true;
    const started=performance.now();
    const timer=setInterval(()=>{
      if(!markerCancelled)status.textContent=`표식 보정 중 · ${Math.max(0,Math.ceil(20-(performance.now()-started)/1000))}초 남음`;
    },250);
    try {
      const response=await fetch('/calibrate-marker',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});
      const payload=await response.json();
      if(markerCancelled)throw Error('보정이 취소되었습니다.');
      if(!response.ok||!payload.ok)throw Error(payload.error||'표식 보정을 완료하지 못했습니다.');
      const candidate=payload.calibration;
      if(candidate?.version!==1 || !Array.isArray(candidate.h) || candidate.h.length!==9 ||
         !candidate.h.every(Number.isFinite) || !Array.isArray(candidate.polygon) || candidate.polygon.length<3 ||
         !Number.isFinite(candidate.error) || !Number.isFinite(candidate.validation_p90))
        throw Error('보정 결과의 형식이 올바르지 않습니다.');
      active=candidate;localStorage.setItem(key,JSON.stringify(active));
      document.getElementById('cal-export').textContent=JSON.stringify(active);
      status.textContent=`표식 보정 적용 · 검증 중앙값 ${candidate.error.toFixed(1)}px (${candidate.validation_count}개). 시야가 바뀌면 다시 보정하세요.`;
    } catch(e) {
      status.textContent=`표식 보정 실패: ${e.message} 기존 보정은 유지됩니다.`;
    } finally {clearInterval(timer);markerRunning=false;document.getElementById('cal-marker').disabled=false;}
  };
  document.getElementById('cal-previous').onclick=async()=>{
    if(active || autoRunning || markerRunning || collecting || calibrating) {
      status.textContent='현재 보정이 있습니다. 먼저 확인하거나 지운 뒤 불러오세요.';return;
    }
    try {
      const response=await fetch('/calibration',{cache:'no-store'});
      if(!response.ok)throw Error('이전 보정 파일이 없습니다.');
      const saved=await response.json();
      if(saved?.version!==1 || !Array.isArray(saved.h) || saved.h.length!==9 ||
         !saved.h.every(Number.isFinite) || !Array.isArray(saved.polygon) || saved.polygon.length<3 ||
         !saved.polygon.every(p=>Array.isArray(p)&&p.length===2&&p.every(Number.isFinite)) ||
         !Number.isFinite(saved.error))throw Error('이전 보정 파일의 형식이 올바르지 않습니다.');
      active={...saved,method:'previous-manual'};localStorage.setItem(key,JSON.stringify(active));
      document.getElementById('cal-export').textContent=JSON.stringify(active);
      status.textContent=`이전 보정 적용 · 당시 검증 오차 ${saved.error.toFixed(1)}px. 현재 시야가 같을 때만 사용하세요.`;
    } catch(e) {status.textContent=`불러오기 실패: ${e.message}`;}
  };
  function finish() {
    try {
      const h=fit(points.slice(0,4)), polygon=hull(points.slice(0,4));
      const area=Math.abs(polygon.reduce((sum,p,i)=>sum+p[0]*polygon[(i+1)%polygon.length][1]-polygon[(i+1)%polygon.length][0]*p[1],0))/2;
      if (polygon.length!==4 || area<960*720*0.02) throw Error('처음 네 점을 넓은 영역의 서로 다른 모서리에 찍으세요.');
      if (!inside(points[4].src,polygon)) throw Error('검증점은 처음 네 점이 둘러싼 영역 안에 찍으세요.');
      const estimate=project(h,...points[4].src);
      if (!estimate) throw Error('투영을 계산하지 못했습니다.');
      const error=Math.hypot(estimate[0]-points[4].dst[0],estimate[1]-points[4].dst[1]);
      if (error>25) throw Error(`검증 오차 ${error.toFixed(1)}px: 25px 이하가 되도록 다시 보정하세요.`);
      active={h,polygon,error,points,version:1};
      localStorage.setItem(key,JSON.stringify(active)); document.getElementById('cal-export').textContent=JSON.stringify(active);
      calibrating=false;window.calibrationFreeze=false;
      status.textContent=`보정 적용 · 독립 검증점 오차 ${error.toFixed(1)}px (640×480 기준). 카메라를 움직이면 다시 보정하세요.`;
    } catch (e) { status.textContent=`보정 실패: ${e.message} 마지막 점을 취소하거나 다시 시작하세요.`; }
  }
  document.getElementById('cal-start').onclick=async()=>{
    if (collecting || markerRunning || autoRunning) return;
    if (!window.motionDvs || !window.motionCamera?.status?.camera_on || !camera.complete || !camera.naturalWidth) {
      status.textContent='두 카메라의 영상이 모두 표시된 뒤 시작하세요.';return;
    }
    if (window.motionDvs.metadata.state!=='live' || window.motionDvs.metadata.last_good_age>=3 || performance.now()-window.motionDvs.received>2000) {
      status.textContent='DVS 수신이 정상일 때만 보정할 수 있습니다.';return;
    }
    collecting=true;cancelRequested=false;calibrating=false;window.calibrationFreeze=false;points=[];pending=null;
    document.getElementById('cal-start').disabled=true;
    result.textContent='기준면 영상을 수집하는 동안 상자를 천천히 흔들어 주세요.';
    const hits = new Uint8Array(960*720), seen = new Set();
    const end = performance.now()+3000;
    try {
      while(performance.now()<end) {
        if(cancelRequested) throw Error('보정 취소됨');
        const frame=window.motionDvs;
        if(!frame || performance.now()-frame.received>1000 || frame.metadata.state!=='live' || frame.metadata.last_good_age>=3)
          throw Error('DVS 수신이 멈췄습니다.');
        const id=`${frame.metadata.session_pid}:${frame.metadata.snapshot_id}`;
        if(!seen.has(id)) {
          seen.add(id);
          const packed=frame.packed;
          for(let i=0;i<960*720;i++) {
            const v=(packed[i>>2]>>((i&3)*2))&3;
            if((v===1||v===2) && hits[i]<255) hits[i]++;
          }
        }
        status.textContent=`기준면 수집 중: ${Math.max(0,(end-performance.now())/1000).toFixed(1)}초 · 상자를 천천히 흔들어 주세요.`;
        await new Promise(resolve=>setTimeout(resolve,100));
      }
      if(seen.size<5)throw Error('새 프레임이 충분하지 않습니다.');
      if(!window.motionCamera?.status?.camera_on || performance.now()-window.motionCamera.received>2500)
        throw Error('일반 카메라가 응답하지 않습니다.');
      window.calibrationFreeze=true;calibrating=true;
      const ctx=dvs.getContext('2d'), image=ctx.createImageData(960,720);
      for(let i=0;i<hits.length;i++) {
        const v=hits[i]>=3 ? 255 : 25, j=4*i;
        image.data[j]=image.data[j+1]=image.data[j+2]=v;image.data[j+3]=255;
      }
      ctx.putImageData(image,0,0);originalDvs=image;
      status.textContent=`${seen.size}개 프레임 누적 · 1/5: 왼쪽 DVS 영상의 기준점을 클릭하세요.`;
      result.textContent='보정 중에는 분석이 일시 정지됩니다.';showPoints();
    } catch(e) { status.textContent=cancelRequested?'보정 취소 · 실시간 영상 재개':`보정 준비 실패: ${e.message}`;window.calibrationFreeze=false; }
    finally {collecting=false;document.getElementById('cal-start').disabled=false;}
  };
  dvs.onclick=(e)=>{if(!calibrating || pending || points.length>=5)return; pending=coords(e,dvs,960,720);showPoints();status.textContent=`${points.length+1}/5: 오른쪽 일반 카메라에서 같은 점을 클릭하세요.`;};
  camera.onclick=(e)=>{if(!calibrating || !pending || points.length>=5)return;points.push({src:pending,dst:coords(e,camera,640,480)});pending=null;showPoints();if(points.length===5)finish();else status.textContent=`${points.length+1}/5: 왼쪽 DVS 영상에서 다음 기준점을 클릭하세요.`;};
  document.getElementById('cal-undo').onclick=()=>{if(!calibrating)return;if(pending)pending=null;else points.pop();showPoints();status.textContent=`${points.length+1}/5: 왼쪽 DVS 영상을 클릭하세요.`;};
  document.getElementById('cal-cancel').onclick=()=>{markerCancelled=true;autoCancelled=true;cancelRequested=true;calibrating=false;pending=null;points=[];window.calibrationFreeze=false;overlay.getContext('2d').clearRect(0,0,640,480);status.textContent=markerRunning?'취소 요청됨 · 수집이 끝나면 결과를 버립니다.':active?'보정 취소 · 기존 보정 유지':'보정 취소 · 실시간 영상 재개';result.textContent=active?'기존 보정으로 분석을 계속합니다.':'보정 후 겹치는 영역을 분석합니다.';};
  document.getElementById('cal-clear').onclick=()=>{markerCancelled=true;autoCancelled=true;cancelRequested=true;active=null;points=[];pending=null;calibrating=false;window.calibrationFreeze=false;localStorage.removeItem(key);document.getElementById('cal-export').textContent='보정 없음';overlay.getContext('2d').clearRect(0,0,640,480);status.textContent='보정되지 않음';result.textContent='보정 후 겹치는 영역을 분석합니다.';};
  try {
    const saved=JSON.parse(localStorage.getItem(key));
    if(saved?.version===1 && Array.isArray(saved.h) && saved.h.length===9 && saved.h.every(Number.isFinite) && saved.polygon?.length>=3) {
      active=saved; document.getElementById('cal-export').textContent=JSON.stringify(active); status.textContent=`저장된 평면 보정 · 검증점 오차 ${saved.error.toFixed(1)}px. 카메라를 움직였다면 다시 보정하세요.`;
    }
  } catch (_) { status.textContent='저장된 보정을 읽지 못했습니다. 원본 데이터는 유지됩니다.'; }

  function analyse() {
    if (!active || calibrating) return;
    const d=window.motionDvs, c=window.motionCamera, now=performance.now();
    const ctx=overlay.getContext('2d');ctx.clearRect(0,0,640,480);
    if(!d || !c || now-d.received>1500 || now-c.received>2500 || d.metadata.state!=='live' || d.metadata.last_good_age>=3 || !c.status.camera_on) {
      result.textContent='두 카메라의 영상을 기다리는 중입니다.';return;
    }
    let projected=0;
    const showOverlay=document.getElementById('show-overlay').checked;
    ctx.fillStyle='rgba(255, 209, 80, 0.75)';
    // Sampling reduces work; the result is not an event count or a calibrated motion score.
    for(let y=0;y<720;y+=4) for(let x=0;x<960;x+=4) {
      const idx=y*960+x, value=(d.packed[idx>>2]>>((idx&3)*2))&3;
      if(value!==1 && value!==2) continue;
      if(!inside([x,y],active.polygon)) continue;
      const p=project(active.h,x,y);if(!p || p[0]<0 || p[0]>=640 || p[1]<0 || p[1]>=480)continue;
      projected++;
      if(showOverlay)ctx.fillRect(p[0],p[1],2,2);
    }
    result.textContent=`보정 영역의 변화 샘플 ${projected.toLocaleString()}개 · 4픽셀 간격으로 샘플링`;
  }
  setInterval(analyse,500);
  window.MotionLabSpatial = {fit,fitLeastSquares,project,hull,inside,estimateAuto,extractTracks}; // offline checks
})();
