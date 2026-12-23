'use strict';
window.Workbench = (() => {
  const $ = id => document.getElementById(id);
  const number = (v, digits=1) => Number.isFinite(v) ? v.toFixed(digits) : '—';
  const xy = p => p?.map(v => number(v,2)).join(' / ') || '漏检 / 无定位';
  const source = v => ({'rgbd+lidar':'RGB-D+LiDAR','depth+lidar':'Depth+LiDAR','rgb+lidar':'RGB+LiDAR',rgbd:'仅 RGB-D',rgb_only:'仅可见光',lidar_recovery:'LiDAR 补检',lidar_only:'仅雷达',depth_only:'仅深度',missed:'融合漏检'})[v] || v || '—';
  const kind = v => ({person:'行人',cart:'可移动障碍（推车）'})[v] || v;
  function table(id, rows, columns, empty='等待观测结果') {
    const body=$(id); body.replaceChildren();
    for (const data of rows || []) {
      const row=body.insertRow();
      for (const column of columns) row.insertCell().textContent=column(data) ?? '—';
    }
    if (!body.rows.length) { const cell=body.insertRow().insertCell(); cell.colSpan=columns.length; cell.className='empty';cell.textContent=empty; }
  }
  function zones(id, list, detailFn) {
    const bar=$(id); if(!bar)return;
    bar.replaceChildren();
    for (const z of list || []) {
      const pill=document.createElement('span');
      pill.className='zone-pill'+(z.active?' active':(z.visited?' visited':''));
      const extra=detailFn?detailFn(z):'';
      pill.textContent=(z.active?'● ':(z.visited?'✓ ':'○ '))+(z.short_name||z.name)+(extra?' · '+extra:'');
      bar.append(pill);
    }
  }
  function canvas(id, draw) {
    const element=$(id),ctx=element.getContext('2d');
    return (...args) => {
      const w=element.clientWidth,h=element.clientHeight,dpr=Math.min(2,window.devicePixelRatio||1);
      if(!w||!h)return;
      element.width=Math.round(w*dpr);element.height=Math.round(h*dpr);
      ctx.setTransform(dpr,0,0,dpr,0,0);ctx.fillStyle='#0d1721';ctx.fillRect(0,0,w,h);
      draw(ctx,w,h,...args);
    };
  }
  function mount({render, images, redraw}) {
    const env=window.GO2_ENV;let state=null,lastSeq=-1,pending=false,transportError=false;
    if(env){document.title=env.short_title;$('title').textContent=env.title;$('subtitle').textContent=env.subtitle;}
    for(const id of env?.scenes || ['perimeter','building_corridor','building_rooms']){
      const option=document.createElement('option');option.value=id;option.textContent=window.GO2_SCENES[id] || id;$('scene').append(option);
    }
    $('scene').value=env?.default_scene || 'perimeter';
    async function control(action, extra={}) {
      if(pending)return false;pending=true;
      document.querySelectorAll('[data-control]').forEach(b=>b.disabled=true);
      try{
        const r=await fetch('/api/control',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({action,...extra})});
        if(!r.ok)throw Error(await r.text());$('message').textContent='';return true;
      }catch(e){$('message').textContent=e.message;return false;}
      finally{pending=false;document.querySelectorAll('[data-control]').forEach(b=>b.disabled=false);}
    }
    $('scene').onchange=()=>control('scene',{scene:$('scene').value,module:env?.module});
    $('pause').onclick=()=>control(state?.status==='paused'?'resume':'pause');
    for(const id of ['reset','record','view'])if($(id))$(id).onclick=()=>control(id);
    window.addEventListener('resize',()=>redraw?.());
    async function poll(){
      try{
        const r=await fetch('/api/state',{cache:'no-store'});if(!r.ok)throw Error('HTTP '+r.status);
        const s=await r.json();state=s;
        if(transportError){$('message').textContent='';transportError=false;}
        $('status').textContent=({starting:'载入场景中',running:'运行中',paused:'已暂停',error:'运行异常'})[s.status] || s.status || '等待数据';
        if(s.status==='error'){$('message').textContent=s.message||'运行异常';}
        if(s.robot){
          $('scene').value=s.scene;$('pause').textContent=s.status==='paused'?'继续':'暂停';
          $('scenarioTitle').textContent=s.scenario_profile?.title || s.scene_name;
          $('scenarioFocus').textContent=s.scenario_profile?.focus || '';
          $('record').textContent=s.recording?'■ 停止录制并保存':'● 录制实验';$('record').classList.toggle('recording',!!s.recording);
          $('output').textContent=s.output || s.last_output || '录制后保存评测、录像和结构化结果';
          $('runtime').textContent=`${s.engine || 'MuJoCo'} · ${number(s.time)} s · 行程 ${number(s.robot.distance)} m`;
          render(s);
          if(s.seq!==lastSeq){for(const id of images)$(id).src=`/image/${id}.jpg?s=${s.seq}`;lastSeq=s.seq;}
        }
      }catch(e){transportError=true;$('status').textContent='连接异常，正在重试';$('message').textContent=e.message;}
      finally{setTimeout(poll,450);}
    }
    poll();return {control,get state(){return state;},env};
  }
  return {$,number,xy,source,kind,table,zones,canvas,mount};
})();
