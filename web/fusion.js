'use strict';
(() => {
  const {$,number:n,xy,source,kind,table,zones,canvas,mount}=Workbench;
  let lab,angle=.65,pitch=.65,zoom=24,pointer=null;
  const draw=canvas('cloud',(ctx,w,h)=>{
    const s=lab?.state;if(!s?.robot)return;
    const center=s.robot.position;
    function project(p){const x=p[0]-center[0],y=p[1]-center[1],z=p[2]||0;
      const u=Math.cos(angle)*x-Math.sin(angle)*y,v=Math.sin(angle)*x+Math.cos(angle)*y;
      return [w/2+u*w/zoom,h*.62+(v*Math.sin(pitch)-z*Math.cos(pitch))*w/zoom];}
    function line(points,color,width=1){if(!points?.length)return;ctx.strokeStyle=color;ctx.lineWidth=width;ctx.beginPath();points.forEach((p,i)=>{const q=project(p);i?ctx.lineTo(...q):ctx.moveTo(...q);});ctx.stroke();}
    for(let v=-12;v<=12;v+=2){line([[center[0]+v,center[1]-12,0],[center[0]+v,center[1]+12,0]],'#536a802c');line([[center[0]-12,center[1]+v,0],[center[0]+12,center[1]+v,0]],'#536a802c');}
    for(const p of s.point_preview||[]){const [x,y]=project(p);ctx.fillStyle=`hsl(${170-Math.min(1,Math.max(0,p[2]/3))*85} 62% 64%)`;ctx.fillRect(x,y,2,2);}
    const f=s.fusion_eval?.camera_frustum_world;
    if(f?.length===5){for(let i=1;i<=4;i++)line([f[0],f[i]],'#68c7ff',1.5);line([...f.slice(1),f[1]],'#68c7ff',1.5);}
    const origin=[center[0],center[1],0];
    for(const [delta,label,color] of [[[2,0,0],'X','#ff8c8c'],[[0,2,0],'Y','#67dfb6'],[[0,0,2],'Z','#68c7ff']]){
      const end=origin.map((v,i)=>v+delta[i]);line([origin,end],color,2);ctx.fillStyle=color;ctx.font='12px system-ui';ctx.fillText(label,...project(end));
    }
    for(const target of s.fusion_eval?.pre_fusion_targets_3d||[]){const [x,y]=project(target.position);ctx.strokeStyle='#ff8c8c';ctx.lineWidth=1.5;ctx.strokeRect(x-5,y-5,10,10);}
    for(const target of s.fusion_eval?.fused_targets_3d||[]){const [x,y]=project(target.position);ctx.fillStyle='#ffe19d';ctx.beginPath();ctx.arc(x,y,5,0,Math.PI*2);ctx.fill();ctx.fillText(`${kind(target.kind)} ${source(target.source)}`,x+8,y-5);}
    const [rx,ry]=project(center);ctx.fillStyle='#e6eef6';ctx.fillRect(rx-4,ry-4,8,8);
  });
  const cloud=$('cloud');
  cloud.onpointerdown=e=>{pointer=[e.clientX,e.clientY];cloud.setPointerCapture(e.pointerId);};
  cloud.onpointermove=e=>{if(!pointer)return;angle+=(e.clientX-pointer[0])*.008;pitch=Math.max(.1,Math.min(1.45,pitch+(e.clientY-pointer[1])*.008));pointer=[e.clientX,e.clientY];draw();};
  cloud.onpointerup=cloud.onpointercancel=()=>{pointer=null;};
  cloud.addEventListener('wheel',e=>{e.preventDefault();zoom=Math.max(5,Math.min(70,zoom*Math.exp(e.deltaY*.001)));draw();},{passive:false});
  function render(s){
    const e=s.fusion_eval;if(!e)return;const cfg=e.config||{},sync=e.sensor_sync||{};
    $('sync').replaceChildren();for(const [label,key] of [['RGB','rgb_ready'],['Depth','depth_ready'],['LiDAR','lidar_ready']]){const item=document.createElement('span');item.className=sync[key]?'good':'bad';item.textContent=`${label} ${sync[key]?'✓':'缺失'}`;$('sync').append(item);}
    $('syncDetail').textContent=`最大时差 ${n(sync.max_skew_ms,2)} ms · 深度有效 ${n(sync.depth_valid_ratio_pct)}%`;
    $('association').textContent=`${n(e.cross_modal_association_rate_frame_pct)} %`;
    $('associationDetail').textContent=`同帧 ${e.frame_multi_modal} / ${e.frame_localized} 个关联 · 累计 ${n(e.cross_modal_association_rate_pct)}%`;
    $('fusionError').textContent=`${n(e.frame_fusion_error_m,3)} m`;
    $('errorDetail').textContent=`融合均值 ${n(e.mean_fusion_error_m,3)} m · 当前模式 ${n(e.active_mode_error_m,3)} m`;
    $('fovPoints').textContent=(e.fov_lidar_points||0).toLocaleString();
    $('projectionDetail').textContent=`总雷达点 ${e.total_lidar_points} · 深度一致偏差 ${n(e.depth_lidar_median_delta_m,3)} m`;
    $('mode').value=cfg.perception_mode||'fusion';
    for(const id of ['low_light','depth_noise','lidar_sparse'])$(id).checked=!!cfg.degradations?.[id];
    $('activeMode').textContent=cfg.perception_mode_label||source(cfg.perception_mode);
    $('inputCondition').textContent=cfg.active_zone?.name || cfg.active_light_zone || cfg.active_labels?.join(' / ') || '正常光照';
    zones('zoneBar',e.zone_progress,z=>z.visited&&z.fusion_mean_error_m!==null?`融合 ${n(z.fusion_mean_error_m,2)}m`:'');
    const preMode=e.baseline_mode||'rgb_only',preSt=e.frame_mode_stats?.[preMode]||{},fusSt=e.frame_mode_stats?.fusion||{};
    $('preFusionLabel').textContent=`融合前：${source(preMode)}（定位 ${preSt.localized??0} · 漏检 ${preSt.missed_in_fov??0} · 误差 ${n(preSt.mean_error_m,2)} m）`;
    $('compareSummary').textContent=`${cfg.active_zone?.short_name||'当前工况'} · 融合后定位 ${fusSt.localized??0} / 漏检 ${fusSt.missed_in_fov??0} / 误差 ${n(fusSt.mean_error_m,2)} m`;
    $('darkDemo').textContent=cfg.degradations?.low_light&&cfg.perception_mode==='rgb_only'?'切换多源融合对比':'暗光对比演示';
    $('detectionDetail').textContent=`当前模式检测 ${s.detections} 个 · 确认跟踪 ${s.tracks.length} 个 · 融合参考定位 ${e.frame_localized} 个`;
    $('reduction').textContent=e.error_reduction_vs_single_pct===null?'配对样本不足，结合漏检数比较':`同工况误差下降 ${n(e.error_reduction_vs_single_pct)}% · ${e.paired_comparison_samples} 个配对样本`;
    $('modeStats').replaceChildren();
    for(const [mode,label] of [['rgb_only','仅可见光'],['depth_only','仅深度'],['lidar_only','仅雷达'],['fusion','多源融合']]){
      const item=document.createElement('div'),title=document.createElement('small'),value=document.createElement('strong'),detail=document.createElement('small'),st=e.frame_mode_stats?.[mode]||{};
      title.textContent=label;value.textContent=`${n(st.mean_error_m,3)} m`;detail.textContent=`定位 ${st.localized??0} · 视场内漏检 ${st.missed_in_fov??0}`;item.append(title,value,detail);$('modeStats').append(item);
    }
    const estimate=(p,err)=>`${xy(p)}${p?' m / '+n(err,3)+' m':''}`;
    table('comparisonRows',e.comparison_rows,[r=>`${r.target_name} / ${kind(r.kind)}`,r=>estimate(r.rgb_mono_xy,r.rgb_mono_err_m),r=>estimate(r.camera_xy,r.camera_err_m),r=>estimate(r.lidar_xy,r.lidar_err_m),r=>estimate(r.fused_xy,r.fused_err_m),r=>xy(r.truth_xy)+' m',r=>`${source(r.source)} / ${n(r.distance_m,2)} m`],'当前视场尚无真值匹配目标，继续探索或切换工况');
    draw();
  }
  lab=mount({render,images:['fusion_compare','rgb','projection','depth','fusion'],redraw:draw});
  function configure(){return lab.control('fusion_config',{perception_mode:$('mode').value,degradations:Object.fromEntries(['low_light','depth_noise','lidar_sparse'].map(id=>[id,$(id).checked]))});}
  for(const id of ['mode','low_light','depth_noise','lidar_sparse'])$(id).onchange=configure;
  $('darkDemo').onclick=()=>{$('mode').value=$('low_light').checked&&$('mode').value==='rgb_only'?'fusion':'rgb_only';$('low_light').checked=true;configure();};
  $('alignmentView').onchange=()=>{const projection=$('alignmentView').value==='projection';$('projection').style.display=projection?'block':'none';$('depth').style.display=projection?'none':'block';};
  async function sensors(){
    try{
      const r=await fetch('/api/sensors');if(!r.ok)throw Error('参数记录暂不可用');const s=await r.json();
      const rows=s.comparison?.rows||[],matched=rows.filter(r=>r.status?.startsWith('matched')||r.status==='runtime_verified').length;
      const entries=[['实机配置基线','Intel RealSense D435i + Livox MID360'],['RGB / 原始深度分辨率',`${s.rgb?.width}×${s.rgb?.height} / ${s.depth?.width}×${s.depth?.height}`],['相机与雷达安装外参',JSON.stringify(s.runtime?.active_mounting||s.mounting||{})],['已匹配参数项',`${matched} / ${rows.length}；物理标定状态以原始证据为准`]];
      $('sensorSummary').replaceChildren();for(const [label,value] of entries){const p=document.createElement('p'),title=document.createElement('small'),strong=document.createElement('strong');title.textContent=label;strong.textContent=value;p.append(title,strong);$('sensorSummary').append(p);}
    }catch(e){$('sensorSummary').textContent=e.message+'，可打开 /sensors 查看记录';}
  }
  sensors();
})();
