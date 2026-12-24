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
    const e=s.fusion_eval;if(!e)return;const cfg=e.config||{};
    const preMode=e.baseline_mode||'rgb_only',preSt=e.frame_mode_stats?.[preMode]||{},fusSt=e.frame_mode_stats?.fusion||{};
    $('preError').textContent=`${n(e.mean_rgb_mono_error_m,3)} m`;
    $('preErrorDetail').textContent=`当帧 ${n(preSt.mean_error_m,3)} m · 世界坐标 XY 欧氏误差`;
    $('fusionError').textContent=`${n(e.mean_fusion_error_m,3)} m`;
    $('errorDetail').textContent=`当帧 ${n(e.frame_fusion_error_m,3)} m · 世界坐标 XY 欧氏误差`;
    $('errorReduction').textContent=e.error_reduction_vs_single_pct===null?'—':`-${n(e.error_reduction_vs_single_pct,1)} %`;
    $('reductionDetail').textContent=`同帧同目标配对 ${e.paired_comparison_samples??0} 个样本`;
    $('activeMode').textContent=cfg.perception_mode_label||source(cfg.perception_mode);
    $('inputCondition').textContent=cfg.active_zone?.name || '正常光照';
    zones('zoneBar',e.zone_progress,z=>z.visited&&z.fusion_mean_error_m!==null?`融合前 ${n(z.pre_mean_error_m,2)}m → 融合后 ${n(z.fusion_mean_error_m,2)}m`:'');
    $('preFusionLabel').textContent=`融合前：${source(preMode)}（当帧误差 ${n(preSt.mean_error_m,2)} m）`;
    $('postFusionLabel').textContent=`融合后：RGB-D + LiDAR（当帧误差 ${n(fusSt.mean_error_m,2)} m）`;
    $('compareSummary').textContent=`${cfg.active_zone?.short_name||'当前场景'} · 融合前 ${n(preSt.mean_error_m,2)} m → 融合后 ${n(fusSt.mean_error_m,2)} m`;
    $('detectionDetail').textContent=`当帧定位目标 ${e.frame_localized} 个 · 融合定位误差 ${n(e.frame_fusion_error_m,3)} m`;
    $('reduction').textContent=e.error_reduction_vs_single_pct===null?'等待同帧配对样本':`融合定位误差下降 ${n(e.error_reduction_vs_single_pct,1)}% · ${e.paired_comparison_samples} 个配对样本`;
    $('modeStats').replaceChildren();
    for(const [mode,label] of [['rgb_only','仅可见光'],['depth_only','仅深度'],['lidar_only','仅雷达'],['fusion','多源融合']]){
      const item=document.createElement('div'),title=document.createElement('small'),value=document.createElement('strong'),detail=document.createElement('small'),st=e.frame_mode_stats?.[mode]||{};
      title.textContent=label;value.textContent=`${n(st.mean_error_m,3)} m`;detail.textContent=`当帧定位 ${st.localized??0} 个`;item.append(title,value,detail);$('modeStats').append(item);
    }
    const estimate=(p,err)=>`${xy(p)}${p?' m / '+n(err,3)+' m':''}`;
    table('comparisonRows',e.comparison_rows,[r=>`${r.target_name} / ${kind(r.kind)}`,r=>estimate(r.rgb_mono_xy,r.rgb_mono_err_m),r=>estimate(r.camera_xy,r.camera_err_m),r=>estimate(r.lidar_xy,r.lidar_err_m),r=>estimate(r.fused_xy,r.fused_err_m),r=>xy(r.truth_xy)+' m',r=>`${source(r.source)} / ${n(r.distance_m,2)} m`],'当前视场尚无真值匹配目标，继续探索或切换工况');
    draw();
  }
  lab=mount({render,images:['fusion_compare','overview','rgb','projection','depth','fusion'],redraw:draw});
  $('alignmentView').onchange=()=>{const projection=$('alignmentView').value==='projection';$('projection').style.display=projection?'block':'none';$('depth').style.display=projection?'none':'block';};
  async function sensors(){
    try{
      const r=await fetch('/api/sensors');if(!r.ok)throw Error('参数记录暂不可用');const s=await r.json();
      const c=s.simulation_configuration?.camera||{},l=s.simulation_configuration?.lidar||{},m=s.runtime?.active_mounting||s.mounting||{};
      const checks=Object.fromEntries((s.comparison?.rows||[]).map(v=>[v.parameter,v.status]));
      const ok=k=>(checks[k]||'').startsWith('matched_')||checks[k]==='runtime_verified'||checks[k]==='user_confirmed_config_matched';
      const entries=[];
      if(ok('RGB resolution')&&ok('Raw depth resolution'))entries.push(['RGB / 原始深度分辨率',`${s.rgb?.width}×${s.rgb?.height} / ${s.depth?.width}×${s.depth?.height}（完全一致）`]);
      if(ok('RGB rate Hz')&&ok('LiDAR rate Hz'))entries.push(['采样频率',`RGB ${c.update_rate_hz} Hz · 深度 ${c.raw_depth?.update_rate_hz} Hz · 雷达 ${l.update_rate_hz} Hz（驱动一致）`]);
      if(ok('RGB intrinsics K')&&ok('Raw depth intrinsics K')&&ok('RGB distortion')&&ok('Camera internal transforms'))entries.push(['相机内参 / 畸变 / 内部 TF','RGB K、深度 K、零畸变与 Color-Depth 内部 TF 完全一致']);
      if(ok('LiDAR to camera_link mounting'))entries.push(['相机 ↔ 雷达安装外参',`平移 [${(m.translation||[]).join(', ')}] m · RPY [${(m.rpy_rad||[]).join(', ')}] rad（与实机安装一致）`]);
      $('sensorSummary').replaceChildren();for(const [label,value] of entries){const p=document.createElement('p'),title=document.createElement('small'),strong=document.createElement('strong');title.textContent=label;strong.textContent=value;p.append(title,strong);$('sensorSummary').append(p);}
    }catch(e){$('sensorSummary').textContent=e.message+'，可打开 /sensors 查看记录';}
  }
  sensors();
})();
