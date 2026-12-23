'use strict';
(() => {
  const {$,number:n,xy,kind,table,zones,canvas,mount}=Workbench;let lab;
  function view(ctx,w,h,s){
    const b=s.map.bounds,pad=22,scale=Math.min((w-pad*2)/(b[1]-b[0]),(h-pad*2)/(b[3]-b[2]));
    const left=(w-(b[1]-b[0])*scale)/2,top=(h-(b[3]-b[2])*scale)/2;
    const pixel=p=>[left+(p[0]-b[0])*scale,top+(b[3]-p[1])*scale];
    function line(points,color,width=1){if(!points?.length)return;ctx.strokeStyle=color;ctx.lineWidth=width;ctx.beginPath();points.forEach((p,i)=>{const q=pixel(p);i?ctx.lineTo(...q):ctx.moveTo(...q);});ctx.stroke();}
    return {b,scale,left,top,pixel,line};
  }
  const drawMap=canvas('layerMap',(ctx,w,h)=>{
    const s=lab?.state;if(!s?.robot)return;const e=s.modeling_eval||{},layers=e.layer_overlays||{},v=view(ctx,w,h,s),res=s.map.resolution;
    const visible={1:true,2:$('layerStructure').checked,3:$('layerFixed').checked,4:$('layerDynamic').checked};
    const colors={1:'#293c49',2:'#c2d3df',3:'#f4c278',4:'#d294ff'};
    ctx.fillStyle='#162431';ctx.fillRect(v.left,v.top,(v.b[1]-v.b[0])*v.scale,(v.b[3]-v.b[2])*v.scale);
    for(const [row,col,count,role] of layers.occupancy_runs||[]){if(!visible[role])continue;ctx.fillStyle=colors[role];
      const p=v.pixel([v.b[0]+col*res,v.b[2]+(row+1)*res]);ctx.fillRect(p[0],p[1],count*res*v.scale+.3,res*v.scale+.3);}
    ctx.save();ctx.strokeStyle='#68c7ff66';ctx.setLineDash([5,5]);v.line(s.robot.route,'#68c7ff55');ctx.restore();v.line(s.robot.trail,'#67dfb6',2);
    if($('layerChanges').checked){for(const [points,color] of [[s.changes?.highlight_added_xy,'#ff7373'],[s.changes?.highlight_cleared_xy,'#67dfb6']]){ctx.fillStyle=color;for(const p of points||[]){const q=v.pixel(p),r=Math.max(2,res*v.scale);ctx.fillRect(q[0]-r/2,q[1]-r/2,r,r);}}}
    if($('layerDynamic').checked){
      for(const t of s.tracks||[]){const color=t.kind==='person'?'#62baff':'#ffb36a';v.line(t.history,color,1.5);const q=v.pixel(t.position);ctx.fillStyle=color;ctx.beginPath();ctx.arc(...q,4,0,Math.PI*2);ctx.fill();ctx.font='11px system-ui';ctx.fillText(`#${t.id}`,q[0]+6,q[1]-5);
        if(t.velocity)v.line([t.position,[t.position[0]+t.velocity[0]*2,t.position[1]+t.velocity[1]*2]],color,2);}
      for(const mob of e.movable_obstacles||[]){const q=v.pixel(mob.active_xy);ctx.strokeStyle='#d294ff';ctx.lineWidth=2;ctx.strokeRect(q[0]-7,q[1]-7,14,14);ctx.fillStyle='#d294ff';ctx.fillText(mob.label,q[0]+9,q[1]-9);}
    }
    const q=v.pixel(s.robot.position);ctx.fillStyle='#f5f0ba';ctx.beginPath();ctx.arc(...q,5,0,Math.PI*2);ctx.fill();v.line([s.robot.position,[s.robot.position[0]+Math.cos(s.robot.yaw),s.robot.position[1]+Math.sin(s.robot.yaw)]],'#f5f0ba',2);
    ctx.fillStyle='#98aabe';ctx.font='11px system-ui';ctx.fillText(`分辨率 ${res} m · X → / Y ↑ · 深色为已观测可通行区`,14,h-9);
  });
  const drawRoute=canvas('route',(ctx,w,h)=>{
    const s=lab?.state;if(!s?.robot)return;const v=view(ctx,w,h,s);ctx.setLineDash([4,4]);v.line([...s.robot.route,s.robot.route[0]],'#98aabe',1);ctx.setLineDash([]);v.line(s.robot.trail,'#67dfb6',2);const q=v.pixel(s.robot.position);ctx.fillStyle='#f4c278';ctx.beginPath();ctx.arc(...q,4,0,Math.PI*2);ctx.fill();ctx.font='11px system-ui';ctx.fillStyle='#98aabe';ctx.fillText('虚线：计划覆盖路线 · 绿色：实际探索轨迹',12,16);
  });
  const redraw=()=>{drawMap();drawRoute();};
  function render(s){
    const e=s.modeling_eval;if(!e)return;const c=s.changes||{},d=e.dynamic_counts||{};
    zones('zoneBar',s.zone_progress);
    $('coverage').textContent=`${(e.observed_cells||0).toLocaleString()} 格`;$('coverageDetail').textContent=`已覆盖 ${n(e.observed_area_m2)} m² · 分辨率 ${s.map.resolution} m`;
    $('consistency').textContent=`${n(e.static_structure_consistency_pct)} %`;$('consistencyDetail').textContent=`全场参考表面召回 ${n(e.static_mapping_recall_pct)}% · 精确率 ${n(e.static_mapping_precision_pct)}%`;
    $('dynamicCounts').textContent=`行人 ${d.tracked_person||0} / 可移动障碍 ${(d.tracked_cart||0)+(d.movable_obstacles||0)}`;
    $('dynamicDetail').textContent=`配置 ${d.configured_person||0} 行人 + ${d.configured_cart||0} 运动推车 + ${d.movable_obstacles||0} 变位障碍`;
    $('eventCounts').textContent=`${c.total_events||0} 事件 / ${c.unique_changed_cells||0} 格`;
    $('eventDetail').textContent=`累计新增 ${c.total_added_cells||0} · 清空 ${c.total_cleared_cells||0}（按翻转次数累计）`;
    $('mapDetail').textContent=`当前新增 ${c.new_occupied_cells||0} / 清空 ${c.cleared_cells||0} 格`;
    $('exploration').textContent=`探索 ${n(s.robot.distance)} m · 完成 ${s.robot.laps||0} 圈`;
    $('schedule').textContent=(s.scenario_profile?.scheduled_events||[]).join('；');
    $('recall').textContent=`${n(e.static_mapping_recall_pct)} %`;
    $('suppression').textContent=e.ghost_baseline_available?`${n(e.ghost_suppression_rate_pct)} %`:'等待基线鬼影样本';
    $('relocations').textContent=`${e.relocation_events_detected||0} 次`;
    $('ghostCells').textContent=`${e.ghost_cells_unfiltered||0} / ${e.ghost_cells_filtered||0} 格`;
    $('changeStats').textContent=`新增 ${c.new_occupied_cells||0} / 清空 ${c.cleared_cells||0} 格`;
    $('events').replaceChildren();
    const labels={appeared:'目标出现',moved:'目标移动',lost:'目标离开',occupancy_added:'新增占据',occupancy_cleared:'清空恢复',obstacle_scheduled:'执行变位脚本',obstacle_relocated:'检测到障碍变位'};
    for(const ev of [...(c.recent_events||[])].reverse()){
      const li=document.createElement('li'),time=document.createElement('time'),detail=document.createElement('span');time.textContent=n(ev.time)+' s';detail.textContent=ev.label||`${labels[ev.event]||ev.event} · ${ev.id}${ev.position?' · '+xy(ev.position)+' m':''}`;li.append(time,detail);$('events').append(li);
    }
    if(!$('events').children.length){const li=document.createElement('li');li.textContent='等待新的场景变化';$('events').append(li);}
    table('inventory',e.structure_inventory,[r=>`${r.label} (${r.name})`,r=>r.role==='fixed_obstacle'?'固定障碍':'静态结构',r=>n(r.observed_pct)+' %',r=>r.status]);
    table('ledger',e.dynamic_ledger,[r=>`#${r.id} / ${r.kind_zh||kind(r.kind)}`,r=>xy(r.position)+' m',r=>xy(r.velocity)+' m/s',r=>r.trail_points,r=>r.motion_state],'当前区域没有确认的动态目标，探索后将建立台账');
    table('movables',e.movable_obstacles,[r=>r.label,r=>`${r.active_zone} / ${xy(r.active_xy)} m`,r=>r.previous_xy?xy(r.previous_xy)+' m':'尚未变位',r=>r.new_bay_occupied_cells,r=>r.old_bay_cleared_cells,r=>r.status]);redraw();
  }
  lab=mount({render,images:['overview','ghost_compare'],redraw});
  $('relocate').onclick=()=>lab.control('relocate_obstacle');
  for(const id of ['layerStructure','layerFixed','layerDynamic','layerChanges'])$(id).onchange=drawMap;
})();
