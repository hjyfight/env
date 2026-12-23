"""Run native Gazebo, inspect all six recordings, preserve measured validation evidence."""
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import argparse
import json
import subprocess
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]


def validate(output, name, scene):
    summary=json.loads((output/'summary.json').read_text())
    frames=[json.loads(line) for line in (output/'telemetry.jsonl').read_text().splitlines()]
    assert summary['error'] is None and summary['engine']=='Gazebo Fortress 6', summary
    assert frames and all(s['actor_count']>=5 and s['point_count']>500 for s in frames)
    assert all(s['sensor']['intrinsics_source']=='Gazebo CameraInfo' for s in frames)
    assert all(s['sensor']['sync_error_seconds']<=s['sensor'].get('association_tolerance_seconds',.015) for s in frames)
    assert max(s['sensor']['pose_error_seconds'] for s in frames)<.01
    assert all(s['sensor']['width']==424 and s['sensor']['height']==240 for s in frames)
    assert summary['metrics']['distance_m']>.5 and summary['metrics']['min_base_height_m']>.13
    truth = np.array([[t['position'] for t in s['evaluation_truth']] for s in frames])
    moved=np.max(np.linalg.norm(truth-truth[0],axis=2),axis=0)
    assert (moved>.05).all(), moved
    assert {t['kind'] for t in frames[0]['evaluation_truth']}=={'person','cart'}
    errors=[]
    for s in frames:
        tracks=[t for t in s['tracks'] if t['observed']]
        if not tracks:continue
        cost=np.array([[np.linalg.norm(np.array(t['position'])-g['position'][:2]) if t['kind']==g['kind'] else 1e6 for g in s['evaluation_truth']] for t in tracks])
        a,b=linear_sum_assignment(cost);errors.extend(cost[a,b].tolist())
    assert errors and np.quantile(errors,.95)<.8, errors
    assert summary['metrics']['fused_detections']>0
    profile=json.loads((ROOT/'environments'/name/'environment.json').read_text())
    for file in profile['required_artifacts']+['sensor_comparison.json','gazebo_world/world.sdf','gazebo_world/robot/go2.urdf']:
        assert (output/file).is_file(),file
    compare=json.loads((output/'sensor_comparison.json').read_text())
    assert next(r for r in compare['rows'] if r['parameter']=='Gazebo CameraInfo K')['status']=='runtime_verified'
    video=cv2.VideoCapture(str(output/'demo.mp4'));decoded=0
    while True:
        ok,image=video.read()
        if not ok:break
        assert image.shape==(720,1280,3);decoded+=1
    video.release()
    assert decoded==len(frames)==summary['recorded_frames']
    if name=='modeling':
        assert summary['observed_map_cells']>100 and summary['scene_events']>5
        changes=[json.loads(line) for line in (output/'scene_changes.jsonl').read_text().splitlines()]
        assert any(e['event']=='moved' for c in changes for e in c['events'])
        me=json.loads((output/'modeling_evaluation.json').read_text())
        assert me['environment']=='modeling' and me['observed_cells']>100
    else:
        assert summary['observed_map_cells']==0 and not (output/'occupancy.npy').exists()
        fe=json.loads((output/'fusion_evaluation.json').read_text())
        assert fe['environment']=='fusion' and set(fe['by_mode'])=={'fusion','rgb_only','depth_only','lidar_only'}
    return dict(environment=name,scene=scene,status='passed',seconds=summary['simulation_seconds'],
                **summary['metrics'],scene_events=summary['scene_events'],observed_map_cells=summary['observed_map_cells'],
                position_error_p95_m=round(float(np.quantile(errors,.95)),4),actor_displacement_m=moved.round(4).tolist(),
                simultaneous_five_target_fusion=any(s['fused']==5 and sum(t['observed'] for t in s['tracks'])==5 for s in frames),
                sync_error_max_seconds=max(s['sensor']['sync_error_seconds'] for s in frames),output=str(output.relative_to(ROOT)))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--duration',type=float,default=35)
    parser.add_argument('--resume',type=Path,help='Resume a validation directory; existing completed runs are rechecked')
    parser.add_argument('--report',type=Path,default=ROOT/'outputs/gazebo_validation.json',help='Validation JSON destination')
    args=parser.parse_args()
    if args.duration<5:parser.error('Use at least 5 simulation seconds')
    stamp=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    results=[];destination=(args.resume or ROOT/'outputs/gazebo'/stamp).resolve();destination.mkdir(parents=True,exist_ok=bool(args.resume))
    env_scenes={name:json.loads((ROOT/'environments'/name/'environment.json').read_text())['scenes'] for name in ('fusion','modeling')}
    total=sum(len(v) for v in env_scenes.values())
    for name in ('fusion','modeling'):
        for scene in env_scenes[name]:
            output=destination/name/scene
            if not (output/'summary.json').is_file():
                subprocess.run(['bash','run_gazebo.sh','--environment',name,'--scene',scene,'--no-server','--record','--fast','--duration',str(args.duration),'--output',str(output)],cwd=ROOT,check=True,timeout=max(180,args.duration*5))
            result=validate(output,name,scene);results.append(result)
            (destination/'validation.json').write_text(json.dumps(dict(status='passed' if len(results)==total else 'in_progress',results=results),ensure_ascii=False,indent=2))
            print(json.dumps(result,ensure_ascii=False),flush=True)
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(dict(status='passed',engine='Gazebo Fortress 6',results=results),ensure_ascii=False,indent=2))
    print('Gazebo six-run validation passed: '+str(destination),flush=True)


if __name__=='__main__':main()
