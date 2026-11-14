"""Temporal environment changes derived from estimated tracks and occupancy."""
import numpy as np

class SceneHistory:
    def __init__(self, shape):
        self.occupied=np.zeros(shape,dtype=bool)
        self.anchors={}
        self.total_events=0
        self.recent=[]
        self.last_changes={}

    def update(self, occupancy, tracks, t):
        newly_occupied=(occupancy>65)&~self.occupied
        newly_cleared=self.occupied&(occupancy>=0)&(occupancy<35)
        added=int(newly_occupied.sum());cleared=int(newly_cleared.sum())
        # Keep occupancy state through the uncertain band. Clearing usually
        # happens over multiple frames, rather than jumping from >65 to <35.
        self.occupied|=newly_occupied
        self.occupied&=~newly_cleared
        events=[]
        ids={tr['id'] for tr in tracks}
        for tr in tracks:
            if not tr['observed']:
                continue
            pos=np.array(tr['position'])
            prior=self.anchors.get(tr['id'])
            event=None
            if prior is None:
                event='appeared'
            elif np.linalg.norm(pos-prior)>.15:
                event='moved'
            if event:
                events.append(dict(time=t,event=event,id=tr['id'],kind=tr['kind'],position=pos.tolist()))
                self.anchors[tr['id']]=pos
        for identity in list(self.anchors):
            if identity not in ids:
                events.append(dict(time=t,event='lost',id=identity,position=self.anchors.pop(identity).tolist()))
        self.total_events+=len(events)
        self.recent=(self.recent+events)[-12:]
        self.last_changes=dict(time=t,new_occupied_cells=added,cleared_cells=cleared,events=events)
        return dict(new_occupied_cells=added,cleared_cells=cleared,total_events=self.total_events,recent_events=self.recent.copy())
