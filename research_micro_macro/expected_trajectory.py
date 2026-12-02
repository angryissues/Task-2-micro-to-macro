"""Exact first-exit expectations for frozen covariates and two live states."""
import numpy as np

def scale(q,t):
    q=np.clip(q,1e-12,1)**(1/t);return q/q.sum(axis=1,keepdims=True)

def trajectory(model,temperature,origin,shift=None,horizons=5):
    live=['leave','working'];columns=[0,2];n=len(origin)
    # Joint mass of previous/current live state. Initial origins all working.
    q=scale(model.predict_proba(origin),temperature)
    def adjust(q):
        if shift is not None:
            q=np.clip(q,1e-12,1)*np.exp(shift);q/=q.sum(axis=1,keepdims=True)
        return q
    q=adjust(q);mass=np.zeros((2,2,n));mass[1,0]=q[:,0];mass[1,1]=q[:,2]
    result=[mass.sum(axis=(0,1))]
    for step in range(2,horizons+1):
        new=np.zeros_like(mass)
        for previous in range(2):
            for current in range(2):
                frame=origin.copy();frame['age']=origin.age+step-1
                frame['previous_state']=live[previous];frame['current_status']=live[current];frame['history_available']=True
                q=adjust(scale(model.predict_proba(frame),temperature))
                for destination,column in enumerate(columns):new[current,destination]+=mass[previous,current]*q[:,column]
        mass=new;result.append(mass.sum(axis=(0,1)))
    result=np.column_stack(result)
    assert np.isfinite(result).all() and (result>=0).all() and (result<=1+1e-12).all()
    assert (np.diff(result,axis=1)<=1e-12).all()
    return result
