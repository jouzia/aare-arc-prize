"""Bounded two-step conditional object-rule composition.

Candidates are ranked on supplied demonstrations and only a bounded first-stage
beam is composed, limiting search growth. This remains hypothesis search.
"""
from .conditional_object_rules import CONDITIONS, apply_conditional_action
from .object_rules import SELECTORS
from .object_action_rules import ACTIONS
from .evaluator import evaluate, validate_grid

def _candidate(condition, selector, action):
    return {"condition": condition, "selector": selector, "action": action}

def apply_sequence(grid, sequence, background=0, connectivity=4):
    result=[row[:] for row in grid]
    for step in sequence:
        result=apply_conditional_action(result,step["condition"],step["selector"],step["action"],background,connectivity)
    return result

def audit_sequence(sequence, demonstrations, background=0, connectivity=4):
    if not sequence or not demonstrations: raise ValueError("Sequence and demonstrations must be nonempty")
    results=[]
    for i,pair in enumerate(demonstrations):
        prediction=validate_grid(apply_sequence(pair["input"],sequence,background,connectivity))
        target=validate_grid(pair["output"])
        dimension_mismatch=(len(prediction)!=len(target) or len(prediction[0])!=len(target[0]))
        if dimension_mismatch:
            # A valid but differently sized grid is a failed hypothesis, not a
            # fatal dataset error. Score it as zero while preserving the output.
            exact=False
            accuracy=0.0
            mismatch_count=len(target)*len(target[0])
        else:
            m=evaluate(prediction,target)
            exact=m.exact
            accuracy=m.accuracy
            mismatch_count=m.mismatch_count
        results.append({"demonstration":i,"exact":exact,"accuracy":accuracy,
                        "mismatch_count":mismatch_count,"dimension_mismatch":dimension_mismatch,
                        "prediction":prediction})
    return {"sequence":[dict(s) for s in sequence],"exact_demonstrations":sum(r["exact"] for r in results),
            "all_exact":all(r["exact"] for r in results),"mean_accuracy":sum(r["accuracy"] for r in results)/len(results),
            "results":results,"evidence_status":"hypothesis","split":"training_demonstrations"}

def search_sequences(demonstrations, beam_width=12, max_steps=2, background=0, connectivity=4):
    if not demonstrations: raise ValueError("At least one demonstration is required")
    if isinstance(beam_width,bool) or not isinstance(beam_width,int) or beam_width<1: raise ValueError("beam_width must be positive")
    if max_steps!=2: raise ValueError("Currently supports exactly two steps")
    candidates=[_candidate(c,s,a) for c in CONDITIONS for s in SELECTORS for a in ACTIONS]
    first=[audit_sequence([candidate],demonstrations,background,connectivity) for candidate in candidates]
    first.sort(key=lambda x:(-x["exact_demonstrations"],-x["mean_accuracy"],
                             repr(x["sequence"])))
    beam=[x["sequence"][0] for x in first[:beam_width]]
    composed=[]
    for left in beam:
        for right in candidates:
            sequence=[left,right]
            composed.append(audit_sequence(sequence,demonstrations,background,connectivity))
    composed.sort(key=lambda x:(-x["exact_demonstrations"],-x["mean_accuracy"],repr(x["sequence"])))
    return composed[:beam_width]
