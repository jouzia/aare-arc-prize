"""Simple command-line experiment runner for a strategy module."""
import argparse, json, importlib
from pathlib import Path
from .task_io import load_task_json, task_pairs
from .runner import run_case
from .experiment import ExperimentRecord

def main():
    parser=argparse.ArgumentParser(description="Run an AARE strategy against a task's demonstrations.")
    parser.add_argument("task_json")
    parser.add_argument("strategy_module",help="Import path containing STRATEGY, e.g. strategies.identity")
    parser.add_argument("--experiment-id",default="manual-run")
    parser.add_argument("--output",default="experiment-result.json")
    args=parser.parse_args()
    task=load_task_json(args.task_json); train,test=task_pairs(task)
    module=importlib.import_module(args.strategy_module)
    strategy=module.STRATEGY
    results=[]
    for i,pair in enumerate(train):
        results.append({"pair_index":i,**run_case(strategy,pair["input"],pair["output"])})
    record=ExperimentRecord(args.experiment_id,[Path(args.task_json).stem],strategy.name,
      "Evaluate strategy against supplied demonstrations.",evidence_status="demonstration_audited",
      results={"training_results":results,"test_input_count":len(test)})
    payload=record.to_dict()
    Path(args.output).write_text(json.dumps(payload,indent=2),encoding="utf-8")
    print(json.dumps(payload,indent=2))
if __name__=="__main__":
    main()
