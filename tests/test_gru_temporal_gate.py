from pathlib import Path
import json
import signal
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/qikt_switch'))
import run_gru_temporal as controller


@pytest.mark.parametrize('prior_status,candidate,expected', [('completed',True,'skipped'),('failed',False,'skipped'),('completed',False,'completed')])
def test_prerequisite_gate_restores_signal_handlers_after_all_outcomes(tmp_path,monkeypatch,prior_status,candidate,expected):
    root=tmp_path
    (root/'families/P').mkdir(parents=True);(root/'runs/P').mkdir(parents=True)
    (root/'families/P/state.json').write_text(json.dumps(dict(status=prior_status)))
    (root/'runs/P/balance.json').write_text(json.dumps(dict(weak20_candidate=candidate)))
    plan=dict(families={'K':dict(requires_no_candidate=['P'])},anchor_control='a',related_control='r',constant_pair_control='f')
    (root/'plan.json').write_text(json.dumps(plan))
    calls=[]
    def execute(*args):
        calls.append(args);return dict(run='dummy',weak20_candidate=False)
    monkeypatch.setattr(controller,'execute_temporal_trial',execute)
    monkeypatch.setattr(sys,'argv',['runner','--root',str(root),'--recipe','K'])
    before={s:signal.getsignal(s) for s in [signal.SIGINT,signal.SIGTERM]}
    controller.main()
    assert json.loads((root/'families/K/state.json').read_text())['status']==expected
    assert bool(calls)==(expected=='completed')
    assert all(signal.getsignal(s)==h for s,h in before.items())
