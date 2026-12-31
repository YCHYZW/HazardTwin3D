# Ported from digital-cousins/tests/test_transport_failure_budget.py; import/resource paths relocated; transport-only fixture uses generic profile to avoid external cookware.
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from hazardtwin3d.reconstruction.execution import RunBudget,BudgetExceeded
from hazardtwin3d.reconstruction.io import load_asset_catalog
from hazardtwin3d.reconstruction.model_client import TransientModelError
from hazardtwin3d.reconstruction.multi_agent import MultiSceneAgents

ROOT=Path(__file__).resolve().parents[1]


class TransportFailureTests(unittest.TestCase):
    def test_round_scoped_generator_ids_change_only_at_round_boundaries(self):
        seen = []
        client = SimpleNamespace(model='test', context_mode='snapshot', conversation_id='original')
        client.complete_json = lambda *args, **kwargs: seen.append((client.conversation_id, client.context_mode)) or {'ok': True}
        budget = RunBudget({'session':'scene1452/run1'}, lambda: None, max_seconds=20)
        with tempfile.TemporaryDirectory() as tmp:
            for round_name in ('round_00', 'round_00', 'round_01'):
                budget.call(client, [], 10, tmp, {'role':'generator', 'round':round_name,
                    'context_mode':'conversation', 'conversation_scope':'round'})
        self.assertEqual(seen[0], seen[1])
        self.assertNotEqual(seen[0][0], seen[2][0])
        self.assertTrue(all(mode == 'conversation' for _, mode in seen))
        self.assertEqual(client.conversation_id, 'original')
        self.assertEqual(client.context_mode, 'snapshot')

    def test_snapshot_mode_is_set_for_each_call_and_restored(self):
        seen = []
        client = SimpleNamespace(model='test', context_mode='conversation')
        client.complete_json = lambda *args, **kwargs: seen.append(client.context_mode) or {'ok': True}
        budget = RunBudget({}, lambda: None, max_seconds=20)
        with tempfile.TemporaryDirectory() as tmp:
            for role in ('generator', 'auditor'):
                budget.call(client, [], 10, tmp, {'role':role, 'context_mode':'snapshot'})
                self.assertEqual(client.context_mode, 'conversation')
        self.assertEqual(seen, ['snapshot', 'snapshot'])

    def test_conversation_scope_is_stable_per_scene_role_and_restored(self):
        seen = []
        client = SimpleNamespace(model='test', conversation_id='original')
        client.complete_json = lambda *args, **kwargs: seen.append(client.conversation_id) or {'ok': True}
        state = {'session': 'scene99/run1'}
        budget = RunBudget(state, lambda: None, max_seconds=20)
        with tempfile.TemporaryDirectory() as tmp:
            for role in ['generator', 'generator', 'auditor']:
                budget.call(client, [], 10, tmp, {'role': role})
                self.assertEqual(client.conversation_id, 'original')
            state['session'] = 'scene100/run1'
            budget.call(client, [], 10, tmp, {'role': 'generator'})
        self.assertEqual(seen[0], seen[1])
        self.assertEqual(len({seen[0], seen[2], seen[3]}), 3)

    def test_transient_retry_logs_root_cause_and_remembers_it(self):
        state={};budget=RunBudget(state,lambda:None,max_seconds=30)
        output=io.StringIO()
        with patch.dict(os.environ,MODEL_REQUEST_ATTEMPTS='2'),patch.object(budget,'_call_once',
                side_effect=TransientModelError('Connection refused at local proxy')),patch(
                'hazardtwin3d.reconstruction.execution.time.sleep'),contextlib.redirect_stdout(output):
            with self.assertRaises(TransientModelError):budget.call(None,[],10,'unused')
        self.assertIn('Connection refused',output.getvalue())
        self.assertIn('Connection refused',state['last_model_error'])

    def test_budget_failure_retains_last_transport_error(self):
        budget=RunBudget({'elapsed_seconds':2,'last_model_error':'Connection refused'},lambda:None,max_seconds=1)
        with self.assertRaisesRegex(BudgetExceeded,'Connection refused'):budget.check()

    def test_successful_retry_clears_stale_error_and_keeps_failed_call_evidence(self):
        from unittest.mock import Mock
        state={};budget=RunBudget(state,lambda:None,max_seconds=20)
        client=SimpleNamespace(model='test',complete_json=Mock(side_effect=[TransientModelError('Connection refused'),{'ok':True}]))
        with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,MODEL_REQUEST_ATTEMPTS='2'),patch(
                'hazardtwin3d.reconstruction.execution.time.sleep'):
            self.assertEqual(budget.call(client,[],10,tmp),{'ok':True})
        self.assertNotIn('last_model_error',state)
        self.assertEqual(state['token_calls'][0]['error'],'Connection refused')
        self.assertEqual(state['token_calls'][1]['status'],'succeeded')

    def test_unavailable_model_does_not_consume_scene_repair_rounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);image=root/'image.png';image.write_bytes(b'image')
            client=SimpleNamespace(model='offline-test')
            agents=MultiSceneAgents(client,client,
                load_asset_catalog(Path(__import__('hazardtwin3d.reconstruction',fromlist=['x']).__file__).parent/'assets/primitive_catalog.json'),None,profile='generic')
            with patch.object(agents,'_complete',side_effect=TransientModelError('Connection refused')),patch.object(agents,'_failure') as failure:
                with self.assertRaisesRegex(TransientModelError,'Connection refused'):
                    agents.run(image,root/'output')
                failure.assert_not_called()
            checkpoint=json.loads((root/'output/checkpoint.json').read_text())
            self.assertEqual(checkpoint['round'],0)
            self.assertEqual(checkpoint['status'],'failed')
            self.assertTrue(list((root/'output').glob('multi_runs/*/round_00/model_request_failure.json')))
