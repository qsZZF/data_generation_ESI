"""T1.01: roles, schema v2 checks, closure and the loss accessor."""
import unittest

import numpy as np

from Simulation_Common.roles import Component, RoleError, SampleV2, condition_inputs, loss_target, nuisance_source


def _sample(task='event', roles=('target_source', 'simulated_brain_nuisance', 'instrument_noise'), seed=0):
    rng = np.random.default_rng(seed)
    comps = []
    for k, role in enumerate(roles):
        source = role in ('target_source', 'simulated_brain_nuisance')
        comps.append(Component(component_id=f'c{k}', role=role, domain='source' if source else 'sensor',
                               data=rng.normal(size=(50 if source else 8, 16)), generator_version='test',
                               parent_record_id=f'p{k}', seed=k, units='relative',
                               projection_id='view0' if source else 'none'))
    return SampleV2(sample_id='s', task_type=task, condition_inputs=condition_inputs(task, 'biosemi_64'),
                    observation_view_id='view0', projection_id='view0', split='calibration', ancestors={},
                    units={'source': 'relative'}, sampling={'sfreq_hz': 128}, preprocessing_id='ongoing',
                    requested_index=0, resolved_index=0, components=comps)


class RolesTest(unittest.TestCase):
    def setUp(self):
        self.A = np.random.default_rng(1).normal(size=(8, 50))

    def test_loss_reads_only_target(self):
        s = _sample()
        s.assemble(self.A)
        np.testing.assert_array_equal(loss_target(s), s.components[0].data)
        np.testing.assert_array_equal(nuisance_source(s), s.components[1].data)

    def test_closure(self):
        s = _sample()
        y = s.assemble(self.A)
        expected = self.A @ s.components[0].data + self.A @ s.components[1].data + s.components[2].data
        np.testing.assert_allclose(y, expected)

    def test_ongoing_forbids_nuisance_and_donor(self):
        with self.assertRaises(RoleError):
            _sample('ongoing').validate()
        with self.assertRaises(RoleError):
            _sample('ongoing', ('target_source', 'measured_sensor_nuisance')).validate()
        _sample('ongoing', ('target_source', 'instrument_noise')).validate()

    def test_domain_and_projection(self):
        s = _sample()
        s.components[2].projection_id = 'view0'
        with self.assertRaises(RoleError):
            s.validate()
        s = _sample()
        s.components[0].domain = 'sensor'
        with self.assertRaises(RoleError):
            s.validate()

    def test_no_silent_substitution(self):
        s = _sample()
        s.resolved_index = 1
        with self.assertRaises(RoleError):
            s.validate()

    def test_target_required(self):
        with self.assertRaises(RoleError):
            _sample('event', ('simulated_brain_nuisance', 'instrument_noise')).validate()

    def test_condition_inputs(self):
        c = condition_inputs('evoked_avg', 'wakeman_70', 100)
        self.assertAlmostEqual(c['log_n_trials'], np.log(100))
        self.assertEqual(condition_inputs('ongoing', 'lemon_62')['log_n_trials'], 0.0)


if __name__ == '__main__':
    unittest.main()
