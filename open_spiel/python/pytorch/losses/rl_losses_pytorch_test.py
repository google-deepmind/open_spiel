# Copyright 2019 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for open_spiel.python.pytorch.losses.rl_losses."""

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np
import torch

from open_spiel.python.pytorch.losses import rl_losses

SEED = 24984617


class RLLossesTest(parameterized.TestCase, absltest.TestCase):

  @parameterized.named_parameters(('no_entropy_cost', 0.),
                                  ('with_entropy_cost', 1.))
  def test_batch_qpg_loss_with_entropy_cost(self, entropy_cost):
    batch_qpg_loss = rl_losses.BatchQPGLoss(entropy_cost=entropy_cost)
    q_values = torch.FloatTensor([[0., -1., 1.], [1., -1., 0]])
    policy_logits = torch.FloatTensor([[1., 1., 1.], [1., 1., 4.]])
    total_loss = batch_qpg_loss.loss(policy_logits, q_values)
    # Compute expected quantities.
    expected_policy_entropy_loss = -1 * (1.0986 + 0.3665) / 2
    # baseline = \sum_a pi_a * Q_a = 0.
    # -\sum_a pi_a * (Q_a - baseline)
    expected_policy_loss = (0.0 + 0.0) / 2
    expected_total_loss = (
        expected_policy_loss + entropy_cost * expected_policy_entropy_loss)
    np.testing.assert_allclose(total_loss, expected_total_loss, atol=1e-4)

  @parameterized.named_parameters(('no_entropy_cost', 0.),
                                  ('with_entropy_cost', 1.))
  def test_batch_rm_loss_with_entropy_cost(self, entropy_cost):
    batch_rpg_loss = rl_losses.BatchRMLoss(entropy_cost=entropy_cost)
    q_values = torch.FloatTensor([[0., -1., 1.], [1., -1., 0]])
    policy_logits = torch.FloatTensor([[1., 1., 1.], [1., 1., 4.]])
    total_loss = batch_rpg_loss.loss(policy_logits, q_values)
    # Compute expected quantities.
    expected_policy_entropy_loss = -1 * (1.0986 + 0.3665) / 2
    # baseline = \sum_a pi_a * Q_a = 0.
    # -\sum_a pi_a * relu(Q_a - baseline)
    # negative sign as it's a loss term and loss needs to be minimized.
    expected_policy_loss = -(.3333 + .0452) / 2
    expected_total_loss = (
        expected_policy_loss + entropy_cost * expected_policy_entropy_loss)
    np.testing.assert_allclose(total_loss, expected_total_loss, atol=1e-3)

  @parameterized.named_parameters(('no_entropy_cost', 0.),
                                  ('with_entropy_cost', 1.))
  def test_batch_rpg_loss_with_entropy_cost(self, entropy_cost):
    batch_rpg_loss = rl_losses.BatchRPGLoss(entropy_cost=entropy_cost)
    q_values = torch.FloatTensor([[0., -1., 1.], [1., -1., 0]])
    policy_logits = torch.FloatTensor([[1., 1., 1.], [1., 1., 4.]])
    total_loss = batch_rpg_loss.loss(policy_logits, q_values)
    # Compute expected quantities.
    expected_policy_entropy_loss = -1 * (1.0986 + 0.3665) / 2
    # baseline = \sum_a pi_a * Q_a = 0.
    # \sum_a relu(Q_a - baseline)
    expected_policy_loss = (1.0 + 1.0) / 2
    expected_total_loss = (
        expected_policy_loss + entropy_cost * expected_policy_entropy_loss)

    np.testing.assert_allclose(total_loss, expected_total_loss, atol=1e-4)

  @parameterized.named_parameters(('no_entropy_cost', 0.),
                                  ('with_entropy_cost', 1.))
  def test_batch_a2c_loss_with_entropy_cost(self, entropy_cost):
    batch_a2c_loss = rl_losses.BatchA2CLoss(entropy_cost=entropy_cost)
    policy_logits = torch.FloatTensor([[1., 1., 1.], [1., 1., 4.]])
    baseline = torch.FloatTensor([1. / 3, 0.5])
    actions = torch.LongTensor([1, 2])
    returns = torch.FloatTensor([0., 1.])
    total_loss = batch_a2c_loss.loss(policy_logits, baseline, actions, returns)
    # Compute expected quantities.
    # advantages = returns - baseline = [-1./3, 0.5]
    # cross_entropy = [-log(e^1./3 * e^1), -log(e^4/(e^4+ e + e))]
    # = [1.0986, 0.09492]
    # policy_loss = cross_entropy * advantages = [-0.3662, 0.04746]
    expected_policy_entropy_loss = -1 * (1.0986 + 0.3665) / 2
    expected_policy_loss = (-0.3662 + 0.04746) / 2
    expected_total_loss = (
        expected_policy_loss + entropy_cost * expected_policy_entropy_loss)
    np.testing.assert_allclose(total_loss, expected_total_loss, atol=1e-4)

  @parameterized.named_parameters(('qpg', rl_losses.BatchQPGLoss),
                                  ('neurd', rl_losses.BatchNeuRDLoss),
                                  ('rm', rl_losses.BatchRMLoss),
                                  ('rpg', rl_losses.BatchRPGLoss))
  def test_entropy_cost_increases_entropy(self, loss_class):
    batch_loss = loss_class(entropy_cost=1.)
    # Equal Q-values give zero advantages, so only the entropy term remains.
    q_values = torch.zeros(1, 3)
    policy_logits = torch.FloatTensor([[1., 0., -1.]]).requires_grad_()
    batch_loss.loss(policy_logits, q_values).backward()
    new_policy_logits = policy_logits.detach() - 0.1 * policy_logits.grad
    self.assertGreater(
        rl_losses.compute_entropy(new_policy_logits).item(),
        rl_losses.compute_entropy(policy_logits.detach()).item())

  def test_a2c_entropy_cost_increases_entropy(self):
    batch_a2c_loss = rl_losses.BatchA2CLoss(entropy_cost=1.)
    policy_logits = torch.FloatTensor([[1., 0., -1.]]).requires_grad_()
    # Returns equal to the baseline give zero advantages.
    baseline = torch.FloatTensor([0.5])
    actions = torch.LongTensor([0])
    returns = torch.FloatTensor([0.5])
    batch_a2c_loss.loss(policy_logits, baseline, actions, returns).backward()
    new_policy_logits = policy_logits.detach() - 0.1 * policy_logits.grad
    self.assertGreater(
        rl_losses.compute_entropy(new_policy_logits).item(),
        rl_losses.compute_entropy(policy_logits.detach()).item())


if __name__ == '__main__':
  torch.manual_seed(SEED)
  absltest.main()
