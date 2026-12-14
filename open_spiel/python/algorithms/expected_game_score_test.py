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

"""Tests for open_spiel.python.algorithms.policy_value."""

from absl.testing import absltest
import numpy as np

from open_spiel.python import games  # pylint: disable=unused-import
from open_spiel.python import policy
from open_spiel.python.algorithms import expected_game_score
import pyspiel


class PolicyValueTest(absltest.TestCase):

  def test_expected_game_score_uniform_random_kuhn_poker(self):
    game = pyspiel.load_game("kuhn_poker")
    uniform_policy = policy.UniformRandomPolicy(game)
    uniform_policy_values = expected_game_score.policy_value(
        game.new_initial_state(), [uniform_policy] * 2)
    self.assertTrue(np.allclose(uniform_policy_values, [1 / 8, -1 / 8]))

  def test_expected_game_score_uniform_random_iterated_prisoner_dilemma(self):
    game = pyspiel.load_game(
        "python_iterated_prisoners_dilemma(max_game_length=6)")
    pi = policy.UniformRandomPolicy(game)
    values = expected_game_score.policy_value(game.new_initial_state(), pi)
    # 4*(1-0.875**6)/0.125 = 17.6385498
    np.testing.assert_allclose(values, [17.6385498, 17.6385498])

  def test_probability_threshold_applied_recursively(self):
    game = pyspiel.load_game("kuhn_poker")
    state = game.new_initial_state()

    # Deal the highest card to player 0 and the lowest to player 1
    state.apply_action(2)
    state.apply_action(0)

    pi = policy.TabularPolicy(game)

    # Player 0 always checks initially
    pi.policy_for_key(state.information_state_string())[:] = [1.0, 0.0]

    # Player 1 checks with probability 0.75 and bets with probability 0.25
    response_state = state.child(0)
    pi.policy_for_key(
        response_state.information_state_string())[:] = [0.75, 0.25]

    # Player 0 always calls a bet
    call_state = response_state.child(1)
    pi.policy_for_key(call_state.information_state_string())[:] = [0.0, 1.0]

    exact_values = expected_game_score.policy_value(state, [pi] * 2)
    np.testing.assert_allclose(exact_values, [1.25, -1.25])

    pruned_values = expected_game_score.policy_value(
        state, [pi] * 2, probability_threshold=0.3)
    np.testing.assert_allclose(pruned_values, [0.75, -0.75])

    all_pruned_values = expected_game_score.policy_value(
        state, [pi] * 2, probability_threshold=0.8)
    self.assertIsInstance(all_pruned_values, np.ndarray)
    np.testing.assert_array_equal(all_pruned_values, [0.0, 0.0])

    boundary_values = expected_game_score.policy_value(
        state, [pi] * 2, probability_threshold=0.25)
    np.testing.assert_allclose(boundary_values, [0.75, -0.75])

    root_pruned_values = expected_game_score.policy_value(
        response_state, [pi] * 2, probability_threshold=0.8)
    self.assertIsInstance(root_pruned_values, np.ndarray)
    np.testing.assert_array_equal(root_pruned_values, [0.0, 0.0])


if __name__ == "__main__":
  absltest.main()
