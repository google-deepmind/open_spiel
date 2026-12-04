# Copyright 2026 DeepMind Technologies Limited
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

"""Tests for the game-specific functions for checkers."""

from absl import flags
from absl.testing import absltest
from absl.testing import parameterized
import numpy as np

import pyspiel
from open_spiel.python.utils import file_utils

FLAGS = flags.FLAGS

class GamesCheckersTest(parameterized.TestCase):

    def test_bindings_sim(self):
        game = pyspiel.load_game("checkers")
        state = game.new_initial_state()
        count = 0

        while count < 200 and not state.is_terminal():
            # print(state)
            count += 1
            legal_actions = state.legal_actions()
            for action in legal_actions:
               action_str = state.action_to_string(state.current_player(), action)
               pdn = state.action_to_pdn(action)
               # print(action, 'pdn', pdn, 'str', action_str)
               pdn_action = state.pdn_to_action(pdn)
               str_action = state.to_action(action_str)
               self.assertEqual(action, str_action)
               self.assertEqual(action, pdn_action)
            action = np.random.choice(legal_actions)
            state.apply_action(action)
        if count < 200:
          self.assertTrue(state.is_terminal())

        game = pyspiel.load_game("checkers", {"rows":6, "columns":10})
        state = game.new_initial_state()
        board = None
        count = 0
        self.assertEqual(state.get_rows(), 6)
        self.assertEqual(state.get_columns(), 10)

        while count < 200 and not state.is_terminal():
            # print(state)
            count += 1
            legal_actions = state.legal_actions()
            for action in legal_actions:
               action_str = state.action_to_string(state.current_player(), action)
               pdn = state.action_to_pdn(action)
               # print(action, 'pdn', pdn, 'str', action_str)
               pdn_action = state.pdn_to_action(pdn)
               str_action = state.to_action(action_str)
               self.assertEqual(action, str_action)
               self.assertEqual(action, pdn_action)
            action = np.random.choice(legal_actions)
            state.apply_action(action)
        if count < 200:
          self.assertTrue(state.is_terminal())

    def test_undo(self):
        game = pyspiel.load_game("checkers")
        state = game.new_initial_state()
        state.apply_action(state.to_action("c3d4"))
        state.apply_action(state.to_action("b6a5"))
        state.apply_action(state.to_action("b2c3"))
        state.apply_action(state.to_action("h6g5"))
        state.apply_action(state.to_action("d4e5"))
        player = state.current_player()
        hash = state.get_zobrist_hash()
        state.apply_action(state.to_action("f6d4"))
        middle = state.get_multiple_jump_piece()
        action = state.to_action("d4b2")
        state.apply_action(action)
        self.assertEqual(state.get_multiple_jump_piece(), -1)
        state.undo_action(player, action)
        self.assertEqual(middle, state.get_multiple_jump_piece())

    def test_repetition(self):
        game = pyspiel.load_game("checkers")
        state = game.new_initial_state('0...*......................................................8.....')
        state.apply_action(state.to_action("c1d2"))
        state.apply_action(state.to_action("d8c7"))
        state.apply_action(state.to_action("d2c1"))
        state.apply_action(state.to_action("c7d8"))
        state.apply_action(state.to_action("c1d2"))
        state.apply_action(state.to_action("d8c7"))
        state.apply_action(state.to_action("d2c1"))
        self.assertFalse(state.is_terminal())
        state.apply_action(state.to_action("c7d8"))
        self.assertTrue(state.is_terminal())
        self.assertEqual(state.returns(), [0,0])


if __name__ == "__main__":
  np.random.seed(87375711)
  absltest.main()
