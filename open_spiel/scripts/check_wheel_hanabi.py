# Copyright 2026 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Check that the installed release wheel can play a turn of Hanabi."""

import pyspiel


def main():
  if "hanabi" not in pyspiel.registered_names():
    raise RuntimeError("The OpenSpiel wheel is missing Hanabi.")

  game = pyspiel.load_game("hanabi", {"players": 2, "hand_size": 5})
  state = game.new_initial_state()
  # Deal both hands deterministically using only available cards.
  for _ in range(10):
    action, _ = state.chance_outcomes()[0]
    state.apply_action(action)

  player = state.current_player()
  if player not in (0, 1) or not state.legal_actions():
    raise RuntimeError("Hanabi did not produce a playable initial hand.")
  if len(state.observation_tensor(player)) != game.observation_tensor_size():
    raise RuntimeError("Unexpected Hanabi observation size.")
  state.apply_action(state.legal_actions()[0])


if __name__ == "__main__":
  main()
