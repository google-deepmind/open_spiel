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

"""Enumerates RoRo pricing payoffs and best responses for local comparison."""

import argparse
import itertools
import json

import pyspiel


def _load_game(params_path):
  if not params_path:
    return pyspiel.load_game("roro_pricing")
  with open(params_path, "r", encoding="utf-8") as handle:
    params = json.load(handle)
  return pyspiel.load_game("roro_pricing", params)


def _action_labels(game):
  root = game.new_initial_state()
  player0_actions = root.legal_actions()
  player1_state = root.child(player0_actions[0])
  player1_actions = player1_state.legal_actions()
  return {
      0: {action: root.action_to_string(0, action) for action in player0_actions},
      1: {
          action: player1_state.action_to_string(1, action)
          for action in player1_actions
      },
  }


def _enumerate_payoffs(game):
  root = game.new_initial_state()
  payoffs = {}
  for action0 in root.legal_actions():
    for action1 in root.child(action0).legal_actions():
      state = game.new_initial_state()
      state.apply_action(action0)
      state.apply_action(action1)
      payoffs[(action0, action1)] = state.returns()
  return payoffs


def _best_responses(payoffs, player0_actions, player1_actions):
  p0_best = {}
  p1_best = {}
  for action1 in player1_actions:
    values = [(action0, payoffs[(action0, action1)][0]) for action0 in player0_actions]
    best_value = max(value for _, value in values)
    p0_best[action1] = [action for action, value in values if value == best_value]
  for action0 in player0_actions:
    values = [(action1, payoffs[(action0, action1)][1]) for action1 in player1_actions]
    best_value = max(value for _, value in values)
    p1_best[action0] = [action for action, value in values if value == best_value]
  return p0_best, p1_best


def _pure_nash(player0_best, player1_best):
  equilibria = []
  for action0, replies1 in player1_best.items():
    for action1 in replies1:
      if action0 in player0_best[action1]:
        equilibria.append((action0, action1))
  return equilibria


def _compare_with_external(result, labels, external_path):
  if not external_path:
    return
  with open(external_path, "r", encoding="utf-8") as handle:
    external = json.load(handle)
  print("\nExternal comparison payload:")
  print(json.dumps(external, indent=2, sort_keys=True))
  print("\nOpenSpiel action labels:")
  print(json.dumps(labels, indent=2, sort_keys=True))
  print("\nOpenSpiel result payload:")
  print(json.dumps(result, indent=2, sort_keys=True))


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument(
      "--params_json",
      help="Optional JSON file containing pyspiel.load_game parameters.")
  parser.add_argument(
      "--external_result_json",
      help="Optional JSON payload from the external best-response implementation.")
  args = parser.parse_args()

  game = _load_game(args.params_json)
  labels = _action_labels(game)
  payoffs = _enumerate_payoffs(game)
  player0_actions = sorted(labels[0])
  player1_actions = sorted(labels[1])
  player0_best, player1_best = _best_responses(
      payoffs, player0_actions, player1_actions)
  equilibria = _pure_nash(player0_best, player1_best)

  result = {
      "player0_actions": labels[0],
      "player1_actions": labels[1],
      "payoffs": {
          f"{action0},{action1}": payoffs[(action0, action1)]
          for action0, action1 in itertools.product(player0_actions, player1_actions)
      },
      "player0_best_responses_to_player1_action": player0_best,
      "player1_best_responses_to_player0_action": player1_best,
      "pure_nash_equilibria": equilibria,
  }
  print(json.dumps(result, indent=2, sort_keys=True))
  _compare_with_external(result, labels, args.external_result_json)


if __name__ == "__main__":
  main()
