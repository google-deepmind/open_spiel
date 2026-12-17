// Copyright 2019 DeepMind Technologies Limited
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Contributed by Wannes Meert, Giuseppe Marra, and Pieter Robberechts
// for the KU Leuven course Machine Learning: Project.

#include <iostream>
#include <memory>
#include <vector>

#include "open_spiel/game_parameters.h"
#include "open_spiel/spiel.h"
#include "open_spiel/spiel_utils.h"
#include "open_spiel/tests/basic_tests.h"

namespace open_spiel {
namespace dots_and_boxes {
namespace {

namespace testing = open_spiel::testing;

void BasicDotsAndBoxesTests() {
  std::cout << "Test dots and boxes\n";
  testing::LoadGameTest("dots_and_boxes");
  testing::NoChanceOutcomesTest(*LoadGame("dots_and_boxes"));
  testing::RandomSimTest(*LoadGame("dots_and_boxes"), 100);
  testing::RandomSimTestWithUndo(*LoadGame("dots_and_boxes"), 10);
}

std::shared_ptr<const Game> LoadBoard(int num_rows, int num_cols,
                                      bool utility_margin) {
  return LoadGame("dots_and_boxes",
                  {{"num_rows", GameParameter(num_rows)},
                   {"num_cols", GameParameter(num_cols)},
                   {"utility_margin", GameParameter(utility_margin)}});
}

void CheckSameState(const State& state, const State& expected) {
  SPIEL_CHECK_EQ(state.ToString(), expected.ToString());
  SPIEL_CHECK_TRUE(state.ObservationTensor(0) == expected.ObservationTensor(0));
  SPIEL_CHECK_EQ(state.CurrentPlayer(), expected.CurrentPlayer());
  SPIEL_CHECK_EQ(state.LegalActions(), expected.LegalActions());
  SPIEL_CHECK_EQ(state.History(), expected.History());
  SPIEL_CHECK_EQ(state.MoveNumber(), expected.MoveNumber());
  SPIEL_CHECK_EQ(state.Returns(), expected.Returns());
}

// Applies `actions`, then applies, undoes and reapplies `last_action`.
std::unique_ptr<State> ApplyUndoReapply(const Game& game,
                                        const std::vector<Action>& actions,
                                        Action last_action) {
  std::unique_ptr<State> state = game.NewInitialState();
  for (Action action : actions) state->ApplyAction(action);
  std::unique_ptr<State> before = state->Clone();
  state->ApplyAction(last_action);
  state->UndoAction(before->CurrentPlayer(), last_action);
  CheckSameState(*state, *before);
  state->ApplyAction(last_action);
  return state;
}

void UndoKeepsOtherLineOfCellTest() {
  // Actions 0 and 6 are the top and left line of the top left box.
  std::shared_ptr<const Game> game = LoadBoard(2, 2, /*utility_margin=*/false);
  ApplyUndoReapply(*game, {0}, 6);
  ApplyUndoReapply(*game, {6}, 0);
}

void UndoRevertsCompletedBoxesTest() {
  // One box, completed by its right (3) or bottom (1) line.
  std::shared_ptr<const Game> game = LoadBoard(1, 1, /*utility_margin=*/true);
  SPIEL_CHECK_EQ(ApplyUndoReapply(*game, {0, 1, 2}, 3)->PlayerReturn(1), 1);
  SPIEL_CHECK_EQ(ApplyUndoReapply(*game, {0, 2, 3}, 1)->PlayerReturn(1), 1);

  // Two boxes, both completed by the vertical line between them.
  game = LoadBoard(1, 2, /*utility_margin=*/true);
  SPIEL_CHECK_EQ(
      ApplyUndoReapply(*game, {0, 1, 2, 3, 4, 6}, 5)->PlayerReturn(0), 2);

  // Two boxes, both completed by the horizontal line between them.
  game = LoadBoard(2, 1, /*utility_margin=*/true);
  SPIEL_CHECK_EQ(
      ApplyUndoReapply(*game, {0, 2, 3, 4, 5, 6}, 1)->PlayerReturn(0), 2);
}

}  // namespace
}  // namespace dots_and_boxes
}  // namespace open_spiel

int main(int argc, char** argv) {
  open_spiel::dots_and_boxes::BasicDotsAndBoxesTests();
  open_spiel::dots_and_boxes::UndoKeepsOtherLineOfCellTest();
  open_spiel::dots_and_boxes::UndoRevertsCompletedBoxesTest();
}
