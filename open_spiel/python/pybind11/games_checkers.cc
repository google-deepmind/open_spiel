// Copyright 2026 DeepMind Technologies Limited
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

#include "open_spiel/python/pybind11/games_checkers.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include "open_spiel/games/checkers/checkers.h"
#include "open_spiel/spiel.h"
#include "pybind11/cast.h"
#include "pybind11/pybind11.h"

namespace py = ::pybind11;
using open_spiel::Game;
using open_spiel::State;
using open_spiel::checkers::CheckersGame;
using open_spiel::checkers::CheckersState;

void open_spiel::init_pyspiel_games_checkers(py::module& m) {


  py::classh<CheckersState, State>(m, "CheckersState")
		  .def("to_custom_board", &CheckersState::ToCustomBoard)
		  .def("get_rows", &CheckersState::GetRows)
		  .def("get_columns", &CheckersState::GetColumns)
		  .def("pdn_to_action", &CheckersState::PDNToAction)
		  .def("action_to_pdn", &CheckersState::ActionToPDN)
		  .def("get_moves_without_progress", &CheckersState::GetMovesWithoutProgress)
		  .def("get_multiple_jump_piece", &CheckersState::GetMultipleJumpPiece)
		  .def("get_zobrist_hash", &CheckersState::GetZobristHash)
		  .def("to_action", &CheckersState::StringToAction)
			      // Pickle support
      .def(py::pickle(
          [](const CheckersState& state) {  // __getstate__
            return SerializeGameAndState(*state.GetGame(), state);
          },
          [](const std::string& data) {  // __setstate__
            std::pair<std::shared_ptr<const Game>, std::unique_ptr<State>>
                game_and_state = DeserializeGameAndState(data);
            return dynamic_cast<CheckersState*>(game_and_state.second.release());
          }));


  py::classh<CheckersGame, Game>(m, "CheckersGame")
      .def("is_three_move_ballot", &CheckersGame::Is3MoveBallot)
			.def(py::pickle(
          [](std::shared_ptr<const CheckersGame> game) {  // __getstate__
            return game->ToString();
          },
          [](const std::string& data) {  // __setstate__
            return std::dynamic_pointer_cast<CheckersGame>(
                std::const_pointer_cast<Game>(LoadGame(data)));
          }));

}
