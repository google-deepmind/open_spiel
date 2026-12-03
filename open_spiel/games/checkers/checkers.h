// Copyright 2022 DeepMind Technologies Limited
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

#ifndef OPEN_SPIEL_GAMES_CHECKERS_H_
#define OPEN_SPIEL_GAMES_CHECKERS_H_

// Implementation of the board game Checkers.
// https://en.wikipedia.org/wiki/Checkers
//
// Some notes about this implementation:
// - Capturing:
//     When capturing an opponent's piece is possible, capturing is mandatory
//     in this implementation.
// - Drawing:
//     Game is drawn if no pieces have been removed in 40 moves
//     http://www.flyordie.com/games/help/checkers/en/games_rules_checkers.html
// - Custom board dimensions:
//     Dimensions of the board can be customised by calling the
//     CheckersState(rows, columns) constructer with the desired
//     number of rows and columns
//
// Parameters:
//     rows           int    Number of rows in the board (default: 8)
//     columns        int    Number of columns in the board (default: 8)
//     egocentric    bool    If true, the order of planes in observation tensor
//                           is player-relative, starting with the observing
//                           player's plane (default: false)

#include <cstdint>
#include <memory>
#include <ostream>
#include <string>
#include <vector>

#include "absl/types/optional.h"
#include "absl/types/span.h"
#include "open_spiel/game_parameters.h"
#include "open_spiel/spiel.h"
#include "open_spiel/spiel_globals.h"
#include "open_spiel/spiel_utils.h"


namespace open_spiel {
namespace checkers {

constexpr bool kDefaultEgocentric = false;
constexpr int kNumPlayers = 2;
constexpr int kDefaultRows = 8;
constexpr int kDefaultColumns = 8;
constexpr bool kDefaultThreeMoveBallot = false;
constexpr int kMaxMovesWithoutProgress = 80;
// Empty, White, WhiteKing, Black and BlackKing.
constexpr int kCellStates = 5;
constexpr int kNoMultipleJumpsPossible = -1;

std::vector<std::string> ThreeMoveBallotStartingPositions();

// State of a cell.
enum class CellState {
  kEmpty,      // Represented by ' '.
  kWhite,      // Represented by 'o'.
  kBlack,      // Represented by '+'.
  kWhiteKing,  // Represented by '8'.
  kBlackKing,  // Represented by '*'.
};

struct CheckersAction {
  int row;
  int column;
  int direction;
  int move_type;
  CheckersAction(int _row, int _column, int _direction, int _move_type)
      : row(_row),
        column(_column),
        direction(_direction),
        move_type(_move_type) {}
};

// Types of moves.
enum MoveType {
  kNormal = 0,
  kCapture = 1,
};

// Types of pieces.
enum PieceType {
  kMan = 0,
  kKing = 1,
};

// This is a small helper to track historical turn info not stored in the moves.
// It is only needed for proper implementation of Undo.
struct TurnHistoryInfo {
  Action action;
  Player player;
  // set to kMan if not a capture move
  PieceType captured_piece_type;
  PieceType player_piece_type;
  int previous_moves_without_progress;
  int previous_multiple_jump_piece;
  TurnHistoryInfo(Action _action, Player _player,
                PieceType _captured_piece_type, PieceType _player_piece_type,
                int _previous_moves_without_progress,
                int _previous_multiple_jump_piece)
      : action(_action),
        player(_player),
        captured_piece_type(_captured_piece_type),
        player_piece_type(_player_piece_type),
        previous_moves_without_progress(_previous_moves_without_progress),
        previous_multiple_jump_piece(_previous_multiple_jump_piece) {}
};

class CheckersGame;

// State of an in-play game.
class CheckersState : public State {
 public:
  explicit CheckersState(std::shared_ptr<const Game> game, int rows,
                         int columns);
  Player CurrentPlayer() const override;
  std::string ToString() const override;
  bool IsTerminal() const override;
  std::vector<double> Returns() const override;
  std::string InformationStateString(Player player) const override;
  std::string ObservationString(Player player) const override;
  void ObservationTensor(Player player,
                         absl::Span<float> values) const override;
  std::unique_ptr<State> Clone() const override {
    return std::unique_ptr<State>(new CheckersState(*this));
  }
  void UndoAction(Player player, Action action) override;
  ActionsAndProbs ChanceOutcomes() const override;
  std::string ToCustomBoard() const;
  bool InBounds(int row, int column) const;
  void SetCustomBoard(const std::string& board_string);
  CellState CrownStateIfLastRowReached(int row, CellState state);
  CheckersAction SpielActionToCheckersAction(Action action) const;
  Action CheckersActionToSpielAction(CheckersAction move) const;
  void SetBoard(int row, int column, CellState state) {
    board_[row * columns_ + column] = state;
  }
  CellState BoardAt(int row, int column) const {
    return board_[row * columns_ + column];
  }
  const CheckersGame* ParentGame() const {
    return down_cast<const CheckersGame*>(GetGame().get());
  }
  bool IsThreefoldRepetition() const;
  std::vector<Action> LegalActions() const override;
  std::string ActionToString(Player player, Action action_id) const override;
  Action StringToAction(const std::string& move) const;
  std::string ActionToPDN(Action action_id) const;
  Action PDNToAction(const std::string& pdn) const;
  uint64_t ZobristHash() const;
  int ObservationPlane(CellState state, Player player, bool egocentric) const;
  int GetRows() const { return rows_; }
  int GetColumns() const { return columns_; }
  int PDNSquare(int row, int col) const {
    return row * (columns_ / 2) + col / 2 + 1;
  }

  // Backward compatibility
  int GetRow() const { return GetRows(); }
  int GetCollumn() const { return GetColumns(); }
  int GetCellState() const { return kCellStates; }
  int GetMovesWithoutProgress() const { return moves_without_progress_; }
  int GetMultipleJumpPiece() const { return multiple_jump_piece_; }
  uint64_t GetZobristHash() const { 
    return position_hash_history_.empty() ? ZobristHash()
      : position_hash_history_.back(); 
  }

 protected:
  void DoApplyAction(Action action) override;

 private:
  Player current_player_ = 0;  // Player zero (White, 'o') goes first.
  Player outcome_ = kInvalidPlayer;
  // Piece in the board who can do multiple jump.
  // Represented by row * rows_ + column
  int multiple_jump_piece_ = kNoMultipleJumpsPossible;
  int rows_;
  int columns_;
  int moves_without_progress_;
  bool set_custom_ = false;
  std::string initial_board_string_;
  std::vector<CellState> board_;
  std::vector<TurnHistoryInfo> turn_history_info_;  // Info needed for Undo.
  std::vector<uint64_t> position_hash_history_;
};

// Game object.
class CheckersGame : public Game {
 public:
  explicit CheckersGame(const GameParameters& params);
  int NumDistinctActions() const override;
  std::unique_ptr<State> NewInitialState() const override {
    return absl::make_unique<CheckersState>(shared_from_this(), rows_,
                                            columns_);
  }
  std::unique_ptr<State> NewInitialState(
    const std::string& position) const override {
    auto state = NewInitialState();
    down_cast<CheckersState*>(state.get())->SetCustomBoard(position);
    return state;
  }
  int NumPlayers() const override { return kNumPlayers; }
  double MinUtility() const override { return -1; }
  absl::optional<double> UtilitySum() const override { return 0; }
  double MaxUtility() const override { return 1; }
  std::vector<int> ObservationTensorShape() const override {
    return {kCellStates + 1, rows_, columns_};
  }
  // There is arbitrarily chosen number to ensure the game is finite.
  int MaxGameLength() const override { return 1000; }
  int MaxChanceOutcomes() const override;  // for three_move_ballot
  Action StringToAction(const std::string& move) const;

  bool egocentric() const { return egocentric_; }
  int rows() const { return rows_; }
  int columns() const { return columns_; }
  bool Is3MoveBallot() const { return three_move_ballot_; }
  std::string ThreeMoveBallotLookup(int index) const {
    SPIEL_CHECK_GE(index, 0);
    SPIEL_CHECK_LT(index, initial_positions_.size());
    return initial_positions_[index];
  }


 private:
  const bool egocentric_;
  const int rows_;
  const int columns_;
  const bool three_move_ballot_;
  std::vector<std::string> initial_positions_;
};

std::ostream& operator<<(std::ostream& stream, const CellState& state);

}  // namespace checkers
}  // namespace open_spiel

#endif  // OPEN_SPIEL_GAMES_CHECKERS_H_
