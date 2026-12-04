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

#include "open_spiel/games/checkers/checkers.h"

#include <array>
#include <memory>
#include <numeric>
#include <ostream>
#include <string>
#include <vector>

#include "absl/types/span.h"
#include "absl/strings/str_cat.h"
#include "open_spiel/game_parameters.h"
#include "open_spiel/observer.h"
#include "open_spiel/spiel.h"
#include "open_spiel/spiel_globals.h"
#include "open_spiel/spiel_utils.h"
#include "open_spiel/utils/tensor_view.h"

namespace open_spiel {
namespace checkers {
namespace {

// Number of rows with pieces for each player
constexpr int kNumRowsWithPieces = 3;
// Types of moves: normal & capture
constexpr int kNumMoveType = 2;
// Number of unique directions each piece can take.
constexpr int kNumDirections = 4;

// Index 0: Direction is diagonally up-left.
// Index 1: Direction is diagonally up-right.
// Index 2: Direction is diagonally down-right.
// Index 3: Direction is diagonally down-left.
constexpr std::array<int, kNumDirections> kDirRowOffsets = {{-1, -1, 1, 1}};
constexpr std::array<int, kNumDirections> kDirColumnOffsets = {{-1, 1, 1, -1}};

// Facts about the game.
const GameType kGameType{/*short_name=*/"checkers",
                         /*long_name=*/"Checkers",
                         GameType::Dynamics::kSequential,
                         GameType::ChanceMode::kDeterministic,
                         GameType::Information::kPerfectInformation,
                         GameType::Utility::kZeroSum,
                         GameType::RewardModel::kTerminal,
                         /*max_num_players=*/2,
                         /*min_num_players=*/2,
                         /*provides_information_state_string=*/true,
                         /*provides_information_state_tensor=*/false,
                         /*provides_observation_string=*/true,
                         /*provides_observation_tensor=*/true,
                         /*parameter_specification=*/
                         {{"egocentric", GameParameter(kDefaultEgocentric)},
                          {"rows", GameParameter(kDefaultRows)},
                          {"columns", GameParameter(kDefaultColumns)},
                {"three_move_ballot", GameParameter(kDefaultThreeMoveBallot)}}
};

std::shared_ptr<const Game> Factory(const GameParameters& params) {
  return std::shared_ptr<const Game>(new CheckersGame(params));
}

REGISTER_SPIEL_GAME(kGameType, Factory);

RegisterSingleTensorObserver single_tensor(kGameType.short_name);

int StateToPlayer(CellState state) {
  switch (state) {
    case CellState::kWhite:
      return 0;
    case CellState::kBlack:
      return 1;
    default:
      SpielFatalError("No player id for this cell state");
  }
}

CellState CrownState(CellState state) {
  switch (state) {
    case CellState::kWhite:
      return CellState::kWhiteKing;
    case CellState::kBlack:
      return CellState::kBlackKing;
    default:
      SpielFatalError("Invalid state");
  }
}

PieceType StateToPiece(CellState state) {
  switch (state) {
    case CellState::kWhite:
    case CellState::kBlack:
      return PieceType::kMan;
    case CellState::kWhiteKing:
    case CellState::kBlackKing:
      return PieceType::kKing;
    default:
      SpielFatalError("Invalid state");
  }
}

CellState PlayerToState(Player player) {
  switch (player) {
    case 0:
      return CellState::kWhite;
    case 1:
      return CellState::kBlack;
    default:
      SpielFatalError(absl::StrCat("Invalid player id ", player));
  }
}

std::string StateToString(CellState state) {
  switch (state) {
    case CellState::kEmpty:
      return ".";
    case CellState::kWhite:
      return "o";
    case CellState::kBlack:
      return "+";
    case CellState::kWhiteKing:
      return "8";
    case CellState::kBlackKing:
      return "*";
    default:
      SpielFatalError("Unknown state.");
  }
}

CellState StringToState(char ch) {
  switch (ch) {
    case '.':
      return CellState::kEmpty;
    case 'o':
      return CellState::kWhite;
    case '+':
      return CellState::kBlack;
    case '8':
      return CellState::kWhiteKing;
    case '*':
      return CellState::kBlackKing;
    default:
      std::string error_string = "Unknown state: ";
      error_string.push_back(ch);
      SpielFatalError(error_string);
  }
}

CellState OpponentState(CellState state) {
  return PlayerToState(1 - StateToPlayer(state));
}

std::string RowLabel(int rows, int row) {
  int row_number = rows - row;
  std::string label = std::to_string(row_number);
  return label;
}

std::string ColumnLabel(int column) {
  std::string label = "";
  label += static_cast<char>('a' + column);
  return label;
}
uint64_t ZobristKey(uint64_t index) {
  // SplitMix64, using a fixed seed for reproducibility.
  uint64_t x = index + 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

}  // namespace

std::ostream& operator<<(std::ostream& stream, const CellState& state) {
  switch (state) {
    case CellState::kWhite:
      return stream << "White";
    case CellState::kBlack:
      return stream << "Black";
    case CellState::kWhiteKing:
      return stream << "WhiteKing";
    case CellState::kBlackKing:
      return stream << "BlackKing";
    case CellState::kEmpty:
      return stream << "Empty";
    default:
      SpielFatalError("Unknown cell state");
  }
}

CheckersState::CheckersState(std::shared_ptr<const Game> game, int rows,
                             int columns)
    : State(game), rows_(rows), columns_(columns) {
  SPIEL_CHECK_GE(rows_, 1);
  SPIEL_CHECK_GE(columns_, 1);
  SPIEL_CHECK_LE(rows_, 99);     // Only supports 1 and 2 digit row numbers.
  SPIEL_CHECK_LE(columns_, 26);  // Only 26 letters to represent columns.

  moves_without_progress_ = 0;
  board_ = std::vector<CellState>(rows_ * columns_, CellState::kEmpty);
  turn_history_info_ = {};

  for (int row = rows_ - 1; row >= 0; row--) {
    for (int column = 0; column < columns_; column++) {
      if ((row + column) % 2 == 1) {
        if (row >= 0 && row < kNumRowsWithPieces) {
          SetBoard(row, column, CellState::kBlack);
        } else if (row >= (rows_ - kNumRowsWithPieces)) {
          SetBoard(row, column, CellState::kWhite);
        }
      }
    }
  }
  initial_board_string_ = ToCustomBoard();
  const auto hash = ZobristHash();
  position_hash_history_.clear();
  position_hash_history_.push_back(hash);

}

Player CheckersState::CurrentPlayer() const {
  if (IsTerminal()) return kTerminalPlayerId;
  if (ParentGame()->Is3MoveBallot() && move_number_ == 0 && !set_custom_) {
    return kChancePlayerId;
  }
  return current_player_;
}

CellState CheckersState::CrownStateIfLastRowReached(int row, CellState state) {
  if (row == 0 && state == CellState::kWhite) {
    return CellState::kWhiteKing;
  }
  if (row == rows_ - 1 && state == CellState::kBlack) {
    return CellState::kBlackKing;
  }
  return state;
}

std::string CheckersState::ToCustomBoard() const {
  std::string result;
  result.reserve(1 + rows_ * columns_);
  if (ParentGame()->Is3MoveBallot() && move_number_ == 0 && !set_custom_) {
    result.push_back('2');  // indicate chance node
  } else {
    result.push_back('0' + current_player_);
  }

  for (CellState cell : board_) {
    result += StateToString(cell);
  }

  return result;
}

void CheckersState::SetCustomBoard(const std::string& board_string) {
  SPIEL_CHECK_EQ(rows_ * columns_, board_string.length() - 1);
  current_player_ = board_string[0] - '0';
  SPIEL_CHECK_GE(current_player_, 0);
  SPIEL_CHECK_LE(current_player_, 1);
  // Create the board from the board string. The characters 'o', '8' are White
  // (first player) & '+', '*' are Black (second player), and the character '.'
  // is an Empty cell. Population goes from top left to bottom right.
  for (int row = 0; row < rows_; row++) {
    for (int column = 0; column < columns_; column++) {
      char state_character = board_string[1 + row * columns_ + column];
      CellState state = StringToState(state_character);
      SetBoard(row, column, state);
    }
  }
  set_custom_ = true;
  initial_board_string_ = board_string;
  moves_without_progress_ = 0;
  multiple_jump_piece_ = kNoMultipleJumpsPossible;
  history_.clear();
  turn_history_info_.clear();
  move_number_ = 0;
  outcome_ = kInvalidPlayer;
  const auto hash = ZobristHash();
  position_hash_history_.clear();
  position_hash_history_.push_back(hash);
}

CheckersAction CheckersState::SpielActionToCheckersAction(Action action) const {
  std::vector<int> values = UnrankActionMixedBase(
      action, {rows_, columns_, kNumDirections, kNumMoveType});
  return CheckersAction(values[0], values[1], values[2], values[3]);
}

Action CheckersState::CheckersActionToSpielAction(CheckersAction move) const {
  std::vector<int> action_bases = {rows_, columns_, kNumDirections,
                                   kNumMoveType};
  return RankActionMixedBase(
      action_bases, {move.row, move.column, move.direction, move.move_type});
}

void CheckersState::DoApplyAction(Action action) {
  uint64_t hash = position_hash_history_.back();
  const int n = rows_ * columns_;

  auto toggle_piece = [&](int row, int col, CellState piece) {
    if (piece != CellState::kEmpty) {
      int square = row * columns_ + col;
      hash ^= ZobristKey(4 * square + static_cast<int>(piece) - 1);
    }
  };
  if (IsChanceNode()) {
    SPIEL_CHECK_TRUE(ParentGame()->Is3MoveBallot());
    std::string start_position = ParentGame()->ThreeMoveBallotLookup(action);
    SetCustomBoard(start_position);
    return;
  }
  CheckersAction checkers_action = SpielActionToCheckersAction(action);
  SPIEL_CHECK_TRUE(InBounds(checkers_action.row, checkers_action.column));

  int end_row, end_column;
  int previous_moves_without_progress = moves_without_progress_;
  int previous_multiple_jump_piece = multiple_jump_piece_;
  multiple_jump_piece_ = kNoMultipleJumpsPossible;
  moves_without_progress_++;
  CellState piece = BoardAt(checkers_action.row, checkers_action.column);
  if (piece == CellState::kWhite || piece == CellState::kBlack) {
        moves_without_progress_ = 0;
  }
  toggle_piece(checkers_action.row, checkers_action.column, piece);

  switch (checkers_action.move_type) {
    case MoveType::kNormal:
      end_row = checkers_action.row + kDirRowOffsets[checkers_action.direction];
      end_column =
          checkers_action.column + kDirColumnOffsets[checkers_action.direction];
      SPIEL_CHECK_TRUE(InBounds(end_row, end_column));
      SPIEL_CHECK_EQ(BoardAt(end_row, end_column), CellState::kEmpty);
      turn_history_info_.push_back(TurnHistoryInfo(
          action, current_player_, PieceType::kMan,
          StateToPiece(BoardAt(checkers_action.row, checkers_action.column)),
          previous_moves_without_progress, previous_multiple_jump_piece));
      SetBoard(
          end_row, end_column,
          CrownStateIfLastRowReached(
              end_row, BoardAt(checkers_action.row, checkers_action.column)));
      SetBoard(checkers_action.row, checkers_action.column, CellState::kEmpty);
      break;
    case MoveType::kCapture:
      end_row =
          checkers_action.row + kDirRowOffsets[checkers_action.direction] * 2;
      end_column = checkers_action.column +
                   kDirColumnOffsets[checkers_action.direction] * 2;
      SPIEL_CHECK_TRUE(InBounds(end_row, end_column));
      SPIEL_CHECK_EQ(BoardAt(end_row, end_column), CellState::kEmpty);
      PieceType captured_piece =
          StateToPiece(BoardAt((checkers_action.row + end_row) / 2,
                               (checkers_action.column + end_column) / 2));
      turn_history_info_.push_back(TurnHistoryInfo(
          action, current_player_, captured_piece,
          StateToPiece(BoardAt(checkers_action.row, checkers_action.column)),
          previous_moves_without_progress, previous_multiple_jump_piece));
      int captured_row = (checkers_action.row + end_row) / 2;
      int captured_col = (checkers_action.column + end_column) / 2;

      toggle_piece(captured_row, captured_col,
        BoardAt(captured_row, captured_col));
      SetBoard(captured_row, captured_col, CellState::kEmpty);
      CellState end_state = CrownStateIfLastRowReached(
          end_row, BoardAt(checkers_action.row, checkers_action.column));
      SetBoard(end_row, end_column, end_state);
      bool piece_crowned =
          BoardAt(checkers_action.row, checkers_action.column) != end_state;
      SetBoard(checkers_action.row, checkers_action.column, CellState::kEmpty);
      moves_without_progress_ = 0;

      // Check if multiple jump is possible for the piece that made the
      // last capture. If that is the case, then the current player gets
      // to move again with LegalActions restricted to multiple jump moves
      // for this piece.
      if (!piece_crowned) {
        std::vector<Action> moves = LegalActions();
        for (Action action : moves) {
          CheckersAction move = SpielActionToCheckersAction(action);
          if (move.row == end_row && move.column == end_column &&
              move.move_type == MoveType::kCapture) {
            multiple_jump_piece_ = end_row * rows_ + end_column;
            break;
          }
        }
      }
      break;
  }
  toggle_piece(end_row, end_column, BoardAt(end_row, end_column));

  if (multiple_jump_piece_ == kNoMultipleJumpsPossible) {
    current_player_ = 1 - current_player_;
  }
  if (previous_multiple_jump_piece != kNoMultipleJumpsPossible) {
    hash ^= ZobristKey(4 * n + 1 + previous_multiple_jump_piece);
  }
  if (multiple_jump_piece_ != kNoMultipleJumpsPossible) {
    hash ^= ZobristKey(4 * n + 1 + multiple_jump_piece_);
  }

  if (current_player_ != turn_history_info_.back().player) {
    hash ^= ZobristKey(4 * n);
  }

  SPIEL_CHECK_EQ(hash, ZobristHash());
  position_hash_history_.push_back(hash);

  if (!IsThreefoldRepetition() && LegalActions().empty()) {
    outcome_ = 1 - current_player_;
  }
}

std::string CheckersState::ActionToString(Player player,
                                          Action action_id) const {
  CheckersAction checkers_action = SpielActionToCheckersAction(action_id);
  if (player == kChancePlayerId) {
    return absl::StrCat("ballot_", action_id);
  }
  const int end_row =
      checkers_action.row + kDirRowOffsets[checkers_action.direction] *
                                (checkers_action.move_type + 1);
  const int end_column =
      checkers_action.column + kDirColumnOffsets[checkers_action.direction] *
                                   (checkers_action.move_type + 1);

  std::string action_string = absl::StrCat(
      ColumnLabel(checkers_action.column), RowLabel(rows_, checkers_action.row),
      ColumnLabel(end_column), RowLabel(rows_, end_row));

  return action_string;
}

std::string CheckersState::ActionToPDN(Action action_id) const {
  CheckersAction checkers_action = SpielActionToCheckersAction(action_id);
  const int end_row =
      checkers_action.row + kDirRowOffsets[checkers_action.direction] *
                                (checkers_action.move_type + 1);
  const int end_column =
      checkers_action.column + kDirColumnOffsets[checkers_action.direction] *
                                   (checkers_action.move_type + 1);
  return absl::StrCat(PDNSquare(checkers_action.row, checkers_action.column),
                    checkers_action.move_type == kCapture ? "x" : "-",
                    PDNSquare(end_row, end_column));

}

Action CheckersState::StringToAction(const std::string& move) const {
  for (Action action : LegalActions()) {
    if (ActionToString(CurrentPlayer(), action) == move) {
      return action;
    }
  }
  return kInvalidAction;
}

Action CheckersState::PDNToAction(const std::string& pdn) const {
  for (Action action : LegalActions()) {
    if (ActionToPDN(action) == pdn) {
      return action;
    }
  }
  return kInvalidAction;
}

bool CheckersState::IsThreefoldRepetition() const {
  const int n = position_hash_history_.size();
  if (n < 3) return false;

  const uint64_t hash = position_hash_history_.back();
  int repetitions = 1;

  const int start = std::max(0, n - 1 - moves_without_progress_);

  for (int i = start; i < n - 1; ++i) {
    if (position_hash_history_[i] == hash) {
      if (++repetitions == 3) return true;
    }
  }
  return false;
}


std::vector<Action> CheckersState::LegalActions() const {
  if (ParentGame()->Is3MoveBallot() &&
      move_number_ == 0 && !set_custom_) {
    std::vector<Action> actions(ParentGame()->MaxChanceOutcomes());
    std::iota(actions.begin(), actions.end(), 0);
    return actions;
  }

  if (moves_without_progress_ >= kMaxMovesWithoutProgress) {
    return {};
  }
  if (IsThreefoldRepetition()) {
    return {};
  }
  std::vector<Action> move_list, capture_move_list;
  CellState current_player_state = PlayerToState(current_player_);
  CellState current_player_crowned = CrownState(current_player_state);

  for (int row = 0; row < rows_; row++) {
    for (int column = 0; column < columns_; column++) {
      if (BoardAt(row, column) == current_player_state ||
          BoardAt(row, column) == current_player_crowned) {
        for (int direction = 0; direction < kNumDirections; direction++) {
          // Only crowned pieces can move in all 4 directions.
          if (BoardAt(row, column) == current_player_state &&
              ((current_player_ == 0 && direction > 1) ||
               (current_player_ == 1 && direction < 2))) {
            continue;
          }
          int adjacent_row = row + kDirRowOffsets[direction];
          int adjacent_column = column + kDirColumnOffsets[direction];

          if (InBounds(adjacent_row, adjacent_column)) {
            CellState adjacent_state = BoardAt(adjacent_row, adjacent_column);
            CellState opponent_state = OpponentState(current_player_state);
            CellState opponent_state_crowned = CrownState(opponent_state);

            if (adjacent_state == CellState::kEmpty) {
              CheckersAction move =
                  CheckersAction(row, column, direction, MoveType::kNormal);
              move_list.push_back(CheckersActionToSpielAction(move));
            } else if (adjacent_state == opponent_state ||
                       adjacent_state == opponent_state_crowned) {
              int jumping_row = adjacent_row + kDirRowOffsets[direction];
              int jumping_column =
                  adjacent_column + kDirColumnOffsets[direction];
              if (InBounds(jumping_row, jumping_column) &&
                  BoardAt(jumping_row, jumping_column) == CellState::kEmpty) {
                CheckersAction move =
                    CheckersAction(row, column, direction, MoveType::kCapture);
                capture_move_list.push_back(CheckersActionToSpielAction(move));
              }
            }
          }
        }
      }
    }
  }

  // If capture moves are possible, it's mandatory to play them.
  if (!capture_move_list.empty()) {
    if (multiple_jump_piece_ != kNoMultipleJumpsPossible) {
      int multiple_jump_piece_row = multiple_jump_piece_ / rows_;
      int multiple_jump_piece_column = multiple_jump_piece_ % rows_;
      std::vector<Action> multiple_move_list;
      for (Action action : capture_move_list) {
        CheckersAction move = SpielActionToCheckersAction(action);
        if (move.row == multiple_jump_piece_row &&
            move.column == multiple_jump_piece_column) {
          multiple_move_list.push_back(action);
        }
      }
      SPIEL_CHECK_GT(multiple_move_list.size(), 0);
      return multiple_move_list;
    }
    return capture_move_list;
  }
  return move_list;
}

bool CheckersState::InBounds(int row, int column) const {
  return (row >= 0 && row < rows_ && column >= 0 && column < columns_);
}

std::string CheckersState::ToString() const {
  std::string result;
  result.reserve((rows_ + 1) * (columns_ + 3));

  for (int r = 0; r < rows_; r++) {
    // Ensure the row labels are aligned.
    if (rows_ - r < 10 && rows_ >= 10) {
      absl::StrAppend(&result, " ");
    }
    absl::StrAppend(&result, RowLabel(rows_, r));

    for (int c = 0; c < columns_; c++) {
      absl::StrAppend(&result, StateToString(BoardAt(r, c)));
    }

    result.append("\n");
  }

  // Add an extra space to the bottom row
  // if the row labels take up two spaces.
  if (rows_ >= 10) {
    absl::StrAppend(&result, " ");
  }
  absl::StrAppend(&result, " ");

  for (int c = 0; c < columns_; c++) {
    absl::StrAppend(&result, ColumnLabel(c));
  }
  absl::StrAppend(&result, "\n");

  return result;
}

int CheckersState::ObservationPlane(CellState state, Player player,
                                    bool egocentric) const {
  int plane;
  switch (state) {
    case CellState::kWhite:
      plane = 0;
      break;
    case CellState::kWhiteKing:
      plane = 1;
      break;
    case CellState::kBlack:
      plane = 2;
      break;
    case CellState::kBlackKing:
      plane = 3;
      break;
    case CellState::kEmpty:
    default:
      return 4;
  }
  if (egocentric && player == Player{1}) {
    plane = (plane < 2) ? (plane + 2) : (plane - 2);
  }
  return plane;
}

bool CheckersState::IsTerminal() const { return LegalActions().empty(); }

std::vector<double> CheckersState::Returns() const {
  if (outcome_ == kInvalidPlayer ||
      moves_without_progress_ >= kMaxMovesWithoutProgress) {
    return {0., 0.};
  } else if (outcome_ == Player{0}) {
    return {1.0, -1.0};
  } else if (outcome_ == Player{1}) {
    return {-1.0, 1.0};
  }
  return {0., 0.};
}

std::string CheckersState::InformationStateString(Player player) const {
  SPIEL_CHECK_GE(player, 0);
  SPIEL_CHECK_LT(player, num_players_);
  return HistoryString();
}

std::string CheckersState::ObservationString(Player player) const {
  SPIEL_CHECK_GE(player, 0);
  SPIEL_CHECK_LT(player, num_players_);
  return ToString();
}

void CheckersState::ObservationTensor(Player player,
                                      absl::Span<float> values) const {
  SPIEL_CHECK_GE(player, 0);
  SPIEL_CHECK_LT(player, num_players_);

  TensorView<3> view(values, {kCellStates + 1, rows_, columns_}, true);

  const auto& game = down_cast<const CheckersGame&>(*game_);

  // Observation Tensor Representation:
  //  Plane 0: 1's where player X's pieces are, 0's elsewhere.
  //  Plane 1: 1's where player X's crowned pieces are, 0's elsewhere.
  //  Plane 2: 1's where player Y's pieces are, 0's elsewhere.
  //  Plane 3: 1's where player Y's crowned pieces are, 0's elsewhere.
  //  Plane 4: 1's where the empty cells are, 0's elsewhere.

  // Which players corresponds to X and Y depends on whether egocentric is set
  // in the game. If true: X is the observing player, Y is the opponent.
  // If false: X is player 0, Y is player 1.

  // Use the same egocentric logic for the player on the move plane
  const float to_move =
      game.egocentric()
          ? static_cast<float>(current_player_ == player)
          : static_cast<float>(current_player_ == 1);
  for (int row = 0; row < rows_; row++) {
    for (int column = 0; column < columns_; column++) {
      int plane = ObservationPlane(BoardAt(row, column), player,
                                   game.egocentric());
      view[{plane, row, column}] = 1.0;
      view[{kCellStates, row, column}] = to_move;
    }
  }
}

CellState GetPieceStateFromTurnHistory(Player player, int piece_type) {
  return piece_type == PieceType::kMan ? PlayerToState(player)
                                       : CrownState(PlayerToState(player));
}

void CheckersState::UndoAction(Player player, Action action) {
  SPIEL_CHECK_FALSE(turn_history_info_.empty());
  CheckersAction move = SpielActionToCheckersAction(action);
  const TurnHistoryInfo& thi = turn_history_info_.back();
  SPIEL_CHECK_EQ(thi.player, player);
  SPIEL_CHECK_EQ(thi.action, action);
  current_player_ = player;
  outcome_ = kInvalidPlayer;
  move_number_--;
  moves_without_progress_ = thi.previous_moves_without_progress;
  multiple_jump_piece_ = thi.previous_multiple_jump_piece;

  int end_row, end_column;
  CellState player_piece =
      GetPieceStateFromTurnHistory(player, thi.player_piece_type);

  switch (move.move_type) {
    case MoveType::kNormal:
      end_row = move.row + kDirRowOffsets[move.direction];
      end_column = move.column + kDirColumnOffsets[move.direction];
      SetBoard(move.row, move.column, player_piece);
      SetBoard(end_row, end_column, CellState::kEmpty);
      break;
    case MoveType::kCapture:
      end_row = move.row + kDirRowOffsets[move.direction] * 2;
      end_column = move.column + kDirColumnOffsets[move.direction] * 2;
      SetBoard(move.row, move.column, player_piece);
      SetBoard(end_row, end_column, CellState::kEmpty);
      CellState captured_piece =
          GetPieceStateFromTurnHistory(1 - player, thi.captured_piece_type);
      SetBoard((move.row + end_row) / 2, (move.column + end_column) / 2,
               captured_piece);
      break;
  }
  turn_history_info_.pop_back();
  history_.pop_back();
  position_hash_history_.pop_back();
}

ActionsAndProbs CheckersState::ChanceOutcomes() const {
  SPIEL_CHECK_TRUE(IsChanceNode());
  const int n = ParentGame()->MaxChanceOutcomes();
  ActionsAndProbs outcomes;
  for (Action a = 0; a < n; ++a) {
    outcomes.emplace_back(a, 1.0 / n);
  }
  return outcomes;
}

uint64_t CheckersState::ZobristHash() const {
  uint64_t hash = 0;
  const int n = rows_ * columns_;

  for (int square = 0; square < n; ++square) {
    CellState piece = board_[square];
    if (piece == CellState::kEmpty) continue;

    // CellState values are 1 through 4 for occupied squares.
    uint64_t index = 4 * square + (static_cast<int>(piece) - 1);
    hash ^= ZobristKey(index);
  }

  // Player to move.
  if (current_player_ == 1) {
    hash ^= ZobristKey(4 * n);
  }

  // Forced continuation of a multiple jump.
  if (multiple_jump_piece_ != kNoMultipleJumpsPossible) {
    hash ^= ZobristKey(4 * n + 1 + multiple_jump_piece_);
  }

  return hash;
}

CheckersGame::CheckersGame(const GameParameters& params)
    : Game(kGameType, params),
      egocentric_(ParameterValue<bool>("egocentric")),
      rows_(ParameterValue<int>("rows")),
      columns_(ParameterValue<int>("columns")),
      three_move_ballot_(ParameterValue<bool>("three_move_ballot")) {
        if (three_move_ballot_) {
          SPIEL_CHECK_EQ(rows_, 8);
          SPIEL_CHECK_EQ(columns_, 8);
          initial_positions_ = ThreeMoveBallotStartingPositions();
        }
      }

int CheckersGame::NumDistinctActions() const {
  return rows_ * columns_ * kNumDirections * kNumMoveType;
}

int CheckersGame::MaxChanceOutcomes() const {
  if (three_move_ballot_) {
    return initial_positions_.size();
  }
  return 0;
}  

}  // namespace checkers
}  // namespace open_spiel
