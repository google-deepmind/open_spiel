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

#include "open_spiel/games/crazyhouse/crazyhouse_board.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/ascii.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
#include "absl/types/optional.h"
#include "open_spiel/games/crazyhouse/crazyhouse_common.h"
#include "open_spiel/spiel_utils.h"

namespace open_spiel {
namespace crazyhouse {
namespace {
constexpr const char* kShredderWhiteCastlingFiles = "ABCDEFGH";
constexpr const char* kShredderBlackCastlingFiles = "abcdefgh";

inline PieceType PromotedType(PieceType type) {
  switch (type) {
    case PieceType::kKnight:
      return PieceType::kKnightP;
    case PieceType::kBishop:
      return PieceType::kBishopP;
    case PieceType::kRook:
      return PieceType::kRookP;
    case PieceType::kQueen:
      return PieceType::kQueenP;
    default:
      SpielFatalError("Invalid piece type for promotion");
      return PieceType::kKnightP;  // Unreachable, but silences compiler
  }
}

}  // namespace

bool IsMoveCharacter(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
         (c >= '0' && c <= '9');
}

std::pair<std::string, std::string> SplitAnnotations(const std::string& move) {
  for (int i = 0; i < move.size(); ++i) {
    if (!IsMoveCharacter(move[i])) {
      return {move.substr(0, i), std::string(absl::ClippedSubstr(move, i))};
    }
  }
  return {move, ""};
}

std::string ColorToString(Color c) {
  switch (c) {
    case Color::kBlack:
      return "black";
    case Color::kWhite:
      return "white";
    case Color::kEmpty:
      return "empty";
    default:
      SpielFatalError(absl::StrCat("Unknown color: ", c));
      return "This will never return.";
  }
}

std::optional<PieceType> PieceTypeFromChar(char c) {
  switch (toupper(c)) {
    case 'P':
      return PieceType::kPawn;
    case 'N':
      return PieceType::kKnight;
    case 'B':
      return PieceType::kBishop;
    case 'R':
      return PieceType::kRook;
    case 'Q':
      return PieceType::kQueen;
    case 'K':
      return PieceType::kKing;
    case 'H':
      return PieceType::kKnightP;
    case 'A':
      return PieceType::kBishopP;
    case 'C':
      return PieceType::kRookP;
    case 'E':
      return PieceType::kQueenP;
    default:
      std::cerr << "Invalid piece type: " << c << std::endl;
      return std::nullopt;
  }
}

std::string PieceTypeToString(PieceType p, bool uppercase) {
  switch (p) {
    case PieceType::kEmpty:
      return " ";
    case PieceType::kPawn:
      return uppercase ? "P" : "p";
    case PieceType::kKnight:
      return uppercase ? "N" : "n";
    case PieceType::kBishop:
      return uppercase ? "B" : "b";
    case PieceType::kRook:
      return uppercase ? "R" : "r";
    case PieceType::kQueen:
      return uppercase ? "Q" : "q";
    case PieceType::kKing:
      return uppercase ? "K" : "k";
    case PieceType::kQueenP:
      return uppercase ? "E" : "e";
    case PieceType::kRookP:
      return uppercase ? "C" : "c";
    case PieceType::kBishopP:
      return uppercase ? "A" : "a";
    case PieceType::kKnightP:
      return uppercase ? "H" : "h";
    default:
      SpielFatalError(std::string("Unknown piece (ptts): ") +
                      std::to_string(static_cast<int>(p)));
      return "This will never return.";
  }
}

std::string Piece::ToUnicode() const {
  switch (color) {
    case Color::kBlack:
      switch (type) {
        case PieceType::kEmpty:
          return " ";
        case PieceType::kPawn:
          return "♟";
        case PieceType::kKnight:
        case PieceType::kKnightP:
          return "♞";
        case PieceType::kBishop:
        case PieceType::kBishopP:
          return "♝";
        case PieceType::kRook:
        case PieceType::kRookP:
          return "♜";
        case PieceType::kQueen:
        case PieceType::kQueenP:
          return "♛";
        case PieceType::kKing:
          return "♚";
        default:
          SpielFatalError(std::string("Unknown piece (ToUnicode): ") +
                          std::to_string(static_cast<int>(type)));
          return "This will never return.";
      }
    case Color::kWhite:
      switch (type) {
        case PieceType::kEmpty:
          return " ";
        case PieceType::kPawn:
          return "♙";
        case PieceType::kKnight:
        case PieceType::kKnightP:
          return "♘";
        case PieceType::kBishop:
        case PieceType::kBishopP:
          return "♗";
        case PieceType::kRook:
        case PieceType::kRookP:
          return "♖";
        case PieceType::kQueen:
        case PieceType::kQueenP:
          return "♕";
        case PieceType::kKing:
          return "♔";
        default:
          SpielFatalError("Unknown piece type.");
          return "This will never return.";
      }
    case Color::kEmpty:
      return " ";
    default:
      SpielFatalError("Unknown color.");
      return "This will never return.";
  }
}

std::string Piece::ToString() const {
  std::string base = PieceTypeToString(type);
  return color == Color::kWhite ? absl::AsciiStrToUpper(base)
                                : absl::AsciiStrToLower(base);
}

std::optional<Square> SquareFromString(const std::string& s) {
  if (s.size() != 2) return kInvalidSquare;

  auto file = ParseFile(s[0]);
  auto rank = ParseRank(s[1]);
  if (file && rank) return Square{*file, *rank};
  return std::nullopt;
}

bool IsLongDiagonal(const crazyhouse::Square& from_sq,
                    const crazyhouse::Square& to_sq, int board_size) {
  if (from_sq == to_sq) {
    return false;
  }
  int half_board_size = board_size / 2;
  if ((to_sq.y < half_board_size && to_sq.x < half_board_size) ||
      (to_sq.y >= half_board_size && to_sq.x >= half_board_size)) {
    return from_sq.y - to_sq.y == from_sq.x - to_sq.x;
  } else {
    return from_sq.y - to_sq.y == to_sq.x - from_sq.x;
  }
}

std::string Move::ToString() const {
  std::string extra;
  if (promotion_type != PieceType::kEmpty) {
    absl::StrAppend(&extra, ", promotion to ",
                    PieceTypeToString(promotion_type));
  }
  if (is_castling()) {
    absl::StrAppend(&extra, " (castle)");
  }
  return absl::StrCat(piece.ToString(), " ", SquareToString(from), " to ",
                      SquareToString(to), extra);
}

std::string Move::ToLAN(bool chess960, const CrazyhouseBoard* board_ptr) const {
  if (IsDropMove()) {
    std::string move_text;
    PieceType from_type = Pocket::DropPieceType(from.y);
    move_text += PieceTypeToString(from_type);
    move_text += '@';
    absl::StrAppend(&move_text, SquareToString(to));
    return move_text;
  }
  if (chess960 && is_castling()) {
    // In chess960, when castling, the LAN format is different. It includes the
    // <king position> <rook position> it is castling with.
    SPIEL_CHECK_TRUE(board_ptr != nullptr);
    Color to_play = board_ptr->ToPlay();
    std::optional<Square> maybe_rook_sq =
        board_ptr->MaybeCastlingRookSquare(to_play, castle_dir);
    SPIEL_CHECK_TRUE(maybe_rook_sq.has_value());
    return absl::StrCat(SquareToString(from),
                        SquareToString(maybe_rook_sq.value()));
  } else {
    std::string promotion;
    if (promotion_type != PieceType::kEmpty) {
      promotion = PieceTypeToString(promotion_type, false);
    }
    return absl::StrCat(SquareToString(from), SquareToString(to), promotion);
  }
}

std::string Move::ToSAN(const CrazyhouseBoard& board) const {
  std::string move_text;
  if (IsDropMove()) {
    PieceType from_type = Pocket::DropPieceType(from.y);
    move_text += PieceTypeToString(from_type);
    move_text += '@';
    absl::StrAppend(&move_text, SquareToString(to));
    return move_text;
  }
  PieceType piece_type = board.at(from).type;
  if (is_castling()) {
    if (castle_dir == CastlingDirection::kRight) {
      move_text = "O-O";
    } else if (castle_dir == CastlingDirection::kLeft) {
      move_text = "O-O-O";
    } else {
      SpielFatalError("Unknown castling direction.");
    }
  } else {
    switch (piece_type) {
      case PieceType::kKing:
      case PieceType::kQueen:
      case PieceType::kRook:
      case PieceType::kBishop:
      case PieceType::kKnight:
      case PieceType::kQueenP:
      case PieceType::kRookP:
      case PieceType::kBishopP:
      case PieceType::kKnightP:
        move_text += PieceTypeToString(piece_type);
        break;
      case PieceType::kPawn:
        // No piece type required.
        break;
      case PieceType::kEmpty:
        std::cerr << "Move doesn't have a piece type" << move_text << std::endl;
    }

    // Now we generate all moves from this position, and see if our file and
    // rank are unique.
    bool file_unique = true;
    bool rank_unique = true;
    bool disambiguation_required = false;

    board.GenerateLegalMoves([&](const Move& move) -> bool {
      if (move.IsDropMove()) {
        return true;
      }
      if (move.piece.type != piece.type) {
        return true;  // Continue generating moves.
      }
      if (move.to != to) {
        return true;
      }
      if (move.from == from) {
        // This is either us, or a promotion to a different type. We don't count
        // them as ambiguous in either case.
        return true;
      }
      disambiguation_required = true;
      if (move.from.x == from.x) {
        file_unique = false;
      } else if (move.from.y == from.y) {
        rank_unique = false;
      }
      return true;
    });

    bool file_required = false;
    bool rank_required = false;

    if (piece_type == PieceType::kPawn && from.x != to.x) {
      // Pawn captures always need file, and they will never require rank dis-
      // ambiguation.
      file_required = true;
    } else if (disambiguation_required) {
      if (file_unique) {
        // This includes when both will disambiguate, in which case we have to
        // use file. [FIDE Laws of Chess (2018): C.10.3].
        file_required = true;
      } else if (rank_unique) {
        rank_required = true;
      } else {
        // We have neither unique file nor unique rank. This is only possible
        // with 3 or more pieces of the same type.
        file_required = true;
        rank_required = true;
      }
    }

    if (file_required) {
      absl::StrAppend(&move_text, FileToString(from.x));
    }

    if (rank_required) {
      absl::StrAppend(&move_text, RankToString(from.y));
    }

    // We have a capture if either 1) the destination square has a piece, or
    // 2) we are making a diagonal pawn move (which can also be an en-passant
    // capture, where the destination square would not have a piece).
    auto piece_at_to_square = board.at(to);
    if ((piece_at_to_square.type != PieceType::kEmpty) ||
        (piece_type == PieceType::kPawn && from.x != to.x)) {
      absl::StrAppend(&move_text, "x");
    }

    // Destination square is always fully encoded.
    absl::StrAppend(&move_text, SquareToString(to));

    // Encode the promotion type if we have a promotion.
    switch (promotion_type) {
      case PieceType::kEmpty:
        break;
      case PieceType::kQueen:
      case PieceType::kRook:
      case PieceType::kBishop:
      case PieceType::kKnight:
        absl::StrAppend(&move_text, "=", PieceTypeToString(promotion_type));
        break;
      case PieceType::kKing:
      case PieceType::kPawn:
        std::cerr << "Cannot promote to " << PieceTypeToString(promotion_type)
                  << "! Only Q, R, B, N are allowed" << std::endl;
        break;
      default:
        SpielFatalError("Unknown promotion type.");
    }
  }

  // Figure out if this is a check / checkmating move or not.
  if (!board.KingInCheckAllowed()) {
    auto board_copy = board;
    board_copy.ApplyMove(*this);
    if (board_copy.InCheck()) {
      bool has_escape = false;
      board_copy.GenerateLegalMoves([&](const Move&) -> bool {
        has_escape = true;
        return false;  // No need to keep generating moves.
      });

      if (has_escape) {
        // Check.
        absl::StrAppend(&move_text, "+");
      } else {
        // Checkmate.
        absl::StrAppend(&move_text, "#");
      }
    }
  }

  return move_text;
}

CrazyhouseBoard::CrazyhouseBoard(int board_size, bool king_in_check_allowed,
                                 bool allow_pass_move, int insanity,
                                 bool sticky_promotions, bool king_of_hill)
    : board_size_(board_size),
      king_in_check_allowed_(king_in_check_allowed),
      allow_pass_move_(allow_pass_move),
      to_play_(Color::kWhite),
      ep_square_(kInvalidSquare),
      irreversible_move_counter_(0),
      move_number_(1),
      zobrist_hash_(0),
      insanity_(insanity),
      sticky_promotions_(sticky_promotions),
      king_of_hill_(king_of_hill) {
  board_.fill(kEmptyPiece);
}

/*static*/ std::optional<CrazyhouseBoard> CrazyhouseBoard::BoardFromFEN(
    const std::string& fen, int board_size, bool king_in_check_allowed,
    bool allow_pass_move, int insanity, bool sticky_promotions,
    bool king_of_hill) {
  // Extract pocket section if present: looks like "[PNBRQpnbrq]"
  std::string fen_copy = fen;
  std::string pocket_section;

  auto lb = fen_copy.find('[');
  if (lb != std::string::npos) {
    auto rb = fen_copy.find(']', lb);
    if (rb == std::string::npos) {
      std::cerr << "Malformed pocket section in FEN: " << fen << std::endl;
      return std::nullopt;
    }
    pocket_section = fen_copy.substr(lb + 1, rb - lb - 1);
    fen_copy.erase(lb, rb - lb + 1);
    fen_copy = absl::StripAsciiWhitespace(fen_copy);
  }
  /* An FEN string includes a board position, side to play, castling
   * rights, ep square, 50 moves clock, and full move number. In that order.
   *
   * Eg. start position is:
   * rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1
   *
   * Board is described from rank 8 to rank 1, and files from a to h. Empty
   * squares are encoded as number of consecutive empty squares.
   *
   * Many FEN strings don't have the last two fields.
   */
  CrazyhouseBoard board(board_size, king_in_check_allowed, allow_pass_move,
                        insanity, sticky_promotions, king_of_hill);

  std::vector<std::string> fen_parts = absl::StrSplit(fen_copy, ' ');

  if (fen_parts.size() != 6 && fen_parts.size() != 4) {
    std::cerr << "Invalid FEN: " << fen << std::endl;
    return std::nullopt;
  }

  std::string& piece_configuration = fen_parts[0];
  std::string& side_to_move = fen_parts[1];
  std::string& castling_rights = fen_parts[2];
  std::string& ep_square = fen_parts[3];

  // These are defaults if the FEN string doesn't have these fields.
  std::string fifty_clock = "0";
  std::string move_number = "1";

  if (fen_parts.size() == 6) {
    fifty_clock = fen_parts[4];
    move_number = fen_parts[5];
  }

  std::vector<std::string> piece_config_by_rank =
      absl::StrSplit(piece_configuration, '/');
  if (static_cast<int>(piece_config_by_rank.size()) != board_size) {
    std::cerr << "Invalid number of ranks in FEN: " << piece_configuration
              << std::endl;
    return std::nullopt;
  }

  for (int8_t current_y = board_size - 1; current_y >= 0; --current_y) {
    std::string& rank = piece_config_by_rank[board_size - current_y - 1];
    int8_t current_x = 0;
    for (char c : rank) {
      if (current_x >= board_size) {
        std::cerr << "Too many things on FEN rank: " << rank << std::endl;
        return std::nullopt;
      }

      if (c >= '1' && c <= '8') {
        current_x += c - '0';
      } else {
        auto piece_type = PieceTypeFromChar(c);
        if (!piece_type) {
          std::cerr << "Invalid piece type in FEN: " << c << std::endl;
          return std::nullopt;
        }

        Color color = isupper(c) ? Color::kWhite : Color::kBlack;
        board.set_square(Square{current_x, current_y},
                         Piece{color, *piece_type});

        ++current_x;
      }
    }
  }

  if (side_to_move == "b") {
    board.SetToPlay(Color::kBlack);
  } else if (side_to_move == "w") {
    board.SetToPlay(Color::kWhite);
  } else {
    std::cerr << "Invalid side to move in FEN: " << side_to_move << std::endl;
    return std::nullopt;
  }

  // Every castling right needs a king of that color: the castling squares are
  // found relative to it, and without it they would be off the board.
  for (char c : castling_rights) {
    if (c == '-') continue;
    Color color = isupper(c) ? Color::kWhite : Color::kBlack;
    if (board.find(Piece{color, PieceType::kKing}) == kInvalidSquare) {
      std::cerr << "Castling rights without a king in FEN: "
                << castling_rights << std::endl;
      return std::nullopt;
    }
  }

  // Castling rights are done differently in standard FEN versus shredder FEN.
  // https://www.chessprogramming.org/Forsyth-Edwards_Notation#Shredder-FEN.
  //
  // If we have a castling right, we look for a rook in that position. In
  // chess960 there must be a rook on either side of the king, but all 3 can
  // otherwise be in any square. When using the standard notations ("KQkq"): if
  // we find one rook on that side, that is used as the castling square.
  // Otherwise we use capital letters corresponding to the file of the rook
  // that can castle. E.g. "Hkq" would mean white can castle (which side depends
  // on which file the white king is on), and black can castle on both sides.
  if (castling_rights.find('K') != std::string::npos) {  // NOLINT
    Square rook_sq =
        board.FindRookForCastling(Color::kWhite, CastlingDirection::kRight);
    board.SetCastlingRight(Color::kWhite, CastlingDirection::kRight, rook_sq);
  }

  if (castling_rights.find('Q') != std::string::npos) {  // NOLINT
    Square rook_sq =
        board.FindRookForCastling(Color::kWhite, CastlingDirection::kLeft);
    board.SetCastlingRight(Color::kWhite, CastlingDirection::kLeft, rook_sq);
  }

  if (castling_rights.find('k') != std::string::npos) {  // NOLINT
    Square rook_sq =
        board.FindRookForCastling(Color::kBlack, CastlingDirection::kRight);
    board.SetCastlingRight(Color::kBlack, CastlingDirection::kRight, rook_sq);
  }

  if (castling_rights.find('q') != std::string::npos) {  // NOLINT
    Square rook_sq =
        board.FindRookForCastling(Color::kBlack, CastlingDirection::kLeft);
    board.SetCastlingRight(Color::kBlack, CastlingDirection::kLeft, rook_sq);
  }

  // Now check each character for the Shredder-based castling rights. These will
  // be supported for regular chess but is only necessary for Chess960.
  // Checking these here in addition to the above allows for a combination of
  // Shredder and standard FEN notation for castling, e.g. "Gkq", which is
  // sometimes used (see e.g. the following example):
  // https://chess.stackexchange.com/questions/19331/how-does-x-fen-chess960-fen-differentiate-from-traditional-fen-notation
  for (char c : castling_rights) {
    for (Color color : {Color::kWhite, Color::kBlack}) {
      std::string shredder_castling_files(color == Color::kWhite
                                              ? kShredderWhiteCastlingFiles
                                              : kShredderBlackCastlingFiles);
      Square king_square = board.find(Piece{color, PieceType::kKing});
      size_t idx = shredder_castling_files.find(c);
      if (idx != std::string::npos) {
        if (idx >= static_cast<size_t>(board_size)) {
          std::cerr << "Castling file off the board in FEN: " << c << std::endl;
          return std::nullopt;
        }
        CastlingDirection direction = idx > king_square.x
                                          ? CastlingDirection::kRight
                                          : CastlingDirection::kLeft;
        Square rook_sq{static_cast<int8_t>(idx), king_square.y};
        SPIEL_CHECK_TRUE(board.at(rook_sq).type == PieceType::kRook);
        SPIEL_CHECK_TRUE(board.at(rook_sq).color == color);
        board.SetCastlingRight(color, direction, rook_sq);
      }
    }
  }

  if (ep_square != "-") {
    auto maybe_ep_square = SquareFromString(ep_square);
    if (!maybe_ep_square) {
      std::cerr << "Invalid en passant square in FEN: " << ep_square
                << std::endl;
      return std::nullopt;
    }
    // Only set the en-passant square if it's being threatened. This is to
    // prevent changing the hash of the board for the purposes of the
    // repetition rule.
    if (board.EpSquareThreatened(*maybe_ep_square)) {
      board.SetEpSquare(*maybe_ep_square);
    }
  }

  board.SetIrreversibleMoveCounter(std::stoi(fifty_clock));
  board.SetMovenumber(std::stoi(move_number));
  // ----- Parse pockets -----
  if (!pocket_section.empty()) {
    for (char pc : pocket_section) {
      bool white = std::isupper(pc);
      char uc = std::toupper(pc);
      std::optional<PieceType> opt = PieceTypeFromChar(uc);
      PieceType pptype = *opt;
      if (!opt) {
        std::cerr << "Invalid pocket char in FEN: " << pc << std::endl;
        return std::nullopt;
      }
      if (white) {
        board.AddToPocket(Color::kWhite, pptype, 1);
      } else {
        board.AddToPocket(Color::kBlack, pptype, 1);
      }
    }
  }

  return board;
}

Square CrazyhouseBoard::find(const Piece& piece) const {
  for (int8_t y = 0; y < board_size_; ++y) {
    for (int8_t x = 0; x < board_size_; ++x) {
      Square sq{x, y};
      if (at(sq) == piece) {
        return sq;
      }
    }
  }

  return kInvalidSquare;
}

void CrazyhouseBoard::GenerateLegalMoves(const MoveYieldFn& yield,
                                         Color color) const {
  if (king_in_check_allowed_) {
    GeneratePseudoLegalMoves(yield, color);
  } else {
    auto king_square = find(Piece{color, PieceType::kKing});

    GeneratePseudoLegalMoves(
        [this, &king_square, &yield, color](const Move& move) {
          // See if the move is legal by applying, checking whether the king is
          // under attack, and undoing the move.
          auto board_copy = *this;
          board_copy.ApplyMove(move);

          auto ks = king_square;
          if (!(move.IsDropMove()) && at(move.from).type == PieceType::kKing) {
            ks = move.to;
          }
          if (board_copy.UnderAttack(ks, color)) {
            return true;
          } else {
            return yield(move);
          }
        },
        color);
  }
}

void CrazyhouseBoard::GeneratePseudoLegalMoves(
    const MoveYieldFn& yield, Color color,
    PseudoLegalMoveSettings settings) const {
  bool generating = true;

#define YIELD(move)     \
  if (!yield(move)) {   \
    generating = false; \
  }

  if (allow_pass_move_) YIELD(kPassMove);

  GenerateDropDestinations_(color, settings, yield);

  for (int8_t y = 0; y < board_size_ && generating; ++y) {
    for (int8_t x = 0; x < board_size_ && generating; ++x) {
      Square sq{x, y};
      auto& piece = at(sq);
      if (piece.type != PieceType::kEmpty && piece.color == color) {
        switch (piece.type) {
          case PieceType::kKing:
            GenerateKingDestinations_(
                sq, color,
                [&yield, &piece, &sq, &generating](const Square& to) {
                  YIELD(Move(sq, to, piece));
                });
            GenerateCastlingDestinations_(
                sq, color, settings,
                [&yield, &piece, &sq, &generating](const Square& to) {
                  if (to.x == 2) {
                    YIELD(Move(sq, to, piece, PieceType::kEmpty,
                               CastlingDirection::kLeft));
                  } else if (to.x == 6) {
                    YIELD(Move(sq, to, piece, PieceType::kEmpty,
                               CastlingDirection::kRight));
                  }
                });
            break;
          case PieceType::kQueen:
          case PieceType::kQueenP:
            GenerateQueenDestinations_(
                sq, color, settings,
                [&yield, &sq, &piece, &generating](const Square& to) {
                  YIELD(Move(sq, to, piece));
                });
            break;
          case PieceType::kRook:
          case PieceType::kRookP:
            GenerateRookDestinations_(
                sq, color, settings,
                [&yield, &sq, &piece, &generating](const Square& to) {
                  YIELD(Move(sq, to, piece));
                });
            break;
          case PieceType::kBishop:
          case PieceType::kBishopP:
            GenerateBishopDestinations_(
                sq, color, settings,
                [&yield, &sq, &piece, &generating](const Square& to) {
                  YIELD(Move(sq, to, piece));
                });
            break;
          case PieceType::kKnight:
          case PieceType::kKnightP:
            GenerateKnightDestinations_(
                sq, color,
                [&yield, &sq, &piece, &generating](const Square& to) {
                  YIELD(Move(sq, to, piece));
                });
            break;
          case PieceType::kPawn:
            GeneratePawnDestinations_(
                sq, color, settings,
                [&yield, &sq, &piece, &generating, this](const Square& to) {
                  if (IsPawnPromotionRank(to)) {
                    YIELD(Move(sq, to, piece, PieceType::kQueen));
                    YIELD(Move(sq, to, piece, PieceType::kRook));
                    YIELD(Move(sq, to, piece, PieceType::kBishop));
                    YIELD(Move(sq, to, piece, PieceType::kKnight));
                  } else {
                    YIELD(Move(sq, to, piece));
                  }
                });
            GeneratePawnCaptureDestinations_(
                sq, color, settings, true, /* include enpassant */
                [&yield, &sq, &piece, &generating, this](const Square& to) {
                  if (IsPawnPromotionRank(to)) {
                    YIELD(Move(sq, to, piece, PieceType::kQueen));
                    YIELD(Move(sq, to, piece, PieceType::kRook));
                    YIELD(Move(sq, to, piece, PieceType::kBishop));
                    YIELD(Move(sq, to, piece, PieceType::kKnight));
                  } else {
                    YIELD(Move(sq, to, piece));
                  }
                });
            break;
          default:
            std::cerr << "Unknown piece type: " << static_cast<int>(piece.type)
                      << std::endl;
        }
      }
    }
  }

#undef YIELD
}

void CrazyhouseBoard::GenerateLegalPawnCaptures(const MoveYieldFn& yield,
                                                Color color) const {
  // We do not need to filter moves that would result for King to move / stay
  // in check, so we can yield all pseudo legal moves
  if (king_in_check_allowed_) {
    GeneratePseudoLegalPawnCaptures(yield, color);
  } else {
    auto king_square = find(Piece{color, PieceType::kKing});

    GeneratePseudoLegalPawnCaptures(
        [this, &king_square, &yield, color](const Move& move) {
          // See if the move is legal by applying, checking whether the king is
          // under attack, and undoing the move.
          auto board_copy = *this;
          board_copy.ApplyMove(move);

          auto ks = king_square;
          if (!(move.IsDropMove()) && at(move.from).type == PieceType::kKing) {
            ks = move.to;
          }

          if (board_copy.UnderAttack(ks, color)) {
            return true;
          } else {
            return yield(move);
          }
        },
        color);
  }
}

void CrazyhouseBoard::GeneratePseudoLegalPawnCaptures(
    const MoveYieldFn& yield, Color color,
    PseudoLegalMoveSettings settings) const {
  bool generating = true;

#define YIELD(move)     \
  if (!yield(move)) {   \
    generating = false; \
  }

  for (int8_t y = 0; y < board_size_ && generating; ++y) {
    for (int8_t x = 0; x < board_size_ && generating; ++x) {
      Square sq{x, y};
      auto& piece = at(sq);
      if (piece.type == PieceType::kPawn && piece.color == color) {
        GeneratePawnCaptureDestinations_(
            sq, color, settings, true, /* include enpassant */
            [&yield, &sq, &piece, &generating, this](const Square& to) {
              if (IsPawnPromotionRank(to)) {
                YIELD(Move(sq, to, piece, PieceType::kQueen));
                YIELD(Move(sq, to, piece, PieceType::kRook));
                YIELD(Move(sq, to, piece, PieceType::kBishop));
                YIELD(Move(sq, to, piece, PieceType::kKnight));
              } else {
                YIELD(Move(sq, to, piece));
              }
            });
      }
    }
  }

#undef YIELD
}

template <typename YieldFn>
void CrazyhouseBoard::GenerateDropDestinations_(
    Color player, const PseudoLegalMoveSettings& settings,
    const YieldFn& yield) const {
  // Get the pocket for the player
  Pocket pocket = (player == Color::kWhite ? white_pocket_ : black_pocket_);

  // Loop over drop-capable piece types
  for (PieceType ptype : Pocket::PieceTypes()) {
    if (pocket.Count(ptype) == 0) continue;

    for (int8_t y = 0; y < board_size_; ++y) {
      for (int8_t x = 0; x < board_size_; ++x) {
        Square sq{x, y};

        // Only drop on empty squares
        if (at(sq) != kEmptyPiece) continue;

        // Pawn drop restriction
        if (ptype == PieceType::kPawn && (y == 0 || y == board_size_ - 1))
          continue;

        // Build the Move
        Move m;
        m.from = Square{
            static_cast<int8_t>(board_size_),           // sentinel X
            static_cast<int8_t>(pocket.Index(ptype))};  // piece index in Y
        m.to = sq;

        // Output the move
        yield(m);
      }
    }
  }
}

// WARNING Crazyhouse does not yet support kriegspiel.
// This function has not been tested.
bool CrazyhouseBoard::IsBreachingMove(Move tested_move) const {
  if (tested_move == kPassMove) return false;

  const Piece& piece = tested_move.piece;
  if (piece.type == PieceType::kEmpty) return false;
  if (piece.type == PieceType::kKnight) return false;
  if (piece.type == PieceType::kPawn) return false;
  // King never makes breaching moves: a castling that would be breaching
  // is considered an illegal move.
  if (piece.type == PieceType::kKing) return false;

  SPIEL_DCHECK_TRUE(
      piece.type == PieceType::kQueen || piece.type == PieceType::kRook ||
      piece.type == PieceType::kBishop || piece.type == PieceType::kQueenP ||
      piece.type == PieceType::kRookP || piece.type == PieceType::kBishopP);

  // The move is not breaching, if it is generated with
  // PseudoLegalMoveSettings::kAcknowledgeEnemyPieces

  bool is_breaching = true;
  const auto check_breaching = [&](const Square& to) {
    if (to == tested_move.to) is_breaching = false;
  };

  // Queen moves are a combination of rook and bishop moves.
  if (piece.type == PieceType::kRook || piece.type == PieceType::kQueen ||
      piece.type == PieceType::kRookP || piece.type == PieceType::kQueenP) {
    GenerateRookDestinations_(tested_move.from, piece.color,
                              kAcknowledgeEnemyPieces, check_breaching);
  }
  if (piece.type == PieceType::kBishop || piece.type == PieceType::kQueen ||
      piece.type == PieceType::kBishopP || piece.type == PieceType::kQueenP) {
    GenerateBishopDestinations_(tested_move.from, piece.color,
                                kAcknowledgeEnemyPieces, check_breaching);
  }

  return is_breaching;
}

void CrazyhouseBoard::BreachingMoveToCaptureMove(Move* move) const {
  SPIEL_CHECK_TRUE(move);
  SPIEL_DCHECK_TRUE(IsBreachingMove(*move));
  int dx = move->to.x - move->from.x;
  int dy = move->to.y - move->from.y;
  SPIEL_DCHECK_TRUE(dx == 0 || dy == 0 || std::abs(dx) == std::abs(dy));

  // Cap values to [-1, 1] range to make a proper step size.
  dx = std::max(-1, dx);
  dx = std::min(1, dx);
  dy = std::max(-1, dy);
  dy = std::min(1, dy);
  const Offset step{static_cast<int8_t>(dx), static_cast<int8_t>(dy)};

  Square sq;
  for (sq = move->from + step; sq != move->to; sq += step) {
    if (at(sq).type != PieceType::kEmpty) break;
  }
  move->to = sq;
}

bool CrazyhouseBoard::HasSufficientMaterial() const {
  // Try to detect these 4 conditions.
  // 1. K vs K
  // 2. K+B vs K
  // 3. K+N vs K
  // 4. K+B* vs K+B* (all bishops on same coloured squares)

  // If king is allowed to move to/stay in check, any material is sufficient
  // material. If there is no material, then there is also no opponent king and
  // that means the game had already ended.
  if (king_in_check_allowed_) {
    return true;
  }

  if (insanity_ > 0) {
    return true;
  }

  // Indexed by colour.
  int knights[2] = {0, 0};
  int dark_bishops[2] = {0, 0};
  int light_bishops[2] = {0, 0};

  for (int8_t y = 0; y < board_size_; ++y) {
    for (int8_t x = 0; x < board_size_; ++x) {
      const auto& piece = at(Square{x, y});
      // If we have a queen, rook, or pawn, we have sufficient material.
      // This is early exit for almost all positions. We check rooks first
      // because they tend to appear on the corners of boards.
      if (piece.color != Color::kEmpty) {
        if (piece.type == PieceType::kRook || piece.type == PieceType::kPawn ||
            piece.type == PieceType::kQueen) {
          return true;
        }

        // We don't care about kings.
        if (piece.type == PieceType::kKing) {
          continue;
        }

        if (piece.type == PieceType::kKnight) {
          ++knights[static_cast<size_t>(piece.color)];
        }

        if (piece.type == PieceType::kBishop) {
          bool is_dark = ((x + y) % 2 == 0);
          if (is_dark) {
            ++dark_bishops[static_cast<size_t>(piece.color)];
          } else {
            ++light_bishops[static_cast<size_t>(piece.color)];
          }
        }
      }
    }
  }

  // Having two knights allows helpmate.
  if (knights[0] > 1 || knights[1] > 1) {
    return true;
  }

  if (knights[0] == 1) {
    // If we have anything else, mate is possible.
    if (light_bishops[0] > 0 || dark_bishops[0] > 0) {
      return true;
    } else {
      // If one side only has a knight, the other side must have something (#3).
      return knights[1] > 0 || dark_bishops[1] > 0 || light_bishops[1] > 0;
    }
  }

  if (knights[1] == 1) {
    // If we have anything else, mate is possible.
    if (light_bishops[1] > 0 || dark_bishops[1] > 0) {
      return true;
    } else {
      // If one side only has a knight, the other side must have something (#3).
      return knights[0] > 0 || dark_bishops[0] > 0 || light_bishops[0] > 0;
    }
  }

  // Now we only have bishops and kings. We must have two bishops on opposite
  // coloured squares (from either side) to not be a draw.
  // This covers #1, #2, and #4.
  bool dark_bishop_exists = (dark_bishops[0] + dark_bishops[1]) > 0;
  bool light_bishop_exists = (light_bishops[0] + light_bishops[1]) > 0;
  return dark_bishop_exists && light_bishop_exists;
}

std::optional<Move> CrazyhouseBoard::ParseMove(const std::string& move,
                                               bool chess960) const {
  // First see if they are in the long form -
  // "anan" (eg. "e2e4") or "anana" (eg. "f7f8q")
  // SAN moves will never have this form because an SAN move that starts with
  // a lowercase letter must be a pawn move, and pawn moves will never require
  // rank disambiguation (meaning the second character will never be a number).
  auto lan_move = ParseLANMove(move, chess960);
  if (lan_move) {
    return lan_move;
  }

  auto san_move = ParseSANMove(move);
  if (san_move) {
    return san_move;
  }

  return std::nullopt;
}

std::optional<Move> CrazyhouseBoard::ParseSANMove(
    const std::string& move_str) const {
  std::string move = move_str;
  auto drop_move = ParseDropMove(move);
  if (drop_move) {
    return drop_move;
  }

  if (move.empty()) return std::nullopt;

  if (absl::StartsWith(move, "O-O-O")) {
    // Queenside / left castling.
    std::vector<Move> candidates;
    GenerateLegalMoves([&candidates](const Move& move) {
      if (move.is_castling() && move.to.x == 2) {
        candidates.push_back(move);
      }
      return true;
    });
    if (candidates.size() == 1) return candidates[0];
    std::cerr << "Invalid O-O-O" << std::endl;
    return std::nullopt;
  }

  if (absl::StartsWith(move, "O-O")) {
    // Kingside / right castling.
    std::vector<Move> candidates;
    GenerateLegalMoves([&candidates](const Move& move) {
      if (move.is_castling() && move.to.x == 6) {
        candidates.push_back(move);
      }
      return true;
    });
    if (candidates.size() == 1) return candidates[0];
    std::cerr << "Invalid O-O" << std::endl;
    return std::nullopt;
  }

  auto move_annotation = SplitAnnotations(move);
  move = move_annotation.first;
  if (move.empty()) {
    return std::nullopt;
  }

  auto annotation = move_annotation.second;

  // A move starts with a single letter identifying the piece. This may be
  // omitted for pawns.
  PieceType piece_type = PieceType::kPawn;
  std::string pieces = "PNBRQKHACE";
  if (pieces.find(move[0]) != std::string::npos) {  // NOLINT
    auto maybe_piece_type = PieceTypeFromChar(move[0]);
    if (!maybe_piece_type) {
      std::cerr << "Invalid piece type: " << move[0] << std::endl;
      return std::nullopt;
    }
    piece_type = *maybe_piece_type;
    move = std::string(absl::ClippedSubstr(move, 1));
  }

  // A move always ends with the destination square.
  if (move.size() < 2) {
    std::cerr << "Missing destination square" << std::endl;
    return std::nullopt;
  }
  auto destination = std::string(absl::ClippedSubstr(move, move.size() - 2));
  move = move.substr(0, move.size() - 2);

  auto dest_file = ParseFile(destination[0]);
  auto dest_rank = ParseRank(destination[1]);

  if (!dest_file || !dest_rank) {
    std::cerr << "Failed to parse destination square: " << destination
              << std::endl;
    return std::nullopt;
  }

  Square destination_square{*dest_file, *dest_rank};

  // Captures are indicated by a 'x' immediately preceding the destination.
  // This is irrelevant for parsing, so we just drop it.
  if (!move.empty() && move[move.size() - 1] == 'x') {
    move = move.substr(0, move.size() - 1);
  }

  // If necessary, source rank and/or file are also included for
  // disambiguation.
  std::optional<int8_t> source_file, source_rank;
  if (!move.empty()) {
    source_file = ParseFile(move[0]);
    if (source_file) {
      move = std::string(absl::ClippedSubstr(move, 1));
    }
  }
  if (!move.empty()) {
    source_rank = ParseRank(move[0]);
    if (source_rank) {
      move = std::string(absl::ClippedSubstr(move, 1));
    }
  }

  if (!move.empty()) {
    return std::nullopt;
  }

  // Pawn promations are annotated with =Q to indicate the promotion type.
  std::optional<PieceType> promotion_type;
  if (!annotation.empty() && annotation[0] == '=') {
    if (annotation.size() < 2) {
      return std::nullopt;
    }
    auto maybe_piece = PieceTypeFromChar(annotation[1]);
    if (!maybe_piece) return std::optional<Move>();
    promotion_type = maybe_piece;
  }

  std::vector<Move> candidates;
  GenerateLegalMoves([&candidates, destination_square, piece_type, source_file,
                      source_rank, promotion_type, this](const Move& move) {
    PieceType moving_piece_type = at(move.from).type;
    if (move.to == destination_square && moving_piece_type == piece_type &&
        (!move.IsDropMove()) && (!source_file || move.from.x == *source_file) &&
        (!source_rank || move.from.y == *source_rank) &&
        (!promotion_type || move.promotion_type == *promotion_type)) {
      candidates.push_back(move);
    }
    return true;
  });

  if (candidates.size() == 1) return candidates[0];
  std::cerr << "expected exactly one matching move, got " << candidates.size()
            << std::endl;
  return std::optional<Move>();
}

std::optional<Move> CrazyhouseBoard::ParseDropMove(
    const std::string& move) const {
  if (move.empty()) {
    return std::nullopt;
  }
  if (move.size() == 4 && move[1] == '@') {
    char pc = move[0];
    char file = move[2];
    char rank = move[3];

    // Validate square
    if (file < 'a' || file >= ('a' + board_size_) || rank < '1' ||
        rank >= ('1' + board_size_)) {
      return std::nullopt;
    }

    // Parse piece type
    std::optional<PieceType> opt = PieceTypeFromChar(pc);
    if (!opt) return std::nullopt;

    PieceType ptype = *opt;

    // Disallow illegal drops
    if (ptype == PieceType::kKing) return std::nullopt;

    auto to = SquareFromString(move.substr(2, 2));
    if (!to) return std::nullopt;

    // Construct drop move
    Move drop;
    drop.from = Square{static_cast<int8_t>(board_size_),
                       static_cast<int8_t>(Pocket::Index(ptype))};
    drop.to = *to;
    drop.piece = Piece{to_play_, ptype};
    return drop;
  }

  return std::nullopt;
}

std::optional<Move> CrazyhouseBoard::ParseLANMove(const std::string& move,
                                                  bool chess960) const {
  if (move.empty()) {
    return std::nullopt;
  }
  auto drop_move = ParseDropMove(move);
  if (drop_move) {
    return drop_move;
  }

  // Long algebraic notation moves (of the variant we care about) are in one of
  // two forms -
  // "anan" (eg. "e2e4") or "anana" (eg. "f7f8q")
  if (move.size() == 4 || move.size() == 5) {
    if (move[0] < 'a' || move[0] >= ('a' + board_size_) || move[1] < '1' ||
        move[1] >= ('1' + board_size_) || move[2] < 'a' ||
        move[2] >= ('a' + board_size_) || move[3] < '1' ||
        move[3] >= ('1' + board_size_)) {
      return std::nullopt;
    }

    if (move.size() == 5 && move[4] != 'q' && move[4] != 'r' &&
        move[4] != 'b' && move[4] != 'n') {
      return std::nullopt;
    }

    auto from = SquareFromString(move.substr(0, 2));
    auto to = SquareFromString(std::string(absl::ClippedSubstr(move, 2, 2)));
    if (from && to) {
      std::optional<PieceType> promotion_type;
      if (move.size() == 5) {
        promotion_type = PieceTypeFromChar(move[4]);
        if (!promotion_type) {
          std::cerr << "Invalid promotion type" << std::endl;
          return std::nullopt;
        }
      }

      // Castling in chess960 is a special case, expressed in LAN as
      // <king position> <rook position it is castling with>.
      if (chess960 && at(*from).color == at(*to).color &&
          at(*from).type == PieceType::kKing &&
          at(*to).type == PieceType::kRook) {
        std::vector<Move> candidates;
        GenerateLegalMoves([&from, &candidates](const Move& move) {
          if (move.from == *from && move.is_castling()) {
            candidates.push_back(move);
          }
          return true;
        });

        Color moving_color = at(*from).color;
        for (const Move& move : candidates) {
          auto maybe_castle_rook_sq =
              MaybeCastlingRookSquare(moving_color, move.castle_dir);
          if (maybe_castle_rook_sq.has_value() &&
              *maybe_castle_rook_sq == *to) {
            return move;
          }
        }
        std::cerr << "Could not match chess960 castling move with a legal move "
                  << move << std::endl;
        std::cerr << *this << std::endl;
        return Move();
      }

      // Other regular moves.
      std::vector<Move> candidates;
      GenerateLegalMoves(
          [&to, &from, &promotion_type, &candidates](const Move& move) {
            if (move.from == *from && move.to == *to &&
                (!promotion_type || (move.promotion_type == *promotion_type))) {
              candidates.push_back(move);
            }
            return true;
          });

      if (chess960) {
        // Chess960: Remove the castling moves as we checked for them in the
        // special case above.
        candidates.erase(
            std::remove_if(candidates.begin(), candidates.end(),
                           [](const Move& move) { return move.is_castling(); }),
            candidates.end());
      }

      if (candidates.empty()) {
        std::cerr << "Illegal move - " << move << " on " << ToUnicodeString()
                  << std::endl;
        return Move();
      } else if (candidates.size() > 1) {
        std::cerr << "Multiple matches (is promotion type missing?) - " << move
                  << std::endl;
        return Move();
      }

      return candidates[0];
    }
  } else {
    return std::nullopt;
  }
  SpielFatalError("All conditionals failed; this is a bug.");
}

void CrazyhouseBoard::ApplyMove(const Move& move) {
  // Skip applying a move if it's a pass.
  if (move == kPassMove) {
    if (to_play_ == Color::kBlack) ++move_number_;
    SetToPlay(OppColor(to_play_));
    SetEpSquare(crazyhouse::kInvalidSquare);
    return;
  }

  // Most moves are simple - we remove the moving piece from the original
  // square, and put it on the destination square, overwriting whatever was
  // there before, update the 50 move counter, and update castling rights.
  //
  // There are a few exceptions - castling, en passant, promotions, double pawn
  // pushes. They require special adjustments in addition to those things. We
  // do them after the basic apply move.
  Piece moving_piece;
  Piece destination_piece = at(move.to);

  if (move.IsDropMove()) {
    PieceType from_type = Pocket::DropPieceType(move.from.y);
    moving_piece = Piece{to_play_, from_type};
    RemoveFromPocket(to_play_, from_type);
  } else {
    moving_piece = at(move.from);
    set_square(move.from, kEmptyPiece);
  }

  //  Must change move.from before move.to because in Chess960
  //  the king can castle in-place!
  //  That's the only possibility for move.from == move.to.
  set_square(move.to, moving_piece);
  // Increment pockets for capture.
  // When castling in 960 the king can stay in the same place.
  if (destination_piece != kEmptyPiece && !move.is_castling()) {
    PieceType dpt = destination_piece.type;
    if (dpt == PieceType::kKing) {
      std::cerr << "King capture from" << SquareToString(move.from)
                << std::endl;
      SpielFatalError("King capture detected.");
    }
    AddToPocket(to_play_, dpt, insanity_);
  }

  // Whether the move is irreversible for the purpose of the 50-moves rule. Note
  // that although castling (and losing castling rights) should be irreversible,
  // it is counted as reversible here.
  // Irreversible moves are pawn moves and captures. We don't have to make a
  // special case for en passant, since they are pawn moves anyways.
  // Note that the capture case has to check that the piece is of the opposite
  // color, since in chess960 the king can castle with the rook in the
  // destination square.
  bool irreversible =
      (moving_piece.type == PieceType::kPawn) ||  // pawn move
      (destination_piece.type != PieceType::kEmpty &&
       destination_piece.color != moving_piece.color);  // capture
  if (insanity_ > 0) {
    irreversible = true;
  }

  if (irreversible) {
    SetIrreversibleMoveCounter(0);
  } else {
    SetIrreversibleMoveCounter(IrreversibleMoveCounter() + 1);
  }

  // Castling rights can be lost in a few different ways -
  // 1. The king moves (loses both rights), including castling. We do this later
  //    since we still need the rook locations in case this is a castle.
  // 2. A rook moves (loses the right on that side).
  // 3. Captures an opponent rook (OPPONENT loses the right on that side).
  if (moving_piece.type == PieceType::kRook) {
    if (castling_rights_[ToInt(to_play_)].left_castle.has_value() &&
        *castling_rights_[ToInt(to_play_)].left_castle == move.from) {
      SetCastlingRight(to_play_, CastlingDirection::kLeft, std::nullopt);
    } else if (castling_rights_[ToInt(to_play_)].right_castle.has_value() &&
               *castling_rights_[ToInt(to_play_)].right_castle == move.from) {
      SetCastlingRight(to_play_, CastlingDirection::kRight, std::nullopt);
    }
  }
  if (destination_piece.type == PieceType::kRook) {
    if (castling_rights_[ToInt(OppColor(to_play_))].left_castle.has_value() &&
        *castling_rights_[ToInt(OppColor(to_play_))].left_castle == move.to) {
      SetCastlingRight(OppColor(to_play_), CastlingDirection::kLeft,
                       std::nullopt);
    } else if (castling_rights_[ToInt(OppColor(to_play_))]
                   .right_castle.has_value() &&
               *castling_rights_[ToInt(OppColor(to_play_))].right_castle ==
                   move.to) {
      SetCastlingRight(OppColor(to_play_), CastlingDirection::kRight,
                       std::nullopt);
    }
  }

  // Special cases that require adjustment -
  // 1. Castling
  if (move.is_castling()) {
    SPIEL_CHECK_EQ(moving_piece.type, PieceType::kKing);
    // We can tell which side we are castling to using "to" square. This is true
    // even in chess960 (destination squares are same as in normal chess).
    // However, we have to be careful of the edge case where the king actually
    // doesn't move.
    int8_t y = to_play_ == Color::kWhite ? 0 : 7;
    if (move.to == Square{2, y}) {
      // left castle
      const auto& maybe_rook_sq = castling_rights_[ToInt(to_play_)].left_castle;
      SPIEL_CHECK_TRUE(maybe_rook_sq.has_value());
      set_square(*maybe_rook_sq, kEmptyPiece);
      set_square(Square{2, y}, Piece{to_play_, PieceType::kKing});
      set_square(Square{3, y}, Piece{to_play_, PieceType::kRook});
    } else if (move.to == Square{6, y}) {
      // right castle
      const auto& maybe_rook_sq =
          castling_rights_[ToInt(to_play_)].right_castle;
      SPIEL_CHECK_TRUE(maybe_rook_sq.has_value());
      set_square(*maybe_rook_sq, kEmptyPiece);
      set_square(Square{6, y}, Piece{to_play_, PieceType::kKing});
      set_square(Square{5, y}, Piece{to_play_, PieceType::kRook});
    } else {
      std::cerr << "Trying to castle but destination " << move.to.ToString()
                << " is not valid." << std::endl;
      SPIEL_CHECK_TRUE(false);
    }
  }

  if (moving_piece.type == PieceType::kKing) {
    SetCastlingRight(to_play_, CastlingDirection::kLeft, std::nullopt);
    SetCastlingRight(to_play_, CastlingDirection::kRight, std::nullopt);
  }

  // 2. En-passant
  if (moving_piece.type == PieceType::kPawn && move.from.x != move.to.x &&
      destination_piece.type == PieceType::kEmpty && !move.IsDropMove()) {
    if (move.to != EpSquare()) {
      std::cerr << "We are trying to capture an empty square "
                << "with a pawn, but the square is not the en passant square:\n"
                << *this << "\n"
                << "Move: " << move.ToString() << std::endl;
      SpielFatalError("Trying to apply an invalid move");
    }
    Square captured_pawn_square = move.to;
    if (to_play_ == Color::kWhite) {
      --captured_pawn_square.y;
      AddToPocket(Color::kWhite, PieceType::kPawn, insanity_);
    } else {
      ++captured_pawn_square.y;
      AddToPocket(Color::kBlack, PieceType::kPawn, insanity_);
    }
    SPIEL_CHECK_EQ(at(captured_pawn_square),
                   (Piece{OppColor(to_play_), PieceType::kPawn}));
    set_square(captured_pawn_square, kEmptyPiece);
  }

  // 3. Promotions
  if (moving_piece.type == PieceType::kPawn && IsPawnPromotionRank(move.to)) {
    PieceType promoted_type;
    if (sticky_promotions_) {
      promoted_type = move.promotion_type;
    } else {
      promoted_type = PromotedType(move.promotion_type);
    }
    set_square(move.to, Piece{at(move.to).color, promoted_type});
  }

  // 4. Double push
  SetEpSquare(kInvalidSquare);
  if (moving_piece.type == PieceType::kPawn &&
      abs(move.from.y - move.to.y) == 2 && !move.IsDropMove()) {
    Square ep_square{move.from.x,
                     static_cast<int8_t>((move.from.y + move.to.y) / 2)};
    // Only set the en-passant square if it's being threatened. This is to
    // prevent changing the hash of the board for the purposes of the
    // repetition rule.
    if (EpSquareThreatened(ep_square)) {
      SetEpSquare(ep_square);
    }
  }

  if (to_play_ == Color::kBlack) {
    ++move_number_;
  }

  SetToPlay(OppColor(to_play_));
}

bool CrazyhouseBoard::TestApplyMove(const Move& move) {
  Color color = to_play_;
  ApplyMove(move);
  return !UnderAttack(find(Piece{color, PieceType::kKing}), color);
}

bool CrazyhouseBoard::UnderAttack(const Square& sq, Color our_color) const {
  SPIEL_CHECK_NE(sq, kInvalidSquare);

  bool under_attack = false;
  Color opponent_color = OppColor(our_color);

  // We do this by pretending we are a piece of different types, and seeing if
  // we can attack opponent pieces. Eg. if we pretend we are a knight, and can
  // attack an opponent knight, that means the knight can also attack us.

  // King moves (this is possible because we use this function for checking
  // whether we are moving into check, and we can be trying to move the king
  // into a square attacked by opponent king).
  GenerateKingDestinations_(
      sq, our_color, [this, &under_attack, &opponent_color](const Square& to) {
        if (at(to) == Piece{opponent_color, PieceType::kKing}) {
          under_attack = true;
        }
      });
  if (under_attack) {
    return true;
  }

  // Rook moves (for rooks and queens)
  GenerateRookDestinations_(
      sq, our_color, PseudoLegalMoveSettings::kAcknowledgeEnemyPieces,
      [this, &under_attack, &opponent_color](const Square& to) {
        if ((at(to) == Piece{opponent_color, PieceType::kRook}) ||
            (at(to) == Piece{opponent_color, PieceType::kQueen}) ||
            (at(to) == Piece{opponent_color, PieceType::kRookP}) ||
            (at(to) == Piece{opponent_color, PieceType::kQueenP})) {
          under_attack = true;
        }
      });
  if (under_attack) {
    return true;
  }

  // Bishop moves (for bishops and queens)
  GenerateBishopDestinations_(
      sq, our_color, PseudoLegalMoveSettings::kAcknowledgeEnemyPieces,
      [this, &under_attack, &opponent_color](const Square& to) {
        if ((at(to) == Piece{opponent_color, PieceType::kBishop}) ||
            (at(to) == Piece{opponent_color, PieceType::kBishopP}) ||
            (at(to) == Piece{opponent_color, PieceType::kQueenP}) ||
            (at(to) == Piece{opponent_color, PieceType::kQueen})) {
          under_attack = true;
        }
      });
  if (under_attack) {
    return true;
  }

  // Knight moves
  GenerateKnightDestinations_(
      sq, our_color, [this, &under_attack, &opponent_color](const Square& to) {
        if ((at(to) == Piece{opponent_color, PieceType::kKnight}) ||
            (at(to) == Piece{opponent_color, PieceType::kKnightP})) {
          under_attack = true;
        }
      });
  if (under_attack) {
    return true;
  }

  // Pawn captures.
  GeneratePawnCaptureDestinations_(
      sq, our_color, PseudoLegalMoveSettings::kAcknowledgeEnemyPieces,
      false /* no ep */,
      [this, &under_attack, &opponent_color](const Square& to) {
        if (at(to) == Piece{opponent_color, PieceType::kPawn}) {
          under_attack = true;
        }
      });
  if (under_attack) {
    return true;
  }

  return false;
}

std::string CrazyhouseBoard::DebugString(bool shredder_fen) const {
  std::string s;
  s = absl::StrCat("FEN: ", ToFEN(shredder_fen), "\n");
  absl::StrAppend(&s, "\n  ---------------------------------\n");
  for (int8_t y = board_size_ - 1; y >= 0; --y) {
    // Rank label.
    absl::StrAppend(&s, RankToString(y), " ");

    // Pieces on the rank.
    for (int8_t x = 0; x < board_size_; ++x) {
      Square sq{x, y};
      absl::StrAppend(&s, "| ", at(sq).ToString(), " ");
    }
    absl::StrAppend(&s, "|\n");
    absl::StrAppend(&s, "  ---------------------------------\n");
  }

  // File labels.
  absl::StrAppend(&s, "    ");
  for (int8_t x = 0; x < board_size_; ++x) {
    absl::StrAppend(&s, FileToString(x), "   ");
  }
  absl::StrAppend(&s, "\n");

  absl::StrAppend(&s, "To play: ", to_play_ == Color::kWhite ? "W" : "B", "\n");
  absl::StrAppend(&s, "En passant square: ", SquareToString(EpSquare()), "\n");
  absl::StrAppend(&s, "50-moves clock: ", IrreversibleMoveCounter(), "\n");
  absl::StrAppend(&s, "Move number: ", move_number_, "\n\n");

  absl::StrAppend(&s, "Castling rights:\n");
  absl::StrAppend(&s, "White left (queen-side): ",
                  CastlingRight(Color::kWhite, CastlingDirection::kLeft), "\n");
  if (CastlingRight(Color::kWhite, CastlingDirection::kLeft)) {
    absl::StrAppend(
        &s, "White left (queen-side) rook: ",
        MaybeCastlingRookSquare(Color::kWhite, CastlingDirection::kLeft)
            .value()
            .ToString(),
        "\n");
  }
  absl::StrAppend(&s, "White right (king-side): ",
                  CastlingRight(Color::kWhite, CastlingDirection::kRight),
                  "\n");
  if (CastlingRight(Color::kWhite, CastlingDirection::kRight)) {
    absl::StrAppend(
        &s, "White right (king-side) rook: ",
        MaybeCastlingRookSquare(Color::kWhite, CastlingDirection::kRight)
            .value()
            .ToString(),
        "\n");
  }
  absl::StrAppend(&s, "Black left (queen-side): ",
                  CastlingRight(Color::kBlack, CastlingDirection::kLeft), "\n");
  if (CastlingRight(Color::kBlack, CastlingDirection::kLeft)) {
    absl::StrAppend(
        &s, "Black left (queen-side) rook: ",
        MaybeCastlingRookSquare(Color::kBlack, CastlingDirection::kLeft)
            .value()
            .ToString(),
        "\n");
  }
  absl::StrAppend(&s, "Black right (king-side): ",
                  CastlingRight(Color::kBlack, CastlingDirection::kRight),
                  "\n");
  if (CastlingRight(Color::kBlack, CastlingDirection::kRight)) {
    absl::StrAppend(
        &s, "Black right (king-side) rook: ",
        MaybeCastlingRookSquare(Color::kBlack, CastlingDirection::kRight)
            .value()
            .ToString(),
        "\n");
  }
  absl::StrAppend(&s, "\n");

  return s;
}

// King moves without castling.
template <typename YieldFn>
void CrazyhouseBoard::GenerateKingDestinations_(Square sq, Color color,
                                                const YieldFn& yield) const {
  static const std::array<Offset, 8> kOffsets = {
      {{1, 0}, {1, 1}, {1, -1}, {0, 1}, {0, -1}, {-1, 1}, {-1, 0}, {-1, -1}}};

  for (const auto& offset : kOffsets) {
    Square dest = sq + offset;
    if (InBoardArea(dest) && IsEmptyOrEnemy(dest, color)) {
      yield(dest);
    }
  }
}

// Whether all squares between sq1 and sq2 exclusive are empty, and
// optionally safe (not under attack).
//
// The exception_square only set to something in between from_sq and to_sq in
// Chess960 (because it can contain the rook the king is jumping over or the
// king the rook is jumping over). In that case, it does not check for that
// space being occupied to prevent the king from castling.
bool CrazyhouseBoard::CanCastleBetween(Square from_sq, Square to_sq,
                                       bool check_safe_from_opponent,
                                       PseudoLegalMoveSettings settings,
                                       Square exception_square) const {
  SPIEL_DCHECK_EQ(from_sq.y, to_sq.y);
  const int y = from_sq.y;
  const Color& our_color = at(from_sq).color;

  const int x_start = std::min(from_sq.x, to_sq.x);
  const int x_end = std::max(from_sq.x, to_sq.x);

  // Need to explicitly check the final squares are empty in Chess960. The final
  // square must be empty (unless it's the piece being jumped over or it's the
  // king moving into the same square).
  if (to_sq != exception_square && to_sq != from_sq) {
    if ((settings == PseudoLegalMoveSettings::kAcknowledgeEnemyPieces &&
         IsEnemy(to_sq, our_color)) ||
        IsFriendly(to_sq, our_color)) {
      return false;
    }
  }

  for (int x = x_start; x <= x_end; ++x) {
    Square test_square{static_cast<int8_t>(x), static_cast<int8_t>(y)};
    if (check_safe_from_opponent && UnderAttack(test_square, our_color))
      return false;
    if (settings == PseudoLegalMoveSettings::kAcknowledgeEnemyPieces &&
        IsEnemy(test_square, our_color))
      return false;
    const bool x_in_between = x > x_start && x < x_end;
    if (x_in_between && test_square != exception_square &&
        IsFriendly(test_square, our_color)) {
      return false;
    }
  }
  return true;
}

template <typename YieldFn>
void CrazyhouseBoard::GenerateCastlingDestinations_(
    Square sq, Color color, PseudoLegalMoveSettings settings,
    const YieldFn& yield) const {
  // There are 8 conditions for castling -
  // 1. The rook involved must not have moved.
  // 2. The king must not have moved.
  // 3. The rook involved must still be alive.
  // 4. All squares king jumps over must be empty.
  // 5. All squares the rook jumps over must be empty.
  // 6. The squares the king jumps over must not be under attack.
  // 7. The king must not be in check.
  // (8). The square the king ends up in must not be under attack.
  //
  // We don't check for (8) here because this is not unique to castling, and
  // we will check for it later.
  //
  // We use the generalized definition of castling from Chess960, instead of
  // hard-coding starting squares.
  // By Chess960 rules, the king and rook end up in the same positions as in
  // standard chess, but they can start from any squares.
  //
  // Castling to one side doesn't necessarily mean the king will move towards
  // that side.
  // Eg.
  // |RK...R..| + long castle (to the left) =>
  // |..KR.R..|

  // castling is not defined for other chessboards than the standard one
  if (board_size_ != 8) {
    return;
  }

  const auto check_castling_conditions = [this, &sq, &color, &settings](
                                             Square king_sq,
                                             CastlingDirection dir) -> bool {
    const auto& rights = castling_rights_[ToInt(color)];
    Square rook_sq = dir == CastlingDirection::kLeft
                         ? rights.left_castle.value()
                         : rights.right_castle.value();

    int8_t rook_final_x =
        dir == CastlingDirection::kLeft ? 3 /* d-file */ : 5 /* f-file */;
    Square rook_final_sq = Square{rook_final_x, sq.y};
    int8_t king_final_x =
        dir == CastlingDirection::kLeft ? 2 /* c-file */ : 6 /* g-file */;
    Square king_final_sq = Square{king_final_x, sq.y};

    // 4. 5. 6. All squares the king and rook jump over, including the final
    // squares, must be empty. Squares king jumps over must additionally be
    // safe.
    const bool make_king_jump_check =
        !king_in_check_allowed_ &&
        settings == PseudoLegalMoveSettings::kAcknowledgeEnemyPieces;
    if (!CanCastleBetween(rook_sq, rook_final_sq, false, settings, king_sq) ||
        !CanCastleBetween(sq, king_final_sq, make_king_jump_check, settings,
                          rook_sq)) {
      return false;
    }

    return true;
  };

  // 1. 2. 3. Moving the king, moving the rook, or the rook getting captured
  // will reset the flag.
  bool can_left_castle =
      CastlingRight(color, CastlingDirection::kLeft) &&
      check_castling_conditions(sq, CastlingDirection::kLeft);
  bool can_right_castle =
      CastlingRight(color, CastlingDirection::kRight) &&
      check_castling_conditions(sq, CastlingDirection::kRight);

  if (can_left_castle || can_right_castle) {
    // 7. No castling to escape from check.
    if (UnderAttack(sq, color) &&
        !(king_in_check_allowed_ ||
          settings == PseudoLegalMoveSettings::kBreachEnemyPieces)) {
      return;
    }
    if (can_left_castle) {
      yield(Square{static_cast<int8_t>(2), sq.y});
    }

    if (can_right_castle) {
      yield(Square{static_cast<int8_t>(6), sq.y});
    }
  }
}

template <typename YieldFn>
void CrazyhouseBoard::GenerateQueenDestinations_(
    Square sq, Color color, PseudoLegalMoveSettings settings,
    const YieldFn& yield) const {
  GenerateRookDestinations_(sq, color, settings, yield);
  GenerateBishopDestinations_(sq, color, settings, yield);
}

template <typename YieldFn>
void CrazyhouseBoard::GenerateRookDestinations_(
    Square sq, Color color, PseudoLegalMoveSettings settings,
    const YieldFn& yield) const {
  GenerateRayDestinations_(sq, color, settings, {1, 0}, yield);
  GenerateRayDestinations_(sq, color, settings, {-1, 0}, yield);
  GenerateRayDestinations_(sq, color, settings, {0, 1}, yield);
  GenerateRayDestinations_(sq, color, settings, {0, -1}, yield);
}

template <typename YieldFn>
void CrazyhouseBoard::GenerateBishopDestinations_(
    Square sq, Color color, PseudoLegalMoveSettings settings,
    const YieldFn& yield) const {
  GenerateRayDestinations_(sq, color, settings, {1, 1}, yield);
  GenerateRayDestinations_(sq, color, settings, {-1, 1}, yield);
  GenerateRayDestinations_(sq, color, settings, {1, -1}, yield);
  GenerateRayDestinations_(sq, color, settings, {-1, -1}, yield);
}

template <typename YieldFn>
void CrazyhouseBoard::GenerateKnightDestinations_(Square sq, Color color,
                                                  const YieldFn& yield) const {
  for (const auto& offset : kKnightOffsets) {
    Square dest = sq + offset;
    if (InBoardArea(dest) && IsEmptyOrEnemy(dest, color)) {
      yield(dest);
    }
  }
}

// Pawn moves without captures.
template <typename YieldFn>
void CrazyhouseBoard::GeneratePawnDestinations_(
    Square sq, Color color, PseudoLegalMoveSettings settings,
    const YieldFn& yield) const {
  int8_t y_direction = color == Color::kWhite ? 1 : -1;
  Square dest = sq + Offset{0, y_direction};
  if (InBoardArea(dest) &&
      (IsEmpty(dest) ||
       (IsEnemy(dest, color) &&
        settings == PseudoLegalMoveSettings::kBreachEnemyPieces))) {
    yield(dest);

    // Test for double move. Only defined on standard board
    if (board_size_ == 8 && IsPawnStartingRank(sq, color)) {
      dest = sq + Offset{0, static_cast<int8_t>(2 * y_direction)};
      if (IsEmpty(dest) ||
          (IsEnemy(dest, color) &&
           settings == PseudoLegalMoveSettings::kBreachEnemyPieces)) {
        yield(dest);
      }
    }
  }
}

// Pawn capture destinations, with or without en passant.
template <typename YieldFn>
void CrazyhouseBoard::GeneratePawnCaptureDestinations_(
    Square sq, Color color, PseudoLegalMoveSettings settings, bool include_ep,
    const YieldFn& yield) const {
  int8_t y_direction = color == Color::kWhite ? 1 : -1;
  Square dest = sq + Offset{1, y_direction};
  if (InBoardArea(dest) &&
      (IsEnemy(dest, color) || (include_ep && dest == EpSquare()) ||
       (IsEmpty(dest) &&
        settings == PseudoLegalMoveSettings::kBreachEnemyPieces))) {
    yield(dest);
  }

  dest = sq + Offset{-1, y_direction};
  if (InBoardArea(dest) &&
      (IsEnemy(dest, color) || (include_ep && dest == EpSquare()) ||
       (IsEmpty(dest) &&
        settings == PseudoLegalMoveSettings::kBreachEnemyPieces))) {
    yield(dest);
  }
}

template <typename YieldFn>
void CrazyhouseBoard::GenerateRayDestinations_(Square sq, Color color,
                                               PseudoLegalMoveSettings settings,
                                               Offset offset_step,
                                               const YieldFn& yield) const {
  for (Square dest = sq + offset_step; InBoardArea(dest); dest += offset_step) {
    if (IsEmpty(dest)) {
      yield(dest);
    } else if (IsEnemy(dest, color)) {
      yield(dest);
      if (settings == PseudoLegalMoveSettings::kAcknowledgeEnemyPieces) {
        break;
      }
    } else {
      // We have a friendly piece.
      break;
    }
  }
}

std::string CrazyhouseBoard::ToUnicodeString() const {
  std::string out = "\n";
  for (int8_t rank = board_size_ - 1; rank >= 0; --rank) {
    out += std::to_string(rank + 1);
    for (int8_t file = 0; file < board_size_; ++file) {
      out += at(Square{file, rank}).ToUnicode();
    }
    out += '\n';
  }
  out += ' ';
  for (int8_t file = 0; file < board_size_; ++file) {
    out += ('a' + file);
  }
  out += '\n';
  return out;
}

char CrazyhouseBoard::ShredderCastlingRightChar(Color color,
                                                CastlingDirection dir) const {
  std::optional<Square> maybe_rook_sq = MaybeCastlingRookSquare(color, dir);
  if (!maybe_rook_sq.has_value()) {
    return '-';
  }
  Square rook_sq = maybe_rook_sq.value();
  std::string castling_files(color == Color::kWhite
                                 ? kShredderWhiteCastlingFiles
                                 : kShredderBlackCastlingFiles);
  return castling_files[rook_sq.x];
}

std::string CrazyhouseBoard::ToFEN(bool shredder) const {
  std::string fen;

  // ----- 1. Board -----
  for (int8_t rank = board_size_ - 1; rank >= 0; --rank) {
    int num_empty = 0;

    for (int8_t file = 0; file < board_size_; ++file) {
      auto piece = at(Square{file, rank});

      if (piece == kEmptyPiece) {
        ++num_empty;
      } else {
        if (num_empty > 0) {
          absl::StrAppend(&fen, num_empty);
          num_empty = 0;
        }
        absl::StrAppend(&fen, piece.ToString());
      }
    }

    if (num_empty > 0) absl::StrAppend(&fen, num_empty);
    if (rank > 0) fen.push_back('/');
  }

  // ----- 1.5 🙂 Crazyhouse pockets -----
  std::string pockets;

  // white pockets: Pawn, Knight, Bishop, Rook, Queen indices 0..4
  for (Color color : {Color::kWhite, Color::kBlack}) {
    const Pocket& pocket =
        (color == Color::kWhite) ? white_pocket_ : black_pocket_;
    for (PieceType ptype : Pocket::PieceTypes()) {
      Piece pocket_piece{color, ptype};
      char c = pocket_piece.ToString()[0];
      pockets.append(pocket.Count(ptype), c);
    }
  }
  if (!pockets.empty()) {
    absl::StrAppend(&fen, "[", pockets, "]");
  }

  // ----- 2. Side to move -----
  absl::StrAppend(&fen, " ", to_play_ == Color::kWhite ? "w" : "b");

  // ----- 3. Castling -----
  absl::StrAppend(&fen, " ");
  std::string castling_rights;

  if (CastlingRight(Color::kWhite, CastlingDirection::kRight)) {
    castling_rights.push_back(
        shredder ? ShredderCastlingRightChar(Color::kWhite,
                                             CastlingDirection::kRight)
                 : 'K');
  }
  if (CastlingRight(Color::kWhite, CastlingDirection::kLeft)) {
    castling_rights.push_back(
        shredder
            ? ShredderCastlingRightChar(Color::kWhite, CastlingDirection::kLeft)
            : 'Q');
  }
  if (CastlingRight(Color::kBlack, CastlingDirection::kRight)) {
    castling_rights.push_back(
        shredder ? ShredderCastlingRightChar(Color::kBlack,
                                             CastlingDirection::kRight)
                 : 'k');
  }
  if (CastlingRight(Color::kBlack, CastlingDirection::kLeft)) {
    castling_rights.push_back(
        shredder
            ? ShredderCastlingRightChar(Color::kBlack, CastlingDirection::kLeft)
            : 'q');
  }

  absl::StrAppend(&fen, castling_rights.empty() ? "-" : castling_rights);

  // ----- 4. En passant -----
  absl::StrAppend(&fen, " ");
  absl::StrAppend(
      &fen, EpSquare() == kInvalidSquare ? "-" : SquareToString(EpSquare()));

  // ----- 5. Halfmove clock -----
  absl::StrAppend(&fen, " ", irreversible_move_counter_);

  // ----- 6. Move number -----
  absl::StrAppend(&fen, " ", move_number_);

  return fen;
}

// Used in Dark Chess (see games/dark_chess.{h,cc})
std::string CrazyhouseBoard::ToDarkFEN(
    const ObservationTable& observability_table, Color color) const {
  std::string fen;

  // 1. encode the board.
  for (int8_t rank = board_size_ - 1; rank >= 0; --rank) {
    int num_empty = 0;
    for (int8_t file = 0; file < board_size_; ++file) {
      size_t index = SquareToIndex_(crazyhouse::Square{file, rank});
      if (!observability_table[index]) {
        if (num_empty > 0) {
          fen += std::to_string(num_empty);
          num_empty = 0;
        }
        fen.push_back('?');
      } else {
        const Piece& piece = at(crazyhouse::Square{file, rank});
        if (piece == crazyhouse::kEmptyPiece) {
          ++num_empty;
        } else {
          if (num_empty > 0) {
            fen += std::to_string(num_empty);
            num_empty = 0;
          }
          absl::StrAppend(&fen, piece.ToString());
        }
      }
    }
    if (num_empty > 0) {
      absl::StrAppend(&fen, num_empty);
    }
    if (rank > 0) {
      fen.push_back('/');
    }
  }

  // 2. color to play.
  absl::StrAppend(&fen, " ", ToPlay() == crazyhouse::Color::kWhite ? "w" : "b");

  // 3. by castling rights.
  absl::StrAppend(&fen, " ");
  std::string castling_rights;
  if (color == crazyhouse::Color::kWhite) {
    if (CastlingRight(crazyhouse::Color::kWhite,
                      crazyhouse::CastlingDirection::kRight)) {
      castling_rights.push_back('K');
    }
    if (CastlingRight(crazyhouse::Color::kWhite,
                      crazyhouse::CastlingDirection::kLeft)) {
      castling_rights.push_back('Q');
    }
  } else {
    if (CastlingRight(crazyhouse::Color::kBlack,
                      crazyhouse::CastlingDirection::kRight)) {
      castling_rights.push_back('k');
    }
    if (CastlingRight(crazyhouse::Color::kBlack,
                      crazyhouse::CastlingDirection::kLeft)) {
      castling_rights.push_back('q');
    }
  }
  absl::StrAppend(&fen, castling_rights.empty() ? "-" : castling_rights);

  // 4. en passant square
  std::string ep_square = "-";
  if (EpSquare() != kInvalidSquare) {
    int8_t reversed_y_direction = color == Color::kWhite ? -1 : 1;
    Square from = EpSquare() + Offset{1, reversed_y_direction};
    Piece piece = at(from);
    if (piece.color == color && piece.type == PieceType::kPawn) {
      ep_square = SquareToString(EpSquare());
    } else {
      from = EpSquare() + Offset{-1, reversed_y_direction};
      piece = at(from);
      if (piece.color == color && piece.type == PieceType::kPawn) {
        ep_square = SquareToString(EpSquare());
      }
    }
  }
  absl::StrAppend(&fen, " ", ep_square);

  // 5. half-move clock for 50-move rule
  absl::StrAppend(&fen, " ", IrreversibleMoveCounter());

  // 6. full-move clock
  absl::StrAppend(&fen, " ", move_number_);

  return fen;
}

// For purposes of the hash
// we  will saturate the pocket piece count at 16,
// although the actual piece count can go beyond that.
static constexpr int kMaxPocketHashCount = 16;
static const ZobristTableU64<2, 5, kMaxPocketHashCount + 1> kPocketZobrist(
    /*seed=*/2825712);

inline int HashCount(int n) { return std::min(n, kMaxPocketHashCount); }

void CrazyhouseBoard::AddToPocket(Color owner, PieceType piece, int count) {
  Pocket& pocket = owner == Color::kWhite ? white_pocket_ : black_pocket_;

  for (int i = 0; i < count; ++i) {
    int old = pocket.Count(piece);
    int new_ = old + 1;

    int old_hash = HashCount(old);
    int new_hash = HashCount(new_);

    if (old_hash != new_hash) {
      zobrist_hash_ ^=
          kPocketZobrist[ToInt(owner)][pocket.Index(piece)][old_hash];
      zobrist_hash_ ^=
          kPocketZobrist[ToInt(owner)][pocket.Index(piece)][new_hash];
    }

    pocket.Increment(piece, 1);
  }
}

void CrazyhouseBoard::RemoveFromPocket(Color owner, PieceType piece) {
  Pocket& pocket = owner == Color::kWhite ? white_pocket_ : black_pocket_;
  int old = pocket.Count(piece);
  SPIEL_CHECK_GT(old, 0);

  int new_ = old - 1;

  int old_hash = HashCount(old);
  int new_hash = HashCount(new_);

  if (old_hash != new_hash) {
    zobrist_hash_ ^=
        kPocketZobrist[ToInt(owner)][pocket.Index(piece)][old_hash];
    zobrist_hash_ ^=
        kPocketZobrist[ToInt(owner)][pocket.Index(piece)][new_hash];
  }

  pocket.Decrement(piece);
}

void CrazyhouseBoard::set_square(Square sq, Piece piece) {
  static const ZobristTableU64<k2dMaxBoardSize, 3, 11> kZobristValues(
      /*seed=*/2765481);

  // First, remove the current piece from the hash.
  auto position = SquareToIndex_(sq);
  auto current_piece = at(sq);
  zobrist_hash_ ^=
      kZobristValues[position][static_cast<int>(current_piece.color)]
                    [static_cast<int>(current_piece.type)];

  // Then add the new piece
  zobrist_hash_ ^= kZobristValues[position][static_cast<int>(piece.color)]
                                 [static_cast<int>(piece.type)];

  board_[position] = piece;
}

std::optional<Square> CrazyhouseBoard::MaybeCastlingRookSquare(
    Color side, CastlingDirection direction) const {
  switch (direction) {
    case CastlingDirection::kLeft:
      return castling_rights_[ToInt(side)].left_castle;
    case CastlingDirection::kRight:
      return castling_rights_[ToInt(side)].right_castle;
    default:
      SpielFatalError("Unknown direction.");
      return Square{0, 0};
  }
}

int ToInt(CastlingDirection direction) {
  switch (direction) {
    case CastlingDirection::kLeft:
      return 0;
    case CastlingDirection::kRight:
      return 1;
    case CastlingDirection::kNone:
      return 2;
    default:
      SpielFatalError("Unknown direction.");
      return 0;
  }
}

void CrazyhouseBoard::SetCastlingRight(
    Color side, CastlingDirection direction,
    std::optional<Square> maybe_rook_square) {
  static const ZobristTableU64<2, 2, 2> kZobristValues(/*seed=*/876387212);

  // Remove old value from hash (note that we only use bool for castling rights,
  // since all states derived from the same game will have the same initial rook
  // squares).
  bool can_castle_before = MaybeCastlingRookSquare(side, direction).has_value();
  zobrist_hash_ ^=
      kZobristValues[ToInt(side)][ToInt(direction)][can_castle_before];

  // Then add the new value.
  bool can_castle_now = maybe_rook_square.has_value();
  zobrist_hash_ ^=
      kZobristValues[ToInt(side)][ToInt(direction)][can_castle_now];
  switch (direction) {
    case CastlingDirection::kLeft:
      castling_rights_[ToInt(side)].left_castle = maybe_rook_square;
      break;
    case CastlingDirection::kRight:
      castling_rights_[ToInt(side)].right_castle = maybe_rook_square;
      break;
    case CastlingDirection::kNone:
      SpielFatalError("Setting castling right when direction is none.");
  }
}

Square CrazyhouseBoard::FindRookForCastling(Color color,
                                            CastlingDirection dir) const {
  Square my_king = find(Piece{color, PieceType::kKing});
  Piece rook_to_find{color, PieceType::kRook};
  int canonical_x = dir == CastlingDirection::kLeft ? 0 : (board_size_ - 1);
  Square canonical_sq = Square{static_cast<int8_t>(canonical_x), my_king.y};
  if (board_[SquareToIndex_(canonical_sq)] == rook_to_find) {
    return canonical_sq;
  } else {
    // Find all rooks.
    int x_offset = dir == CastlingDirection::kLeft ? -1 : 1;
    int x = my_king.x + x_offset;
    std::set<Square> rooks;
    while (x < board_size_ && x >= 0) {
      auto sq = Square{static_cast<int8_t>(x), my_king.y};
      auto index = SquareToIndex_(sq);
      if (board_[index] == rook_to_find) {
        rooks.insert(sq);
      }
      x += x_offset;
    }
    // Failing here means the FEN is either from chess960 or malformed (the FEN
    // says we have castling rights, but there is no rook on the canonical
    // square, and more than one rook in the castling direction). This provides
    // partial support for chess960, but not for loading a mid-game chess960
    // position where two rooks ended up on the same side, while there's still
    // castling right on that side (we can't determine which rook to castle
    // with then). Solving this will require implementing a chess960-specific
    // FEN format.
    SPIEL_CHECK_EQ(rooks.size(), 1);
    return *rooks.begin();
  }
}

void CrazyhouseBoard::SetToPlay(Color c) {
  static const ZobristTableU64<2> kZobristValues(/*seed=*/284628);

  // Remove old color and add new to play.
  zobrist_hash_ ^= kZobristValues[ToInt(to_play_)];
  zobrist_hash_ ^= kZobristValues[ToInt(c)];
  to_play_ = c;
}

void CrazyhouseBoard::SetIrreversibleMoveCounter(int c) {
  irreversible_move_counter_ = c;
}

void CrazyhouseBoard::SetMovenumber(int move_number) {
  move_number_ = move_number;
}

bool CrazyhouseBoard::EpSquareThreatened(Square ep_square) const {
  // If the en-passant square is set, look to see if there are pawns of the
  // opponent that could capture via en-passant.
  if (ep_square == kInvalidSquare) {
    return false;
  }

  Color ep_color = Color::kEmpty;
  Offset offset1 = {0, 0};
  Offset offset2 = {0, 0};
  if (ep_square.y == 2) {
    ep_color = Color::kWhite;
    offset1 = {-1, +1};
    offset2 = {+1, +1};
  } else if (ep_square.y == 5) {
    ep_color = Color::kBlack;
    offset1 = {-1, -1};
    offset2 = {+1, -1};
  } else {
    SpielFatalError(absl::StrCat("Invalid en passant square: ", ep_square.y));
  }

  Square sq1 = ep_square + offset1;
  if (InBoardArea(sq1) && IsEnemy(sq1, ep_color) &&
      at(sq1).type == PieceType::kPawn) {
    return true;
  }

  Square sq2 = ep_square + offset2;
  if (InBoardArea(sq2) && IsEnemy(sq2, ep_color) &&
      at(sq2).type == PieceType::kPawn) {
    return true;
  }

  return false;
}

void CrazyhouseBoard::SetEpSquare(Square sq) {
  static const ZobristTableU64<kMaxBoardSize, kMaxBoardSize> kZobristValues(
      /*seed=*/837261);

  // Only update the hash if the en-passant square is threatened. This is to
  // ensure that the state is properly captured for three-fold repetition
  // detection.
  if (EpSquare() != kInvalidSquare) {
    // Remove en passant square if there was one.
    zobrist_hash_ ^= kZobristValues[EpSquare().x][EpSquare().y];
  }
  if (sq != kInvalidSquare) {
    zobrist_hash_ ^= kZobristValues[sq.x][sq.y];
  }

  ep_square_ = sq;
}

std::string DefaultFen(int board_size) {
  if (board_size == 8)
    return crazyhouse::kDefaultStandardFEN;
  else if (board_size == 4)
    return crazyhouse::kDefaultSmallFEN;
  else
    SpielFatalError(
        "Only board sizes 4 and 8 have their default chessboards. "
        "For other sizes, you have to pass your own FEN.");
}

void Pocket::Increment(PieceType piece, int count) {
  const std::size_t i = Index(piece);
  counts_[i] += count;
}

void Pocket::Decrement(PieceType piece) {
  const std::size_t i = Index(piece);
  SPIEL_CHECK_GT(counts_[i], 0);
  --counts_[i];
}

int Pocket::Count(PieceType piece) const { return counts_[Index(piece)]; }

// A captured promoted piece reverts to being a pawn
std::size_t Pocket::Index(PieceType ptype) {
  switch (ptype) {
    case PieceType::kPawn:
    case PieceType::kKnightP:
    case PieceType::kBishopP:
    case PieceType::kRookP:
    case PieceType::kQueenP:
      return 0;
    case PieceType::kKnight:
      return 1;
    case PieceType::kBishop:
      return 2;
    case PieceType::kRook:
      return 3;
    case PieceType::kQueen:
      return 4;
    default: {
      SpielFatalError(absl::StrCat("Invalid PieceType for Pocket: ",
                                   static_cast<int>(ptype)));
    }
      return 0;  // never happens
  }
}

PieceType Pocket::DropPieceType(int y) {
  switch (y) {
    case 0:
      return PieceType::kPawn;
    case 1:
      return PieceType::kKnight;
    case 2:
      return PieceType::kBishop;
    case 3:
      return PieceType::kRook;
    case 4:
      return PieceType::kQueen;
    default:
      return PieceType::kEmpty;
  }
}

}  // namespace crazyhouse
}  // namespace open_spiel
