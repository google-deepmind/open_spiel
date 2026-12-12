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

#include "open_spiel/games/universal_poker/universal_poker.h"

#include <sys/types.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <ostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#include <utility>

#include "absl/algorithm/container.h"
#include "absl/memory/memory.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "open_spiel/games/universal_poker/acpc/project_acpc_server/game.h"
#include "open_spiel/game_parameters.h"
#include "open_spiel/games/universal_poker/acpc_cpp/acpc_game.h"
#include "open_spiel/games/universal_poker/logic/card_set.h"
#include "open_spiel/games/universal_poker/logic/gamedef.h"
#include "open_spiel/observer.h"
#include "open_spiel/spiel.h"
#include "open_spiel/spiel_bots.h"
#include "open_spiel/spiel_globals.h"
#include "open_spiel/spiel_utils.h"

namespace open_spiel {
namespace universal_poker {
namespace {

std::string BettingAbstractionToString(const BettingAbstraction &betting) {
  switch (betting) {
    case BettingAbstraction::kFC: {
      return "BettingAbstration: FC";
      break;
    }
    case BettingAbstraction::kFCHPA: {
      return "BettingAbstration: FCPHA";
      break;
    }
    case BettingAbstraction::kFCPA: {
      return "BettingAbstration: FCPA";
      break;
    }
    case BettingAbstraction::kFULLGAME: {
      return "BettingAbstraction: FULLGAME";
      break;
    }
    default:
      SpielFatalError("Unknown betting abstraction.");
      break;
  }
}

// Does not support chance actions.
// TODO(author1): Remove all of the many varieties of action types and
// switch to use a single enum, preferably project_acpc_server::ActionType.
acpc_cpp::ACPCState::ACPCActionType UniversalPokerActionTypeToACPCActionType(
    StateActionType type) {
  if (type == StateActionType::ACTION_DEAL) {
    SpielFatalError("ACPC does not support deal action types.");
  }
  if (type == StateActionType::ACTION_FOLD) {
    return acpc_cpp::ACPCState::ACPC_FOLD;
  }
  if (type == StateActionType::ACTION_CHECK_CALL) {
    return acpc_cpp::ACPCState::ACPC_CALL;
  }
  if (type == StateActionType::ACTION_BET ||
      type == StateActionType::ACTION_ALL_IN) {
    return acpc_cpp::ACPCState::ACPC_RAISE;
  }
  SpielFatalError(absl::StrCat("Action not found: ", type));

  // Should never be called.
  return acpc_cpp::ACPCState::ACPC_INVALID;
}

}  // namespace

const GameType kGameType{
    /*short_name=*/"universal_poker",
    /*long_name=*/"Universal Poker",
    GameType::Dynamics::kSequential,
    GameType::ChanceMode::kExplicitStochastic,
    GameType::Information::kImperfectInformation,
    GameType::Utility::kZeroSum,
    GameType::RewardModel::kTerminal,
    /*max_num_players=*/10,
    /*min_num_players=*/2,
    /*provides_information_state_string=*/true,
    /*provides_information_state_tensor=*/true,
    /*provides_observation_string=*/true,
    /*provides_observation_tensor=*/true,
    /*parameter_specification=*/

    {
        // The ACPC code uses a specific configuration file to describe the
        // game. For more details, see
        // https://github.com/ethansbrown/acpc/blob/master/project_acpc_server/READMthird_party/open_spiel/integration_tests/playthrough_test.pyE

        // If you wish to construct a universal_poker game directly from one of
        // these ACPC gamedefs see the LoadUniversalPokerGameFromACPCGamedef()
        // wrapper function below.
        // (Note that this is just for convenience; we also support defining the
        // configuration as a typical OpenSpiel game state input. E.g. doing
        //   LoadGame("universal_poker(betting=limit,raiseSize=10 10 20,...)")
        // as per usual).

        // The following has been copied from ACPC documentation:
        //
        // Empty lines or lines with '#' as the very first character will be
        // ignored
        //
        // The Game definitions should start with "gamedef" and end with
        // "end gamedef" and can have the fields documented bellow (case is
        // ignored)
        //
        // If you are creating your own game definitions, please note that
        // game.h defines some constants for maximums in games (e.g., number of
        // rounds). These may need to be changed for games outside of the what
        // is being run for the Annual Computer Poker Competition.

        // The documentation below is adapted from project_acpc_server/game.cc.
        //
        // Number of Players (up to 10)
        {"numPlayers", GameParameter(2)},
        // Betting Type "limit" "nolimit"
        {"betting", GameParameter(std::string("nolimit"))},
        // The stack size for each player at the start of each hand (for
        // no-limit). It will be ignored on "limit".
        // Note: it's somewhat unclear what happens behind the scenes with the
        // stack sizes in limit games. Although it _appears_ to default to
        // INT32_MAX for all players (regardless of whether stack was or was
        // not provided).
        {"stack", GameParameter(std::string("1200 1200"))},
        // The size of the blinds for each player (relative to the dealer)
        {"blind", GameParameter(std::string("100 100"))},
        // The size of raises on each round (for limit games only) as numrounds
        // integers. It will be ignored for nolimit games.
        {"raiseSize", GameParameter(std::string("100 100"))},
        // Number of betting rounds per hand of the game
        {"numRounds", GameParameter(2)},
        // The player that acts first (relative to the dealer) on each round
        {"firstPlayer", GameParameter(std::string("1 1"))},
        // maxraises - the maximum number of raises on each round. If not
        // specified, it will default to UINT8_MAX.
        {"maxRaises", GameParameter(std::string(""))},
        // The number of different suits in the deck.
        // WARNING: Must be 4. The ACPC card encoding uses
        // makeCard(rank, suit) = rank * MAX_SUITS + suit where MAX_SUITS is
        // hardcoded to 4 in project_acpc_server/game.h. Using numSuits < 4
        // causes ChanceOutcomeToCard() to produce out-of-bounds indices.
        {"numSuits", GameParameter(4)},
        // The number of different ranks in the deck
        {"numRanks", GameParameter(6)},
        // The number of private cards to  deal to each player
        {"numHoleCards", GameParameter(1)},
        // The number of cards revealed on each round
        {"numBoardCards", GameParameter(std::string("0 1"))},
        // Specify which actions are available to the player, in both limit and
        // nolimit games. Available options are: "fc" for fold and check/call.
        // "fcpa" for fold, check/call, bet pot and all in (default).
        // Use "fullgame" for the unabstracted game.
        {"bettingAbstraction", GameParameter(std::string("fcpa"))},
        // Number of simulations to run when calling CalculateOdds. Defaults to
        // 0, which means that the odds of winning will not be calculated, to
        // maintain performance by avoiding the overhead of the simulations.
        {"calcOddsNumSims", GameParameter(0)},

        // ------------------------------------------------------------------------
        // Following parameters are used to specify specific subgame.
        {"potSize", GameParameter(0)},
        // Board cards that have been revealed. Must be in the format
        // of logic::CardSet -- kSuitChars, kRankChars
        {"boardCards", GameParameter("")},
        // A space separated list of reach probabilities for each player in a
        // subgame. When there are in total N cards in the deck, two players,
        // and each player gets 2 cards, there should be:
        //
        //   N*(N-1) / 2                     * 2                 = N*(N-1)
        //           ^ ignore card order     ^ number of players
        //
        // N*(N-1) reach probabilities.
        // Currently supported only for the setting of 2 players, 4 suits, 13
        // cards
        {"handReaches", GameParameter("")},
    }};

std::shared_ptr<const Game> Factory(const GameParameters &params) {
  return std::make_unique<UniversalPokerGame>(params);
}

REGISTER_SPIEL_GAME(kGameType, Factory);

open_spiel::RegisterSingleTensorObserver single_tensor(kGameType.short_name);

// Returns how many actions are available at a choice node (3 when limit
// and 4 for no limit).
// TODO(author2): Is that a bug? There are 5 actions? Is no limit means
// "bet bot" is added? or should "all in" be also added?
inline uint32_t GetMaxBettingActions(const acpc_cpp::ACPCGame &acpc_game) {
  return acpc_game.IsLimitGame() ? 3 : 4;
}

// namespace universal_poker
UniversalPokerState::UniversalPokerState(std::shared_ptr<const Game> game)
    : State(game),
      acpc_game_(
          static_cast<const UniversalPokerGame *>(game.get())->GetACPCGame()),
      acpc_state_(acpc_game_),
      deck_(/*num_suits=*/acpc_game_->NumSuitsDeck(),
            /*num_ranks=*/acpc_game_->NumRanksDeck()),
      cur_player_(kChancePlayerId),
      possibleActions_(ACTION_DEAL),
      betting_abstraction_(
          static_cast<const UniversalPokerGame *>(game.get())
              ->betting_abstraction()),
      calc_odds_num_sims_(
          static_cast<const UniversalPokerGame *>(game.get())
              ->calc_odds_num_sims()) {
  // -- Optionally apply subgame parameters. -----------------------------------
  // Pot size.
  const int pot_size = game->GetParameters().at("potSize").int_value();
  if (pot_size > 0) {
    acpc_state_.SetPotSize(pot_size);
  }
  // Board cards.
  const std::string board_cards =
      game->GetParameters().at("boardCards").string_value();
  if (!board_cards.empty()) {
    // Add the cards.
    logic::CardSet cs(board_cards);
    int before_add = deck_.NumCards();
    for (uint8_t card : cs.ToCardArray()) {
      AddBoardCard(card);
      deck_.RemoveCard(card);
    }
    SPIEL_CHECK_EQ(deck_.NumCards(), before_add - cs.NumCards());
    // Advance the round according to the number of board cards.
    int num_cards = cs.NumCards();
    int round = 0;
    do  {
      num_cards -= acpc_game_->NumBoardCards(round);
      round++;
    } while (round < acpc_game_->NumRounds() && num_cards > 0);
    acpc_state_.mutable_state()->round = round - 1;
  }
  // Set specific hand reach probabilities.
  const std::string handReaches =
      game->GetParameters().at("handReaches").string_value();
  if (!handReaches.empty()) {
    std::stringstream iss(handReaches);
    double number;
    while ( iss >> number ) {
      handReaches_.push_back(number);
    }
    SPIEL_CHECK_EQ(handReaches_.size(), kSubgameUniqueHands * 2);
    SPIEL_CHECK_TRUE(IsSubgame());
  }
}

std::string UniversalPokerState::ToString() const {
  std::string str =
      absl::StrCat(BettingAbstractionToString(betting_abstraction_), "\n");
  for (int p = 0; p < acpc_game_->GetNbPlayers(); ++p) {
    absl::StrAppend(&str, "P", p, " Cards: ", HoleCards(p).ToString(), "\n");
  }
  absl::StrAppend(&str, "BoardCards ", BoardCards().ToString(), "\n");

  if (IsChanceNode()) {
    absl::StrAppend(&str, "PossibleCardsToDeal ", deck_.ToString(), "\n");
  }
  if (IsTerminal()) {
    for (int p = 0; p < acpc_game_->GetNbPlayers(); ++p) {
      absl::StrAppend(&str, "P", p, " Reward: ", GetTotalReward(p), "\n");
    }
  }
  absl::StrAppend(&str, "Node type?: ");
  if (IsChanceNode()) {
    absl::StrAppend(&str, "Chance node\n");
  } else if (IsTerminal()) {
    absl::StrAppend(&str, "Terminal Node!\n");
  } else {
    absl::StrAppend(&str, "Player node for player ", cur_player_, "\n");
  }

  if (betting_abstraction_ == BettingAbstraction::kFC ||
      betting_abstraction_ == BettingAbstraction::kFCPA) {
    absl::StrAppend(&str, "PossibleActions (", GetPossibleActionCount(),
                    "): [");
    for (StateActionType action : ALL_ACTIONS) {
      if (action & possibleActions_) {
        if (action == ACTION_ALL_IN) absl::StrAppend(&str, " ACTION_ALL_IN ");
        if (action == ACTION_BET) absl::StrAppend(&str, " ACTION_BET ");
        if (action == ACTION_CHECK_CALL) {
          absl::StrAppend(&str, " ACTION_CHECK_CALL ");
        }
        if (action == ACTION_FOLD) absl::StrAppend(&str, " ACTION_FOLD ");
        if (action == ACTION_DEAL) absl::StrAppend(&str, " ACTION_DEAL ");
      }
    }
  }
  absl::StrAppend(&str, "]", "\nRound: ", acpc_state_.GetRound(),
                  "\nACPC State: ", acpc_state_.ToString(),
                  "\nAction Sequence: ", actionSequence_);
  return str;
}

std::string UniversalPokerState::ActionToString(Player player,
                                                Action move) const {
  std::string move_str;
  if (IsChanceNode()) {
    if (IsSubgame()) {
      // In subgames, there is a single large chance node that encodes the
      // card combination of all players. So we don't decode it here.
      move_str = absl::StrCat("Deal(", move, ")");
    } else {
      uint8_t card = ChanceOutcomeToCard(move);
      std::string card_str = logic::CardSet(
          acpc_game_->NumSuitsDeck(),
          acpc_game_->NumRanksDeck()).CardToString(card);
      move_str = absl::StrCat("Deal ", card_str);
    }
  } else if (static_cast<ActionType>(move) == ActionType::kFold) {
    move_str = "Fold";
  } else if (static_cast<ActionType>(move) == ActionType::kCall) {
    move_str = "Call";
  } else if (static_cast<ActionType>(move) == ActionType::kHalfPot &&
             // Avoids an edge case where we interpret a bet size that's
             // literally meant to be '4' as a half pot bet (since that's the
             // actual value of ActionTye::kHalfPot).
             betting_abstraction_ != BettingAbstraction::kFULLGAME) {
    move_str = "HalfPot";
  } else if (betting_abstraction_ == BettingAbstraction::kFULLGAME) {
    SPIEL_CHECK_GE(move, 2);
    move_str = absl::StrCat("Bet", move);
  } else if (static_cast<ActionType>(move) == ActionType::kBet) {
    move_str = "Bet";
  } else if (static_cast<ActionType>(move) == ActionType::kAllIn) {
    move_str = "AllIn";
  } else if (move > kBet) {
    SPIEL_CHECK_EQ(betting_abstraction_, BettingAbstraction::kFCHPA);
    move_str = absl::StrCat("r", move);
  } else {
    SpielFatalError(absl::StrCat("Unknown action: ", move));
  }
  return absl::StrCat("player=", player, " move=", move_str);
}

bool UniversalPokerState::IsTerminal() const {
  bool finished = cur_player_ == kTerminalPlayerId;
  SPIEL_CHECK_TRUE(acpc_state_.IsFinished() || !finished);
  return finished;
}

bool UniversalPokerState::IsChanceNode() const {
  return cur_player_ == kChancePlayerId;
}

Player UniversalPokerState::CurrentPlayer() const {
  if (IsTerminal()) {
    return kTerminalPlayerId;
  }
  if (IsChanceNode()) {
    return kChancePlayerId;
  }

  return Player(acpc_state_.CurrentPlayer());
}

std::vector<double> UniversalPokerState::Returns() const {
  if (!IsTerminal()) {
    return std::vector<double>(NumPlayers(), 0.0);
  }

  std::vector<double> returns(NumPlayers());
  for (Player player = 0; player < NumPlayers(); ++player) {
    // Money vs money at start.
    returns[player] = GetTotalReward(player);
  }

  return returns;
}

void UniversalPokerState::InformationStateTensor(
    Player player, absl::Span<float> values) const {
  SPIEL_CHECK_GE(player, 0);
  SPIEL_CHECK_LT(player, num_players_);

  SPIEL_CHECK_EQ(values.size(), game_->InformationStateTensorShape()[0]);
  std::fill(values.begin(), values.end(), 0.);

  // Layout:
  //   my player number: num_players bits
  //   my cards: Initial deck size bits (1 means you have the card), i.e.
  //             MaxChanceOutcomes() = NumSuits * NumRanks
  //   public cards: Same as above, but for the public cards.
  //   action sequence: (max game length)*2 bits (fold/raise/call/all-in)
  //   action sequence sizings: (max game length) integers with value >= 0,
  //                             0 when corresponding to 'deal' or 'check'.
  int offset = 0;

  // Mark who I am.
  values[player] = 1;
  offset += NumPlayers();

  const logic::CardSet full_deck(acpc_game_->NumSuitsDeck(),
                                 acpc_game_->NumRanksDeck());
  const std::vector<uint8_t> deckCards = full_deck.ToCardArray();
  logic::CardSet holeCards = HoleCards(player);
  logic::CardSet boardCards = BoardCards();

  // Mark my private cards
  // (Note: it should be way more efficient to iterate over the cards of the
  // player, rather than iterating over all the cards. We may want to change
  // this in the future.)
  for (uint32_t i = 0; i < full_deck.NumCards(); i++) {
    values[i + offset] = holeCards.ContainsCards(deckCards[i]) ? 1.0 : 0.0;
  }
  offset += full_deck.NumCards();

  // Mark the public cards
  for (int i = 0; i < full_deck.NumCards(); ++i) {
    values[i + offset] = boardCards.ContainsCards(deckCards[i]) ? 1.0 : 0.0;
  }
  offset += full_deck.NumCards();

  const std::string actionSeq = GetActionSequence();
  const int length = actionSeq.length();
  SPIEL_CHECK_LT(length, game_->MaxGameLength());

  // Mark the action sequence (abstracted).
  for (int i = 0; i < length; ++i) {
    SPIEL_CHECK_LT(offset + i + 1, values.size());
    if (actionSeq[i] == 'c') {
      // Encode call as 10.
      values[offset + (2 * i)] = 1;
      values[offset + (2 * i) + 1] = 0;
    } else if (actionSeq[i] == 'p') {
      // Encode raise as 01.
      values[offset + (2 * i)] = 0;
      values[offset + (2 * i) + 1] = 1;
    } else if (actionSeq[i] == 'a') {
      // Encode all-in as 11.
      values[offset + (2 * i)] = 1;
      values[offset + (2 * i) + 1] = 1;
    } else if (actionSeq[i] == 'f') {
      // Encode fold as 00.
      // TODO(author2): Should this be 11?
      values[offset + (2 * i)] = 0;
      values[offset + (2 * i) + 1] = 0;
    } else if (actionSeq[i] == 'd') {
      values[offset + (2 * i)] = 0;
      values[offset + (2 * i) + 1] = 0;
    } else {
      SPIEL_CHECK_EQ(actionSeq[i], 'd');
    }
  }
  // Move offset to the end of the abstracted betting sequence (since 2 entries
  // per move).
  offset += game_->MaxGameLength() * 2;

  // Mark the action sequence sizings.
  const std::vector<int> action_sequence_sizings = GetActionSequenceSizings();
  SPIEL_CHECK_EQ(length, action_sequence_sizings.size());
  for (int i = 0; i < length; ++i) {
    values[offset + i] = action_sequence_sizings[i];
  }
  // Move offset to the end of the un-abstracted betting sequence.
  offset += game_->MaxGameLength();

  SPIEL_CHECK_EQ(offset, game_->InformationStateTensorShape()[0]);
}

void UniversalPokerState::ObservationTensor(Player player,
                                            absl::Span<float> values) const {
  SPIEL_CHECK_GE(player, 0);
  SPIEL_CHECK_LT(player, NumPlayers());

  SPIEL_CHECK_EQ(values.size(), game_->ObservationTensorShape()[0]);
  std::fill(values.begin(), values.end(), 0.);

  // Layout of observation:
  //   my player number: num_players bits
  //   my cards: Initial deck size bits (1 means you have the card), i.e.
  //             MaxChanceOutcomes() = NumSuits * NumRanks
  //   public cards: Same as above, but for the public cards.
  //   the contribution of each player to the pot. num_players integers.
  int offset = 0;

  // Mark who I am.
  values[player] = 1;
  offset += NumPlayers();

  const logic::CardSet full_deck(acpc_game_->NumSuitsDeck(),
                                 acpc_game_->NumRanksDeck());
  const std::vector<uint8_t> all_cards = full_deck.ToCardArray();
  logic::CardSet holeCards = HoleCards(player);
  logic::CardSet boardCards = BoardCards();

  for (uint32_t i = 0; i < full_deck.NumCards(); i++) {
    values[i + offset] = holeCards.ContainsCards(all_cards[i]) ? 1.0 : 0.0;
  }
  offset += full_deck.NumCards();

  for (uint32_t i = 0; i < full_deck.NumCards(); i++) {
    values[i + offset] = boardCards.ContainsCards(all_cards[i]) ? 1.0 : 0.0;
  }
  offset += full_deck.NumCards();

  // Adding the contribution of each players to the pot.
  for (auto p = Player{0}; p < NumPlayers(); p++) {
    values[offset + p] = acpc_state_.CurrentSpent(p);
  }
  offset += NumPlayers();
  SPIEL_CHECK_EQ(offset, game_->ObservationTensorShape()[0]);
}

std::string UniversalPokerState::InformationStateString(Player player) const {
  SPIEL_CHECK_GE(player, 0);
  SPIEL_CHECK_LT(player, acpc_game_->GetNbPlayers());
  const uint32_t pot = acpc_state_.MaxSpend() *
                       (acpc_game_->GetNbPlayers() - acpc_state_.NumFolded());
  std::string money;
  money.reserve(acpc_game_->GetNbPlayers() * 2);
  for (auto p = Player{0}; p < acpc_game_->GetNbPlayers(); p++) {
    if (p != Player{0}) absl::StrAppend(&money, " ");
    absl::StrAppend(&money, acpc_state_.Money(p));
  }
  std::string sequences;
  sequences.reserve(acpc_state_.GetRound() * 2);
  for (auto r = 0; r <= acpc_state_.GetRound(); r++) {
    if (r != 0) absl::StrAppend(&sequences, "|");
    absl::StrAppend(&sequences, acpc_state_.BettingSequence(r));
  }

  return absl::StrFormat(
      "[Round %i][Player: %i][Pot: %i][Money: %s][Private: %s][Public: "
      "%s][Sequences: %s]",
      acpc_state_.GetRound(), CurrentPlayer(), pot, money,
      HoleCards(player).ToString(), BoardCards().ToString(), sequences);
}

std::string UniversalPokerState::ObservationString(Player player) const {
  SPIEL_CHECK_GE(player, 0);
  SPIEL_CHECK_LT(player, acpc_game_->GetNbPlayers());
  std::string result;

  const uint32_t pot = acpc_state_.MaxSpend() *
                       (acpc_game_->GetNbPlayers() - acpc_state_.NumFolded());
  absl::StrAppend(&result, "[Round ", acpc_state_.GetRound(),
                  "][Player: ", CurrentPlayer(), "][Pot: ", pot, "][Money:");
  for (auto p = Player{0}; p < acpc_game_->GetNbPlayers(); p++) {
    absl::StrAppend(&result, " ", acpc_state_.Money(p));
  }
  absl::StrAppend(&result, "]");
  // Add the player's private cards
  if (player != kChancePlayerId) {
    absl::StrAppend(&result, "[Private: ", HoleCards(player).ToString(), "]");
  }
  // Adding the contribution of each players to the pot
  absl::StrAppend(&result, "[PlayerContribution:");
  for (auto p = Player{0}; p < num_players_; p++) {
    absl::StrAppend(&result, " ", acpc_state_.CurrentSpent(p));
  }
  absl::StrAppend(&result, "]");

  return result;
}

std::unique_ptr<State> UniversalPokerState::Clone() const {
  return std::make_unique<UniversalPokerState>(*this);
}


int GetHoleCardsReachIndex(int card_a, int card_b,
                           int num_suits, int num_ranks) {
  // CardSet uses kSuitChars of "cdhs", but we need the inverse i.e. "shdc"
  // according to https://github.com/Sandholm-Lab/LibratusEndgames
  const int a_suit = num_suits - 1 - suitOfCard(card_a);
  const int b_suit = num_suits - 1 - suitOfCard(card_b);
  const int a_rank = rankOfCard(card_a);
  const int b_rank = rankOfCard(card_b);
  // Order by rank, then order by suit.
  const int lesser_card = a_rank < b_rank
                              || (a_rank == b_rank && a_suit < b_suit)
                          ? card_a : card_b;
  // We use ints, so this is ok.
  const int higher_card = card_a + card_b - lesser_card;

  const int lesser_suit = num_suits - 1 - suitOfCard(lesser_card);
  const int higher_suit = num_suits - 1 - suitOfCard(higher_card);
  const int lesser_rank = rankOfCard(lesser_card);
  const int higher_rank = rankOfCard(higher_card);

  // There is an ordering on the cards, which indexes an upper triangular matrix
  // like so (example for num_cards_in_deck=4)
  //
  //       j ->
  //     0 1 2 3
  //   0 # 0 1 2
  // i 1   # 3 4
  // | 2     # 5
  // v 3       #
  //
  const int i = lesser_rank * num_suits + lesser_suit;
  const int j = higher_rank * num_suits + higher_suit;
  const int n = num_suits * num_ranks;
  // Compute index k in the triangle.
  return i * (2*n - i - 3) / 2 + j - 1;
}

// Normally distribution of cards happens in a tree, one card at a time to each
// player. We flatten this distribution and omit repetitions.
// The yield function is called for each unique tuples of cards the players can
// receive.
void DistributeHands(const logic::CardSet& full_deck,
                     uint8_t num_players,
                     uint8_t num_hole_cards,
                     std::function<void(/*per_player_hole_cards=*/
                            std::vector<std::vector<uint8_t>>)> yield) {
  // Taken and modified from CardSet::SampleCards()
  int nbCards = num_hole_cards * num_players;

  uint64_t p = 0;
  for (int i = 0; i < nbCards; ++i) {
    p += (1 << i);
  }
  // Enumerates all the uint64_t integers that with nbCards 1-bits.
  // The final n is ignored. It is fine as long as the rank < 16 (a property
  // satisfied by CardSet, as ranks >= 16 are not representable).
  int n_choose_k = 0;
  for (uint64_t n = logic::bit_twiddle_permute(p); n > p;
       p = n, n = logic::bit_twiddle_permute(p)) {
    // Checks whether the CardSet represented by p is inside the CardSet.
    uint64_t combo = p & full_deck.cs.cards;
    if (__builtin_popcountl(combo) == nbCards) {
      // Generate all partitions of size num_hole_cards:
      logic::CardSet c;
      c.cs.cards = combo;
      std::vector<uint8_t> x = c.ToCardArray();

      yield({{x[0], x[1]}, {x[2], x[3]}});
      yield({{x[0], x[2]}, {x[1], x[3]}});
      yield({{x[0], x[3]}, {x[1], x[2]}});
      yield({{x[2], x[3]}, {x[0], x[1]}});
      yield({{x[1], x[3]}, {x[0], x[2]}});
      yield({{x[1], x[2]}, {x[0], x[3]}});
      ++n_choose_k;
    }
  }
  // 52 choose 4
  SPIEL_CHECK_EQ(n_choose_k, 270725);
}

std::vector <int> UniversalPokerState::GetEncodingBase() const {
  const int num_hole_cards = acpc_game_->GetNbHoleCardsRequired();
  SPIEL_CHECK_EQ(num_hole_cards, 2);  // Only this case is implemented.
  const int num_distribute_cards = num_hole_cards * num_players_;
  const int full_deck_cards = acpc_game_->NumSuitsDeck()
                            * acpc_game_->NumRanksDeck();
    return std::vector <int>(num_distribute_cards, full_deck_cards);
}

// Distribute the hole cards to each player in one large chance node.
// Modify the chance probs to be a well-formed public belief state.
std::vector<std::pair<Action, double>>
UniversalPokerState::DistributeHandCardsInSubgame() const {
  const int num_hole_cards = acpc_game_->GetNbHoleCardsRequired();
  // Only this case is supported. Generalizing the code to other pokers
  // should not be too difficult.
  SPIEL_CHECK_EQ(num_hole_cards, 2);
  SPIEL_CHECK_EQ(num_players_, 2);

  const logic::CardSet full_deck(acpc_game_->NumSuitsDeck(),
                                 acpc_game_->NumRanksDeck());

  int possible_hands = kSubgameUniqueHands;  // 52*51/2
  const int possible_hand_pairs = 270725 * 6;  // (52 choose 4) * choose_hands
  const double hole_cards_chance_prob = 1. / possible_hand_pairs;

  const int reach_offset = possible_hands;
  SPIEL_DCHECK_EQ(reach_offset*num_players_, handReaches_.size());

  std::vector<std::pair<Action, double>> outcomes;
  outcomes.reserve(possible_hand_pairs);
  double normalizer = 0.;  // We need to normalize the probs.
  const std::vector <int> encoding_bases = GetEncodingBase();
  const auto add_outcome = [&](const std::vector<std::vector<uint8_t>>& cards) {
    // Encode OpenSpiel action.
    // logic::CardSet uses 64 bits for its representation, the same size as
    // open_spiel::Action. This means that we cannot easily encode distribution
    // of the 4 cards along with their partition assignment to each player:
    // as the name suggests, it's used for set representations, not for list
    // representation. This is unfortunate, so instead we compute specific
    // action numbers via multiplication of RankActionMixedBase.
    SPIEL_CHECK_EQ(cards.size(), num_players_);
    SPIEL_CHECK_EQ(cards[0].size(), num_hole_cards);
    std::vector<int> flatten_hole_cards;
    flatten_hole_cards.reserve(num_players_ * num_hole_cards);
    for (int i = 0; i < num_players_; ++i) {
      for (int j = 0; j < num_hole_cards; ++j) {
        flatten_hole_cards.push_back(cards[i][j]);
      }
    }
    Action encoded = RankActionMixedBase(encoding_bases, flatten_hole_cards);

    // Compute outcome probability.
    double p = hole_cards_chance_prob;
    for (int pl = 0; pl < num_players_; ++pl) {
      const int hole_idx = GetHoleCardsReachIndex(cards[pl][0], cards[pl][1],
                                                  acpc_game_->NumSuitsDeck(),
                                                  acpc_game_->NumRanksDeck());
      const double player_reach = handReaches_[pl*reach_offset + hole_idx];
      p *= player_reach;
    }

    // We generate all hands, however not all them are necessarily feasible:
    // some hands are prohibited if there are cards on the board. If we used
    // those hands, the board cards could not then appear on the board.
    for (int card : flatten_hole_cards) {
      if (!deck_.ContainsCards(card)) {
        p *= 0;
        break;
      }
    }

    outcomes.push_back({encoded, p});
    normalizer += p;
  };
  DistributeHands(full_deck, NumPlayers(), num_hole_cards, add_outcome);

  SPIEL_CHECK_GT(normalizer, 0.);
  for (auto&[action, p] : outcomes) p /= normalizer;
  SPIEL_CHECK_EQ(outcomes.size(), possible_hand_pairs);
  return outcomes;
}

bool UniversalPokerState::IsDistributingSingleCard() const {
  return !IsSubgame() || MoveNumber() > 0;
}

void UniversalPokerState::AddHoleCard(uint8_t card) {
  Player p = hole_cards_dealt_ / acpc_game_->GetNbHoleCardsRequired();
  const int card_index =
      hole_cards_dealt_ % acpc_game_->GetNbHoleCardsRequired();
  acpc_state_.AddHoleCard(p, card_index, card);
  ++hole_cards_dealt_;
}

void UniversalPokerState::AddBoardCard(uint8_t card) {
  acpc_state_.AddBoardCard(board_cards_dealt_, card);
  ++board_cards_dealt_;
}

logic::CardSet UniversalPokerState::HoleCards(Player player) const {
  SPIEL_CHECK_LT(player, acpc_game_->GetNbPlayers());

  logic::CardSet hole_cards;
  const int num_hole_cards_req = acpc_game_->GetNbHoleCardsRequired();

  // All hole cards are dealt to each player, before moving to the next
  // player. We do it in this order to be consistent with the order in
  // AddHoldCard().
  //
  // So, suppose we have 5 hole cards dealt, 2 are required to deal to each
  // player, and 3 players:
  //   - player 0 has 2 hole cards
  //   - player 1 has 2 hole cards
  //   - player 2 has 1 hole card

  // There are three cases:
  // Let k = hole_cards_dealt_ / (num required)
  //   1. If player < k, then player has all of their hole cards
  //   2. If player == k, then player has hole cards up to but excluding
  //      hole_cards_dealt_ % num_hole_cards_req
  //   3. If player > k, then player has none of their hole cards
  const int k = hole_cards_dealt_ / num_hole_cards_req;
  if (player < k) {
    for (int i = 0; i < num_hole_cards_req; ++i) {
      hole_cards.AddCard(acpc_state_.hole_cards(player, i));
    }
  } else if (player == k) {
    for (int i = 0; i < hole_cards_dealt_ % num_hole_cards_req; ++i) {
      hole_cards.AddCard(acpc_state_.hole_cards(player, i));
    }
  } else {
    // Player has no hole cards yet.
  }
  return hole_cards;
}

logic::CardSet UniversalPokerState::BoardCards() const {
  logic::CardSet board_cards;
  const int num_board_cards =
      std::min(board_cards_dealt_,
               static_cast<int>(acpc_game_->GetTotalNbBoardCards()));
  for (int i = 0; i < num_board_cards; ++i) {
    board_cards.AddCard(acpc_state_.board_cards(i));
  }
  return board_cards;
}

std::vector<std::pair<Action, double>> UniversalPokerState::ChanceOutcomes()
    const {
  SPIEL_CHECK_TRUE(IsChanceNode());

  // Two cases:
  //   - Normal case: we are distributing a single card.
  //   - Subgame case: we are distributing all the hole cards to every player.
  if (IsDistributingSingleCard()) {
    std::vector<Action> available_cards = LegalActions();
    const int num_cards = available_cards.size();
    const double p = 1.0 / num_cards;

    // We need to convert std::vector<uint8_t> into std::vector<Action>.
    std::vector<std::pair<Action, double>> outcomes;
    outcomes.reserve(num_cards);
    for (const auto &card : available_cards) {
      outcomes.push_back({Action{card}, p});
    }
    return outcomes;
  } else {
    return DistributeHandCardsInSubgame();
  }
}

std::vector<Action> UniversalPokerState::LegalActions() const {
  if (IsChanceNode()) {
    if (IsDistributingSingleCard()) {
      const logic::CardSet full_deck(acpc_game_->NumSuitsDeck(),
                                     acpc_game_->NumRanksDeck());
      const std::vector<uint8_t> all_cards = full_deck.ToCardArray();
      std::vector<Action> actions;
      actions.reserve(deck_.NumCards());
      for (uint32_t i = 0; i < full_deck.NumCards(); i++) {
        if (deck_.ContainsCards(all_cards[i])) actions.push_back(i);
      }
      return actions;
    } else {
      // Strip away probability outcomes.
      std::vector<std::pair<Action, double>> outcomes =
          DistributeHandCardsInSubgame();
      std::vector <Action> actions;
      actions.reserve(outcomes.size());
      for (auto&[action, p] : outcomes) actions.push_back(action);
      return actions;
    }
  }

  std::vector<Action> legal_actions;

  if (betting_abstraction_ != BettingAbstraction::kFULLGAME) {
    if (ACTION_FOLD & possibleActions_) legal_actions.push_back(kFold);
    if (ACTION_CHECK_CALL & possibleActions_) legal_actions.push_back(kCall);
    if (ACTION_BET & possibleActions_) legal_actions.push_back(kBet);
    if (ACTION_ALL_IN & possibleActions_) legal_actions.push_back(kAllIn);

    // For legacy reasons, kHalfPot is the biggest action (in terms of the
    // action representation).
    // Note that FCHPA only tells the players about HalfPot + FCPA, but it will
    // accept most of the other ones.
    if (ACTION_BET & possibleActions_ && betting_abstraction_ == kFCHPA) {
      legal_actions.push_back(kHalfPot);
    }

    return legal_actions;
  } else {
    if (acpc_state_.IsFinished()) {
      return legal_actions;
    }
    if (acpc_state_.IsValidAction(
            acpc_cpp::ACPCState::ACPCActionType::ACPC_FOLD, 0)) {
      legal_actions.push_back(kFold);
    }
    if (acpc_state_.IsValidAction(
            acpc_cpp::ACPCState::ACPCActionType::ACPC_CALL, 0)) {
      legal_actions.push_back(kCall);
    }
    int32_t min_bet_size = 0;
    int32_t max_bet_size = 0;
    if (RaiseIsValid(&min_bet_size, &max_bet_size)) {
      const int original_size = legal_actions.size();
      legal_actions.resize(original_size + max_bet_size - min_bet_size + 1);
      std::iota(legal_actions.begin() + original_size, legal_actions.end(),
                min_bet_size);
    }
  }
  return legal_actions;
}

int UniversalPokerState::PotSize(double multiple) const {
  const project_acpc_server::State &state = acpc_state_.raw_state();
  const project_acpc_server::Game &game = acpc_state_.game()->Game();
  const int pot_size = absl::c_accumulate(
      absl::Span<const int32_t>(state.spent, game.numPlayers), 0);
  const int amount_to_call =
      state.maxSpent -
      state.spent[project_acpc_server::currentPlayer(&game, &state)];
  const int pot_after_call = amount_to_call + pot_size;
  return std::round(state.maxSpent + multiple * pot_after_call);
}

int UniversalPokerState::AllInSize() const {
  int32_t unused_min_bet_size;
  int32_t all_in_size;
  acpc_state_.RaiseIsValid(&unused_min_bet_size, &all_in_size);
  return all_in_size;
}

bool UniversalPokerState::RaiseIsValid(int32_t *min_raise_to,
                                       int32_t *max_raise_to) const {
  // ACPC enforces the structural constraints: the maximum number of raises per
  // round, the size of its action buffer, and that somebody is left to call.
  // Its minimum raise-to is also the floor that ACPCState::DoAction() enforces,
  // so the bounds computed below must never be more permissive than ACPC's.
  int32_t acpc_min_raise_to = 0;
  int32_t acpc_max_raise_to = 0;
  if (!acpc_state_.RaiseIsValid(&acpc_min_raise_to, &acpc_max_raise_to)) {
    return false;
  }
  if (acpc_game_->IsLimitGame()) {
    *min_raise_to = acpc_min_raise_to;
    *max_raise_to = acpc_max_raise_to;
    return true;
  }

  // ACPC tracks the minimum raise-to as an absolute amount that only moves when
  // a raise exceeds it. After a short all-in (a raise by less than the last
  // full raise) that threshold ends up below "current bet + last full raise",
  // and ACPC also lets a player who already acted raise again. Both are wrong
  // under standard no-limit rules (Poker TDA rules 44 and 45), so the betting
  // of the current round is replayed here with the following semantics, which
  // match PokerKit:
  //  * The minimum raise is the largest bet or raise of the round, measured as
  //    an increase over the previous bet, and at least the big blind.
  //  * A raise by at least the last full raise is itself a full raise and
  //    re-opens the betting to everyone. A smaller (all-in) raise does not
  //    re-open the betting to a player who has already acted since the last
  //    full raise, unless the short all-ins since then add up to a full raise.
  //  * A player facing an increase smaller than the last full raise may not
  //    raise.
  const project_acpc_server::Game &game = acpc_game_->Game();
  const project_acpc_server::State &state = acpc_state_.raw_state();
  const int round = state.round;
  const int player = acpc_state_.CurrentPlayer();

  int32_t max_blind = 0;
  for (int p = 0; p < game.numPlayers; ++p) {
    max_blind = std::max(max_blind, game.blind[p]);
  }
  // The minimum opening bet is the big blind, or one chip without blinds (as
  // in ACPC).
  const int32_t min_bet = std::max<int32_t>(1, max_blind);

  // The bet everybody had to match when this round started: the last raise of
  // an earlier round, or else the largest blind.
  int32_t max_spent = max_blind;
  for (int r = 0; r < round; ++r) {
    for (int i = 0; i < state.numActions[r]; ++i) {
      if (state.action[r][i].type == project_acpc_server::a_raise) {
        max_spent = state.action[r][i].size;
      }
    }
  }

  int32_t last_full_raise = 0;
  int32_t short_all_in_total = 0;
  std::array<bool, MAX_PLAYERS> acted{};
  for (int i = 0; i < state.numActions[round]; ++i) {
    const project_acpc_server::Action &action = state.action[round][i];
    const int actor = state.actingPlayer[round][i];
    if (action.type == project_acpc_server::a_raise) {
      const int32_t increment = action.size - max_spent;
      if (increment >= last_full_raise) {
        // A full bet or raise: everybody gets to act again.
        acted.fill(false);
        last_full_raise = increment;
      }
      if (action.size >= game.stack[actor]) {
        short_all_in_total += increment;
        if (short_all_in_total >= last_full_raise) short_all_in_total = 0;
      } else {
        short_all_in_total = 0;
      }
      max_spent = action.size;
    }
    acted[actor] = true;
  }
  SPIEL_DCHECK_EQ(max_spent, state.maxSpent);

  const int32_t to_call = state.maxSpent - state.spent[player];
  if (last_full_raise > 0 && to_call < last_full_raise) return false;
  if (acted[player] && short_all_in_total > 0) return false;

  *min_raise_to = state.maxSpent + std::max(last_full_raise, min_bet);
  *max_raise_to = game.stack[player];
  if (*min_raise_to > *max_raise_to) {
    // The player cannot afford a full raise: the only raise is the all-in, and
    // only if that still increases the bet.
    if (*max_raise_to <= state.maxSpent) return false;
    *min_raise_to = *max_raise_to;
  }
  SPIEL_DCHECK_GE(*min_raise_to, acpc_min_raise_to);
  SPIEL_DCHECK_LE(*max_raise_to, acpc_max_raise_to);
  return true;
}

uint8_t UniversalPokerState::ChanceOutcomeToCard(Action outcome) const {
  return logic::CardSet(acpc_game_->NumSuitsDeck(), acpc_game_->NumRanksDeck())
      .ToCardArray()[outcome];
}

// We first deal the cards to each player, dealing all the cards to the first
// player first, then the second player, until all players have their private
// cards.
void UniversalPokerState::DoApplyAction(Action action_id) {
  if (IsChanceNode()) {
    if (IsDistributingSingleCard()) {
      // In chance nodes, the action_id is an index into the full deck.
      uint8_t card = ChanceOutcomeToCard(action_id);
      deck_.RemoveCard(card);
      actionSequence_ += 'd';
      actionSequenceSizings_.push_back(0);

      // Check where to add this card
      if (hole_cards_dealt_ <
          acpc_game_->GetNbPlayers() * acpc_game_->GetNbHoleCardsRequired()) {
        AddHoleCard(card);
        _CalculateActionsAndNodeType();
        return;
      }

      if (board_cards_dealt_ <
          acpc_game_->GetNbBoardCardsRequired(acpc_state_.GetRound())) {
        AddBoardCard(card);
        _CalculateActionsAndNodeType();
        return;
      }
    } else {
      // We are creating the subgame: therefore we distribute the hole cards
      // to each player.
      SPIEL_CHECK_TRUE(IsSubgame());
      std::vector<int> base = GetEncodingBase();
      std::vector<int> cards = UnrankActionMixedBase(action_id, base);
      int num_hole_cards = acpc_game_->GetNbHoleCardsRequired();
      int num_cards_before_dist = deck_.NumCards();
      for (int pl = 0; pl < num_players_; ++pl) {
        for (int i = 0; i < num_hole_cards; ++i) {
          int card = cards.at(pl*num_hole_cards + i);
          SPIEL_CHECK_GE(rankOfCard(card), 0);
          SPIEL_CHECK_LT(rankOfCard(card), MAX_RANKS);
          SPIEL_CHECK_GE(suitOfCard(card), 0);
          SPIEL_CHECK_LT(suitOfCard(card), MAX_SUITS);
          SPIEL_CHECK_TRUE(deck_.ContainsCards(card));

          acpc_state_.AddHoleCard(pl, i, card);
          deck_.RemoveCard(card);
          SPIEL_CHECK_FALSE(deck_.ContainsCards(card));
          ++hole_cards_dealt_;
        }
      }
      SPIEL_CHECK_EQ(deck_.NumCards(), num_cards_before_dist - cards.size());
      _CalculateActionsAndNodeType();
    }
  } else {
    int action_int = static_cast<int>(action_id);
    if (action_int == kFold) {
      ApplyChoiceAction(ACTION_FOLD, 0);
      return;
    }
    if (action_int == kCall) {
      ApplyChoiceAction(ACTION_CHECK_CALL, 0);
      return;
    }
    if (betting_abstraction_ == BettingAbstraction::kFC) {
      SpielFatalError(absl::StrCat(
          "Tried to apply action that was not fold or call. Action: ",
          State::ActionToString(action_id)));
    }
    if (betting_abstraction_ != BettingAbstraction::kFULLGAME) {
      if (action_int == kHalfPot) {
        ApplyChoiceAction(ACTION_BET, PotSize(0.5));
        return;
      }
      if (action_int == kBet && acpc_game_->IsLimitGame()) {
        // In a limit game, the bet size is fixed, so the ACPC code expects size
        // to be 0.
        ApplyChoiceAction(ACTION_BET, /*size=*/0);
        return;
      }
      if (action_int == kBet && !acpc_game_->IsLimitGame()) {
        ApplyChoiceAction(ACTION_BET, PotSize());
        return;
      }
      if (action_int == kAllIn) {
        ApplyChoiceAction(ACTION_ALL_IN, AllInSize());
        return;
      }
      // FCHPA allows for arbitrary bets.
      if (betting_abstraction_ == BettingAbstraction::kFCHPA) {
        SPIEL_CHECK_LE(action_int, acpc_game_->Game().stack[0]);
        ApplyChoiceAction(ACTION_BET, action_int);
        return;
      }
    }
    if (betting_abstraction_ != BettingAbstraction::kFULLGAME) {
      SpielFatalError(absl::StrCat(
          "Tried to apply action that was not allowed by the betting "
          "abstraction. Action: ",
          State::ActionToString(action_id),
          ", abstraction: ", betting_abstraction_));
    }
    if (action_int >= static_cast<int>(kBet) &&
        action_int <= NumDistinctActions()) {
      ApplyChoiceAction(ACTION_BET, action_int);
      return;
    }
    SpielFatalError(absl::StrFormat("Action not recognized: %i", action_id));
  }
}

double UniversalPokerState::GetTotalReward(Player player) const {
  SPIEL_CHECK_GE(player, 0);
  SPIEL_CHECK_LT(player, acpc_game_->GetNbPlayers());
  return acpc_state_.ValueOfState(player);
}

std::unique_ptr<StateStruct> UniversalPokerState::ToStruct() const {
  std::mt19937 rng;
  auto rv = std::make_unique<UniversalPokerStateStruct>();
  rv->acpc_state = acpc_state_.ToString();
  rv->current_player = CurrentPlayer();
  for (int blind : acpc_game_->blinds()) {
    rv->blinds.push_back(blind);
  }
  std::string betting_history;
  for (int r = 0; r <= acpc_state_.GetRound(); ++r) {
    if (r > 0) absl::StrAppend(&betting_history, "/");
    absl::StrAppend(&betting_history, acpc_state_.BettingSequence(r));
  }
  rv->betting_history = betting_history;
  for (Player p = 0; p < num_players_; ++p) {
    rv->player_contributions.push_back(acpc_state_.CurrentSpent(p));
  }
  rv->pot_size = acpc_state_.TotalSpent();
  for (Player p = 0; p < num_players_; ++p) {
    rv->starting_stacks.push_back(acpc_game_->StackSize(p));
  }
  logic::CardSet board_cards_set = BoardCards();
  rv->board_cards = board_cards_set.ToString();
  for (Player p = 0; p < num_players_; ++p) {
    logic::CardSet hole_cards_set = HoleCards(p);
    rv->player_hands.push_back(hole_cards_set.ToString());
    logic::CardSet combined_cards = hole_cards_set;
    for (uint8_t card : board_cards_set.ToCardArray()) {
      combined_cards.AddCard(card);
    }
    logic::CardSet best_five_cards = combined_cards.GetBest5Cards();
    rv->best_hand_rank_types.push_back(
        logic::HandRankToString(best_five_cards.GetHandRank()));
    rv->best_five_card_hands.push_back(best_five_cards.ToString());
  }

  if (calc_odds_num_sims_ > 0) {
    // We use a default-constructed mt19937 here for determinism in tests.
    std::mt19937 rng;
    rv->odds = CalculateOdds(calc_odds_num_sims_, rng);
  }
  return rv;
}

std::unique_ptr<State> UniversalPokerState::ResampleFromInfostate(
    int player_id, std::function<double()> rng) const {
  std::unique_ptr<HistoryDistribution> potential_histories =
      GetHistoriesConsistentWithInfostate(player_id);
  const int index = SamplerFromRng(rng)(potential_histories->second);
  return std::move(potential_histories->first[index]);
}

std::unique_ptr<HistoryDistribution>
UniversalPokerState::GetHistoriesConsistentWithInfostate(int player_id) const {
  if (acpc_game_->GetNbPlayers() != 2) return {};

  const int num_hole_cards = acpc_game_->GetNbHoleCardsRequired();
  logic::CardSet is_cards;
  logic::CardSet our_cards = HoleCards(player_id);
  for (uint8_t card : our_cards.ToCardArray()) is_cards.AddCard(card);
  for (uint8_t card : BoardCards().ToCardArray()) is_cards.AddCard(card);
  logic::CardSet fresh_deck(/*num_suits=*/acpc_game_->NumSuitsDeck(),
                            /*num_ranks=*/acpc_game_->NumRanksDeck());
  for (uint8_t card : is_cards.ToCardArray()) fresh_deck.RemoveCard(card);
  auto dist = std::make_unique<HistoryDistribution>();

  const std::vector<uint8_t> deck_cards = fresh_deck.ToCardArray();
  const int deck_size = deck_cards.size();

  std::vector<int> indices(num_hole_cards);
  for (int i = 0; i < num_hole_cards; ++i) indices[i] = i;

  while (true) {
    std::vector<uint8_t> opp_hand;
    opp_hand.reserve(num_hole_cards);
    for (int idx : indices) opp_hand.push_back(deck_cards[idx]);

    std::unique_ptr<State> root = game_->NewInitialState();
    if (player_id == 0) {
      for (uint8_t card : our_cards.ToCardArray()) root->ApplyAction(card);
      for (uint8_t card : opp_hand) root->ApplyAction(card);
    } else if (player_id == 1) {
      for (uint8_t card : opp_hand) root->ApplyAction(card);
      for (uint8_t card : our_cards.ToCardArray()) root->ApplyAction(card);
    }
    const int total_hole_cards = acpc_game_->GetNbPlayers() * num_hole_cards;
    for (int i = total_hole_cards; i < History().size(); ++i) {
      root->ApplyAction(History()[i]);
    }
    dist->first.push_back(std::move(root));

    int i = num_hole_cards - 1;
    while (i >= 0 && indices[i] == deck_size - num_hole_cards + i) --i;
    if (i < 0) break;
    ++indices[i];
    for (int j = i + 1; j < num_hole_cards; ++j) {
      indices[j] = indices[j - 1] + 1;
    }
  }

  const double divisor = 1. / static_cast<double>(dist->first.size());
  dist->second.assign(dist->first.size(), divisor);
  return dist;
}

std::vector<double> UniversalPokerState::CalculateOdds(
    int num_simulations, std::mt19937& rng) const {
  std::vector<double> win_percentages(NumPlayers(), 0.0);
  std::vector<double> draw_percentages(NumPlayers(), 0.0);
  std::vector<Player> active_players;
  for (Player p = 0; p < NumPlayers(); ++p) {
    if (acpc_state_.raw_state().playerFolded[p] == 0) {
      active_players.push_back(p);
    }
  }

  if (active_players.size() == 1) {
    win_percentages[active_players[0]] = 1.0;
  } else if (active_players.size() > 1) {
    std::vector<int> num_hole_cards_to_deal(NumPlayers());
    std::vector<logic::CardSet> hole_cards(NumPlayers());
    int num_board_cards_to_deal =
        acpc_game_->GetTotalNbBoardCards() - board_cards_dealt_;
    logic::CardSet board = BoardCards();
    logic::CardSet known_cards = board;
    for (Player p : active_players) {
      hole_cards[p] = HoleCards(p);
      for (uint8_t card : hole_cards[p].ToCardArray()) {
        known_cards.AddCard(card);
      }
      num_hole_cards_to_deal[p] =
          acpc_game_->GetNbHoleCardsRequired() - hole_cards[p].NumCards();
    }

    std::vector<double> win_counts(NumPlayers(), 0.0);
    std::vector<double> draw_counts(NumPlayers(), 0.0);

    for (int sim = 0; sim < num_simulations; ++sim) {
      // Fresh deck.
      logic::CardSet deck_to_sample(acpc_game_->NumSuitsDeck(),
                                    acpc_game_->NumRanksDeck());
      // Remove known cards from the deck.
      for (uint8_t card : known_cards.ToCardArray()) {
        deck_to_sample.RemoveCard(card);
      }
      std::vector<uint8_t> deck_cards = deck_to_sample.ToCardArray();
      std::shuffle(deck_cards.begin(), deck_cards.end(), rng);
      // Deal hole cards if needed.
      std::vector<logic::CardSet> sim_hole_cards = hole_cards;
      int deck_idx = 0;
      for (Player p : active_players) {
        for (int i = 0; i < num_hole_cards_to_deal[p]; ++i) {
          sim_hole_cards[p].AddCard(deck_cards[deck_idx++]);
          // The only time we should be simulating hole cards is before the
          // initial deal has completed. Therefore, the board should be empty.
          SPIEL_CHECK_EQ(board.NumCards(), 0);
        }
      }

      logic::CardSet dealt_board_cards = board;
      for (int i = 0; i < num_board_cards_to_deal; ++i) {
        dealt_board_cards.AddCard(deck_cards[deck_idx++]);
      }

      std::vector<int> ranks;
      ranks.reserve(active_players.size());
      int max_rank = -1;
      for (Player p : active_players) {
        logic::CardSet hand_plus_board = sim_hole_cards[p];
        for (uint8_t card : dealt_board_cards.ToCardArray())
          hand_plus_board.AddCard(card);
        int rank = hand_plus_board.RankCards();
        ranks.push_back(rank);
        if (rank > max_rank) {
          max_rank = rank;
        }
      }

      std::vector<Player> winners;
      for (int i = 0; i < active_players.size(); ++i) {
        if (ranks[i] == max_rank) {
          winners.push_back(active_players[i]);
        }
      }

      if (winners.size() == 1) {
        win_counts[winners[0]] += 1.0;
      } else {
        for (Player p : winners) {
          draw_counts[p] += 1.0;
        }
      }
    }

    for (Player p : active_players) {
      win_percentages[p] = win_counts[p] / num_simulations;
      draw_percentages[p] = draw_counts[p] / num_simulations;
    }
  }

  std::vector<double> result(2 * NumPlayers());
  for (Player p = 0; p < NumPlayers(); ++p) {
    result[2*p] = win_percentages[p];
    result[2*p+1] = draw_percentages[p];
  }
  return result;
}

/**
 * Universal Poker Game Constructor
 * @param params
 */
UniversalPokerGame::UniversalPokerGame(const GameParameters &params)
    : Game(kGameType, params),
      gameDesc_(parseParameters(params)),
      acpc_game_(gameDesc_),
      potSize_(ParameterValue<int>("potSize")),
      boardCards_(ParameterValue<std::string>("boardCards")),
      handReaches_(ParameterValue<std::string>("handReaches")),
      calc_odds_num_sims_(ParameterValue<int>("calcOddsNumSims", 0)) {
  std::string betting_abstraction =
      ParameterValue<std::string>("bettingAbstraction");
  if (betting_abstraction == "fc") {
    betting_abstraction_ = BettingAbstraction::kFC;
  } else if (betting_abstraction == "fcpa") {
    betting_abstraction_ = BettingAbstraction::kFCPA;
  } else if (betting_abstraction == "fchpa") {
    betting_abstraction_ = BettingAbstraction::kFCHPA;
  } else if (betting_abstraction == "fullgame") {
    betting_abstraction_ = BettingAbstraction::kFULLGAME;
  } else {
    SpielFatalError(absl::StrFormat("bettingAbstraction: %s not supported.",
                                    betting_abstraction));
  }
  max_game_length_ = MaxGameLength();
  SPIEL_CHECK_TRUE(max_game_length_.has_value());
}

std::unique_ptr<State> UniversalPokerGame::NewInitialState() const {
  return std::make_unique<UniversalPokerState>(shared_from_this());
}

std::vector<int> UniversalPokerGame::InformationStateTensorShape() const {
  // Layout:
  //   my player number: num_players bits
  //   my cards: Initial deck size bits (1 means you have the card), i.e.
  //             MaxChanceOutcomes() = NumSuits * NumRanks
  //   public cards: Same as above, but for the public cards.
  //   action sequence: (max game length)*2 bits (fold/raise/call/all-in)
  //   action sequence sizings: (max game length) integers with value >= 0,
  //                             0 when corresponding to 'deal' or 'check'.
  const int num_players = acpc_game_.GetNbPlayers();
  const int gameLength = MaxGameLength();
  const int total_num_cards = MaxChanceOutcomes();

  return {num_players + 2 * total_num_cards + (2 + 1) * gameLength};
}

std::vector<int> UniversalPokerGame::ObservationTensorShape() const {
  // One-hot encoding for player number (who is to play).
  // 2 slots of cards (total_cards_ bits each): private card, public card
  // Followed by the contribution of each player to the pot
  const int num_players = acpc_game_.GetNbPlayers();
  const int total_num_cards = MaxChanceOutcomes();
  return {2 * (num_players + total_num_cards)};
}

double UniversalPokerGame::MaxCommitment() const {
  const auto &acpc_game = acpc_game_.Game();
  if (!acpc_game_.IsLimitGame()) {
    // In nolimit games a player can shove all-in at any point in any betting
    // round. Therefore the global max commitment is simply the deepest stack at
    // the table.
    // (Technically we could bound this to the max *meaningful* commitment by
    // also looking at the second largest stack, but by convention the deepest
    // stack is allowed to bet more than this amount as a valid action. So for
    // sake of simplicity we allow this larger amount as a valid commitment.)
    double deepest_stack = 0;
    for (int i = 0; i < acpc_game_.GetNbPlayers(); ++i) {
      deepest_stack = std::max<double>(deepest_stack, acpc_game_.StackSize(i));
    }
    return deepest_stack;
  }

  // Otherwise we're in a limit game - meaning StackSize is meaningless (as ACPC
  // leaves them as an INT32 MAX_INT).

  // Therefore: here the most a player could put into the pot is the raise
  // amounts on each round times the maximum number of raises, plus the original
  // chips they put in to play, which has the big blind as an upper bound.
  double limit_max_commit = big_blind();
  for (int i = 0; i < acpc_game_.NumRounds(); ++i) {
    limit_max_commit += acpc_game.maxRaises[i] * acpc_game.raiseSize[i];
  }
  return limit_max_commit;
}

double UniversalPokerGame::MaxUtility() const {
  // In poker, the utility is defined as the money a player has at the end of
  // the game minus then money the player had before starting the game.

  if (!acpc_game_.IsLimitGame()) {
    // In no-limit games, because poker is zero-sum and therefore this money can
    // only come from other players, the theoretical global max utility at a
    // table can only be earned either of the two (or more) deepest stacks at
    // the table. This occurs when all players are all-in simultaneously (with
    // the possible exception of the deepest stack if it is a 'singular' deepest
    // stack; in which case it simply has to match the all-in amount of all
    // other players). This means we can compute the theoretical maximum global
    // utility possible across all players by assuming we are playing as (one
    // of) the deepest-stacked player(s) and summing up the stacks of all other
    // players.
    uint32_t max_stack = 0;
    for (int i = 0; i < acpc_game_.GetNbPlayers(); ++i) {
      max_stack = std::max<uint32_t>(max_stack, acpc_game_.StackSize(i));
    }
    return static_cast<double>(acpc_game_.TotalMoney() - max_stack);
  }

  // In 'real' limit games the above bound would normally still apply, but ACPC
  // actually doesn't support stack sizes for limit games (it ignores the input
  // and appears to leave everything as an INT32 MAX_INTEGER). So here we can
  // instead simply look at the max commitment and number of players - e.g. what
  // the value would be assuming there are as many bets as possible and that
  // there were as many callers as possible for each bet.
  return MaxCommitment() * (acpc_game_.GetNbPlayers() - 1);
}

double UniversalPokerGame::MinUtility() const {
  // In poker, the utility is defined as the money a player has at the end of
  // the game minus the money the player had before starting the game. As such,
  // the most a player can lose in a hand is the max amount they can lose when
  // betting the maximum. (By convention this is not *necesarily* the actual
  // amount they bet in certain cases as it is allowed to bet more than the
  // maximum "meaningful" amount. E.g. any time a player goes all-in with a
  // stack that is larger than all other players' stacks.)

  if (!acpc_game_.IsLimitGame()) {
    // In no-limit games with more than one stack tied for deepest, the minimum
    // utility bound is is simply the negative of one of said deepest stacks.
    // But in situations where there is a singular deepest stack, this value is
    // instead the negative of of (one of) the *second-deepest* stacks at the
    // table - representing a situation where the deepest stack shoved, was
    // called by second-deepest stack, and lost (or vice versa).
    double max_stack = 0;
    // Note: should equal max_stack in case of a tie for deepest
    double second_max_stack = 0;
    for (int i = 0; i < acpc_game_.GetNbPlayers(); ++i) {
      double ith_stack = acpc_game_.StackSize(i);
      if (ith_stack > max_stack) {
        second_max_stack = max_stack;
        max_stack = ith_stack;
      } else {
        second_max_stack = std::max<double>(second_max_stack, ith_stack);
      }
    }
    return -1 * second_max_stack;
  }

  // On the other hand, ACPC game doesn't support stack sizes in limit games (it
  // leaves them all set to INT32 MAX_INTEGER). So all we can consider is the
  // maximum commitment.
  return -1 * MaxCommitment();
}

int UniversalPokerGame::MaxChanceOutcomes() const {
  return acpc_game_.NumSuitsDeck() * acpc_game_.NumRanksDeck();
}

int UniversalPokerGame::NumPlayers() const { return acpc_game_.GetNbPlayers(); }

int UniversalPokerGame::NumDistinctActions() const {
  if (betting_abstraction_ == BettingAbstraction::kFULLGAME) {
    // 0 -> fold, 1 -> check/call, N -> bet size
    return max_stack_size_ + 1;
  } else if (betting_abstraction_ == BettingAbstraction::kFCHPA) {
    return kNumActionsFCHPA;
  } else {
    return GetMaxBettingActions(acpc_game_);
  }
}

int UniversalPokerGame::MaxGameLength() const {
  // We cache this as this is very slow to calculate.
  if (max_game_length_) return *max_game_length_;

  // Make a good guess here because brute forcing the tree is far too slow
  // One Terminal Action
  int length = 1;

  // Deal Actions
  length += acpc_game_.GetTotalNbBoardCards() +
            acpc_game_.GetNbHoleCardsRequired() * acpc_game_.GetNbPlayers();

  // The longest game (with a single betting round, for simplicity) consists of:
  // n-1 players checking,
  // 1 player betting, n-2 players calling,
  // 1 player raising, n-2 players calling,
  // etc...,
  // 1 player raising, n-1 players calling

  // Check Actions
  length += (NumPlayers() * acpc_game_.NumRounds());

  // Bet/Raise/Call Actions
  double maxStack = 0;
  double maxBlind = 0;
  for (uint32_t p = 0; p < NumPlayers(); p++) {
    maxStack =
        acpc_game_.StackSize(p) > maxStack ? acpc_game_.StackSize(p) : maxStack;
    maxBlind =
        acpc_game_.BlindSize(p) > maxBlind ? acpc_game_.BlindSize(p) : maxBlind;
  }

  int max_num_raises = 0;
  if (betting_abstraction_ == BettingAbstraction::kFC) {
    // no raises
  } else if (betting_abstraction_ == BettingAbstraction::kFCPA) {
    double pot_size = maxBlind * NumPlayers();
    while (pot_size / NumPlayers() < maxStack) {
      max_num_raises++;
      pot_size += pot_size * NumPlayers();
    }
  } else if (betting_abstraction_ == BettingAbstraction::kFCHPA) {
    double pot_size = maxBlind * NumPlayers();
    while (pot_size / NumPlayers() < maxStack) {
      max_num_raises++;
      pot_size += NumPlayers() * pot_size/2;
    }
  } else if (betting_abstraction_ == BettingAbstraction::kFULLGAME) {
    max_num_raises = (maxStack + maxBlind - 1)/maxBlind;  // ceil divide
  } else {
    SpielFatalError("Unknown Betting Abstraction");
  }
  // each bet/raise is followed by n-2 calls, for a total of n-1 actions:
  length += max_num_raises * (NumPlayers() - 1);
  return length;
}

/**
 * Parses the Game Paramters and makes a gameDesc out of it
 * @param map
 * @return
 */
std::string UniversalPokerGame::parseParameters(const GameParameters &map) {
  std::string generated_gamedef = "GAMEDEF\n";

  absl::StrAppend(
      &generated_gamedef, ParameterValue<std::string>("betting"), "\n",
      "numPlayers = ", ParameterValue<int>("numPlayers"), "\n",
      "numRounds = ", ParameterValue<int>("numRounds"), "\n",
      "numsuits = ", ParameterValue<int>("numSuits"), "\n",
      "firstPlayer = ", ParameterValue<std::string>("firstPlayer"), "\n",
      "numRanks = ", ParameterValue<int>("numRanks"), "\n",
      "numHoleCards = ", ParameterValue<int>("numHoleCards"), "\n",
      "numBoardCards = ", ParameterValue<std::string>("numBoardCards"), "\n");

  std::string max_raises = ParameterValue<std::string>("maxRaises");
  if (!max_raises.empty()) {
    absl::StrAppend(&generated_gamedef, "maxRaises = ", max_raises, "\n");
  }

  if (ParameterValue<std::string>("betting") == "limit") {
    std::string raise_size = ParameterValue<std::string>("raiseSize");
    if (!raise_size.empty()) {
      absl::StrAppend(&generated_gamedef, "raiseSize = ", raise_size, "\n");
    }
  } else if (ParameterValue<std::string>("betting") == "nolimit") {
    std::string stack = ParameterValue<std::string>("stack");
    if (!stack.empty()) {
      absl::StrAppend(&generated_gamedef, "stack = ", stack, "\n");
    }
  } else {
    SpielFatalError(absl::StrCat("betting should be limit or nolimit, not ",
                                 ParameterValue<std::string>("betting")));
  }

  absl::StrAppend(&generated_gamedef,
                  "blind = ", ParameterValue<std::string>("blind"), "\n");
  absl::StrAppend(&generated_gamedef, "END GAMEDEF\n");

  std::vector<std::string> blinds =
      absl::StrSplit(ParameterValue<std::string>("blind"), ' ');
  big_blind_ = 0;
  for (const std::string &blind : blinds) {
    big_blind_ = std::max(big_blind_, std::stoi(blind));
  }
  // By requiring a blind/ante of at least a single chip, we're able to
  // structure the action space more intuitively in the kFULLGAME setting.
  // Specifically, action 0 -> fold, 1 -> call, and N -> raise to N chips.
  // While the ACPC server does not require it, in practice poker is always
  // played with a blind or ante, so this is a minor restriction.
  if (big_blind_ <= 0) {
    SpielFatalError("Must have a blind of at least one chip.");
  }
  std::vector<std::string> stacks =
      absl::StrSplit(ParameterValue<std::string>("stack"), ' ');
  max_stack_size_ = 0;
  for (const std::string &stack : stacks) {
    max_stack_size_ = std::max(max_stack_size_, std::stoi(stack));
  }
  return generated_gamedef;
}

const char *actions = "0df0c000p0000000a";

void UniversalPokerState::ApplyChoiceAction(StateActionType action_type,
                                            int size) {
  SPIEL_CHECK_GE(cur_player_, 0);  // No chance not terminal.
  const auto &up_game = static_cast<const UniversalPokerGame &>(*game_);

  // We redirect these actions to check/call, as they are semantically a
  // check/call action. For some reason, ACPC prefers it this way.
  if (size == up_game.MaxCommitment() * up_game.NumPlayers()) {
    action_type = StateActionType::ACTION_CHECK_CALL;
    size = 0;
  }

  // ACPC only checks its own (too permissive) minimum raise, so enforce the
  // re-opening rules here as well.
  if ((action_type == ACTION_BET || action_type == ACTION_ALL_IN) &&
      !acpc_game_->IsLimitGame()) {
    int32_t min_raise_to = 0;
    int32_t max_raise_to = 0;
    SPIEL_CHECK_TRUE_WSI(RaiseIsValid(&min_raise_to, &max_raise_to),
                         "The current player is not allowed to raise.", *game_,
                         *this);
    SPIEL_CHECK_TRUE_WSI(
        size >= min_raise_to && size <= max_raise_to,
        absl::StrCat("Raise to ", size, " is outside the legal range [",
                     min_raise_to, ", ", max_raise_to, "]."),
        *game_, *this);
  }

  actionSequence_ += (char)actions[action_type];

  // Note: call actions all have size '0', which means that the
  // actionSequenceSizing value will be identical regardless of what size stack
  // the caller has in all-in situations.
  actionSequenceSizings_.push_back(size);
  if (action_type == ACTION_DEAL) SpielFatalError("Cannot apply deal action.");
  acpc_state_.DoAction(UniversalPokerActionTypeToACPCActionType(action_type),
                       size);
  _CalculateActionsAndNodeType();
}

void UniversalPokerState::_CalculateActionsAndNodeType() {
  possibleActions_ = 0;

  if (acpc_state_.IsFinished()) {
    if (acpc_state_.NumFolded() >= acpc_game_->GetNbPlayers() - 1) {
      // All players except one has fold.
      cur_player_ = kTerminalPlayerId;
    } else {
      if (board_cards_dealt_ <
          acpc_game_->GetNbBoardCardsRequired(acpc_state_.GetRound())) {
        cur_player_ = kChancePlayerId;
        possibleActions_ = ACTION_DEAL;
        return;
      }
      // Showdown!
      cur_player_ = kTerminalPlayerId;
    }

  } else {
    // Check if we need to deal cards. We assume all cards are dealt at the
    // start of the game.
    if (hole_cards_dealt_ <
        acpc_game_->GetNbHoleCardsRequired() * acpc_game_->GetNbPlayers()) {
      cur_player_ = kChancePlayerId;
      possibleActions_ = ACTION_DEAL;
      return;
    }
    // 2. We need to deal a public card.
    if (board_cards_dealt_ <
        acpc_game_->GetNbBoardCardsRequired(acpc_state_.GetRound())) {
      cur_player_ = kChancePlayerId;
      possibleActions_ = ACTION_DEAL;
      return;
    }

    // Check for CHOICE Actions
    cur_player_ = acpc_state_.CurrentPlayer();
    if (acpc_state_.IsValidAction(
            acpc_cpp::ACPCState::ACPCActionType::ACPC_FOLD, 0)) {
      possibleActions_ |= ACTION_FOLD;
    }
    if (acpc_state_.IsValidAction(
            acpc_cpp::ACPCState::ACPCActionType::ACPC_CALL, 0)) {
      possibleActions_ |= ACTION_CHECK_CALL;
    }

    int potSize = 0;
    int allInSize = 0;
    // We have to call this as this sets potSize and allInSize_.
    bool valid_to_raise = RaiseIsValid(&potSize, &allInSize);
    if (betting_abstraction_ == BettingAbstraction::kFC) return;
    if (valid_to_raise) {
      if (acpc_game_->IsLimitGame()) {
        potSize = 0;
        // There's only one "bet" allowed in Limit, which is "all-in or fixed
        // bet".
        possibleActions_ |= ACTION_BET;
      } else {
        int cur_spent = acpc_state_.CurrentSpent(acpc_state_.CurrentPlayer());
        int pot_raise_to =
            acpc_state_.TotalSpent() + 2 * acpc_state_.MaxSpend() - cur_spent;

        if (pot_raise_to >= potSize && pot_raise_to <= allInSize) {
          potSize = pot_raise_to;
          possibleActions_ |= ACTION_BET;
        }

        if (pot_raise_to != allInSize) {
          // If the raise to amount happens to match the number of chips I have,
          // then this action was already added as a pot-bet.
          possibleActions_ |= ACTION_ALL_IN;
        }
      }
    }
  }
}

int UniversalPokerState::GetPossibleActionCount() const {
  // _builtin_popcount(int) function is used to count the number of one's
  return __builtin_popcount(possibleActions_);
}

open_spiel::Action ACPCActionToOpenSpielAction(
    const project_acpc_server::Action &action,
    const UniversalPokerState &state) {
  // We assign this here as we cannot initialize a variable within a switch
  // statement.
  const auto &up_game =
      static_cast<const UniversalPokerGame &>(*state.GetGame());
  switch (action.type) {
    case project_acpc_server::ActionType::a_fold:
      return ActionType::kFold;
    case project_acpc_server::ActionType::a_call:
      return ActionType::kCall;
    case project_acpc_server::ActionType::a_raise:
      SPIEL_CHECK_NE(state.betting(), BettingAbstraction::kFC);
      // Note: the following code is being kept for legacy reasons. Previous
      // comment kept here for posterity:
      // """
      // The maximum utility is exactly equal to the all-in amount for both
      // players.
      // """
      // (Said comment however A. assumes a heads-up game and B. is technically
      // incorrect anyways; see MaxUtility for more details.)
      if (action.size == up_game.MaxCommitment() * up_game.NumPlayers()) {
        return ActionType::kCall;
      }
      if (action.size == state.PotSize(0.5)) {
        return ActionType::kHalfPot;
      }
      if (action.size == state.PotSize()) return ActionType::kBet;
      if (action.size == state.AllInSize()) return ActionType::kAllIn;
      if (state.betting() == BettingAbstraction::kFCHPA) {
        return action.size;
      }
      if (state.betting() != BettingAbstraction::kFULLGAME) {
        SpielFatalError(absl::StrCat(
            "Unsupported bet size: ", action.size, ", pot: ", state.PotSize(),
            ", all_in: ", state.AllInSize(),
            ", max_commitment: ", state.acpc_state().raw_state().maxSpent,
            ", state: ", state.ToString(),
            ", history: ", state.HistoryString()));
      }
      SPIEL_CHECK_EQ(state.betting(), BettingAbstraction::kFULLGAME);
      return ActionType::kBet + action.size;
    case project_acpc_server::ActionType::a_invalid:
      SpielFatalError("Invalid action type.");
    default:
      SpielFatalError(absl::StrCat("Type not found. Type: ", action.type));
  }
  // Will never get called.
  return kInvalidAction;
}

std::shared_ptr<const Game> LoadUniversalPokerGameFromACPCGamedef(
    const std::string &acpc_gamedef) {
  return LoadGame(logic::GamedefToOpenSpielParameters(acpc_gamedef));
}

std::shared_ptr<const Game> MakeRandomSubgame(std::mt19937 &rng, int pot_size,
                                              std::string board_cards,
                                              std::vector<double> hand_reach) {
  constexpr const char* base_game =
      "universal_poker("
      "betting=nolimit,"
      "numPlayers=2,"
      "numRounds=4,"
      "blind=100 50,"
      "firstPlayer=2 1 1 1,"
      "numSuits=4,"
      "numRanks=13,"
      "numHoleCards=2,"
      "numBoardCards=0 3 1 1,"
      "stack=20000 20000,"
      "bettingAbstraction=fcpa,"
      "potSize=%d,"
      "boardCards=%s,"
      "handReaches=%s"
    ")";

  if (pot_size == -1) {
    // 40k is total money in the game -- sum of the players stacks (20k+20k).
    // 50 is the size of the small blind, 2*50 is big blind = minimum pot size.
    // As both players need to match bets, the pot size must be divisible by 2.
    std::uniform_int_distribution<int> dist(50, 20000);
    pot_size = dist(rng) * 2;
  }
  if (board_cards.empty()) {
    // Pick a round, i.e. 3/4/5 cards.
    std::uniform_int_distribution<int> rnd_cards(3, 5);
    std::uniform_int_distribution<int> rnd_rank(0, MAX_RANKS);
    std::uniform_int_distribution<int> rnd_suit(0, MAX_SUITS);
    // Populate random non-repeating cards.
    int num_cards = rnd_cards(rng);
    std::vector<int> cards;
    cards.reserve(num_cards);
    while (cards.size() != num_cards) {
      int rank = rnd_rank(rng);
      int suit = rnd_suit(rng);
      int card = makeCard(rank, suit);
      if (std::find(cards.begin(), cards.end(), card) == cards.end()) {
        cards.push_back(card);
      }
    }
    logic::CardSet set(cards);
    board_cards = set.ToString();
  }
  if (hand_reach.empty()) {
    // Normally uniform_real_distribution is defined on open interval [0, 1)
    // We make it into a closed interval [0, 1] thanks to std::nextafter.
    double next_after_one = std::nextafter(1.0, 2.0);
    SPIEL_CHECK_NE(1.0, next_after_one);
    SPIEL_CHECK_LT(1.0, next_after_one);
    std::uniform_real_distribution<double> dist(0.0, next_after_one);
    for (int i = 0; i < 2*kSubgameUniqueHands; ++i) {
      hand_reach.push_back(dist(rng));
    }
  }
  std::string reach = absl::StrJoin(hand_reach.begin(), hand_reach.end(), " ");
  return LoadGame(absl::StrFormat(base_game, pot_size, board_cards, reach));
}

std::ostream &operator<<(std::ostream &os, const BettingAbstraction &betting) {
  os << BettingAbstractionToString(betting);
  return os;
}

class UniformRestrictedActionsFactory : public BotFactory {
  // Asks the bot whether it can play the game as the given player.
  bool CanPlayGame(const Game &game, Player player_id) const override {
    return absl::StrContains(game.GetType().short_name, "poker");
  }

  // Creates an instance of the bot for a given game and a player
  // for which it should play.
  std::unique_ptr<Bot> Create(std::shared_ptr<const Game> game,
                              Player player_id,
                              const GameParameters &bot_params) const override {
    SPIEL_CHECK_GT(bot_params.count("policy_name"), 0);
    absl::string_view policy_name = bot_params.at("policy_name").string_value();
    if (policy_name == "AlwaysCall") {
      return MakePolicyBot(/*seed=*/0,
                           std::make_shared<UniformRestrictedActions>(
                               std::vector<ActionType>({ActionType::kCall})));

    } else if (policy_name == "HalfCallHalfRaise") {
      std::vector<ActionType> actions = {ActionType::kCall};

      // First, we check if it's universal poker. Add the bet action if it's a
      // limit ACPC game or Leduc poker.
      if (game->GetType().short_name == "universal_poker") {
        const auto *up_game = down_cast<const UniversalPokerGame*>(game.get());
        if (up_game->GetACPCGame()->IsLimitGame()) {
          actions.push_back(ActionType::kBet);
        }
      } else if (game->GetType().short_name == "leduc_poker") {
        // Add the betting
        actions.push_back(ActionType::kBet);
      } else {
        SpielFatalError(
            absl::StrCat("HalfCallHalfRaise is not implemented for other "
                         "environments, such as: ",
                         game->GetType().short_name,
                         ", it is only implemented for Leduc and HUL."));
      }
      return MakePolicyBot(
          /*seed=*/0, std::make_shared<UniformRestrictedActions>(actions));

    } else if (policy_name == "AlwaysFold") {
      return MakePolicyBot(/*seed=*/0,
                           std::make_shared<UniformRestrictedActions>(
                               std::vector<ActionType>({ActionType::kFold})));

    } else if (policy_name == "AlwaysRaise") {
      return MakePolicyBot(/*seed=*/0,
                           std::make_shared<UniformRestrictedActions>(
                               std::vector<ActionType>({ActionType::kBet})));
    } else {
      SpielFatalError(absl::StrCat("Unknown policy_name: ", policy_name));
    }
  }
};

REGISTER_SPIEL_BOT("uniform_restricted_actions",
                   UniformRestrictedActionsFactory);

}  // namespace universal_poker
}  // namespace open_spiel
