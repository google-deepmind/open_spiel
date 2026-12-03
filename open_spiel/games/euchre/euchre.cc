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

#include "open_spiel/games/euchre/euchre.h"

#include <algorithm>
#include <array>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/types/optional.h"
#include "open_spiel/game_parameters.h"
#include "open_spiel/observer.h"
#include "open_spiel/spiel.h"
#include "open_spiel/spiel_globals.h"
#include "open_spiel/spiel_utils.h"

namespace open_spiel {
namespace euchre {
namespace {

const GameType kGameType{/*short_name=*/"euchre",
                         /*long_name=*/"Euchre",
                         GameType::Dynamics::kSequential,
                         GameType::ChanceMode::kExplicitStochastic,
                         GameType::Information::kImperfectInformation,
                         GameType::Utility::kZeroSum,
                         GameType::RewardModel::kTerminal,
                         /*max_num_players=*/kNumPlayers,
                         /*min_num_players=*/kNumPlayers,
                         /*provides_information_state_string=*/true,
                         /*provides_information_state_tensor=*/true,
                         /*provides_observation_string=*/true,
                         /*provides_observation_tensor=*/false,
                         /*parameter_specification=*/
                         {
                             {"allow_lone_defender", GameParameter(false)},
                             {"stick_the_dealer", GameParameter(true)},
                         }};

std::shared_ptr<const Game> Factory(const GameParameters& params) {
  return std::shared_ptr<const Game>(new EuchreGame(params));
}

REGISTER_SPIEL_GAME(kGameType, Factory);

open_spiel::RegisterSingleTensorObserver single_tensor(kGameType.short_name);

std::map<Suit, Suit> same_color_suit {
  {Suit::kClubs, Suit::kSpades}, {Suit::kSpades, Suit::kClubs},
  {Suit::kDiamonds, Suit::kHearts}, {Suit::kHearts, Suit::kDiamonds}};

}  // namespace

Suit CardSuit(int card, Suit trump_suit) {
  Suit suit = CardSuit(card);
  if (CardRank(card) == kJackRank && same_color_suit[suit] == trump_suit)
    suit = trump_suit;
  return suit;
}

// Highest rank belongs to right bower, then left bower, then usual ranking.
int CardRank(int card, Suit trump_suit) {
  int rank = CardRank(card);
  if (CardSuit(card) == trump_suit && rank == kJackRank) {
    rank = 100;  // Right bower (arbitrary value)
  } else if (CardSuit(card, trump_suit) == trump_suit && rank == kJackRank) {
    rank = 99;  // Left bower (arbitrary value)
  }
  return rank;
}

EuchreGame::EuchreGame(const GameParameters& params)
    : Game(kGameType, params),
      allow_lone_defender_(ParameterValue<bool>("allow_lone_defender")),
      stick_the_dealer_(ParameterValue<bool>("stick_the_dealer")) {}

EuchreState::EuchreState(std::shared_ptr<const Game> game,
                         bool allow_lone_defender, bool stick_the_dealer)
    : State(game),
      allow_lone_defender_(allow_lone_defender),
      stick_the_dealer_(stick_the_dealer) {}

std::string EuchreState::ActionToString(Player player, Action action) const {
  if (history_.empty()) return DirString(action);
  if (action == kPassAction) return "Pass";
  if (action == kClubsTrumpAction) return "Clubs";
  if (action == kDiamondsTrumpAction) return "Diamonds";
  if (action == kHeartsTrumpAction) return "Hearts";
  if (action == kSpadesTrumpAction) return "Spades";
  if (action == kGoAloneAction) return "Alone";
  if (action == kPlayWithPartnerAction) return "Partner";
  return CardString(action);
}

std::string EuchreState::ToString() const {
  std::string rv = "Dealer: ";
  absl::StrAppend(&rv, DirString(dealer_), "\n\n");
  absl::StrAppend(&rv, FormatDeal());
  if (upcard_ != kInvalidAction)
    absl::StrAppend(&rv, "\nUpcard: ", ActionToString(kInvalidPlayer, upcard_));
  if (history_.size() > kFirstBiddingActionInHistory)
    absl::StrAppend(&rv, FormatBidding());
  if (discard_ != kInvalidAction) {
    absl::StrAppend(&rv, "\nDealer discard: ",
                    ActionToString(kInvalidPlayer, discard_), "\n");
  }
  if (declarer_go_alone_.has_value()) {
    absl::StrAppend(&rv, "\nDeclarer go alone: ");
    if (declarer_go_alone_.value())
      absl::StrAppend(&rv, "true\n");
    else
      absl::StrAppend(&rv, "false\n");
    if (allow_lone_defender_) {
      absl::StrAppend(&rv, "\nDefender go alone: ");
      if (lone_defender_ != kInvalidPlayer)
        absl::StrAppend(&rv, "true\n");
      else
        absl::StrAppend(&rv, "false\n");
    }
  }
  if (num_cards_played_ > 0) absl::StrAppend(&rv, FormatPlay(), FormatPoints());
  return rv;
}

std::array<std::string, kNumSuits> EuchreState::FormatHand(
    int player, bool mark_voids) const {
  // Current hand, except in the terminal state when we use the original hand
  // to enable an easy review of the whole deal.
  auto deal = IsTerminal() ? initial_deal_ : holder_;
  std::array<std::string, kNumSuits> cards;
  for (int suit = 0; suit < kNumSuits; ++suit) {
    cards[suit].push_back(kSuitChar[suit]);
    cards[suit].push_back(' ');
    bool is_void = true;
    for (int rank = kNumCardsPerSuit - 1; rank >= 0; --rank) {
      if (player == deal[Card(Suit(suit), rank)]) {
        cards[suit].push_back(kRankChar[rank]);
        is_void = false;
      }
    }
    if (is_void && mark_voids) absl::StrAppend(&cards[suit], "none");
  }
  return cards;
}

std::string EuchreState::FormatDeal() const {
  std::string rv;
  std::array<std::array<std::string, kNumSuits>, kNumPlayers> cards;
  for (auto player : {kNorth, kEast, kSouth, kWest})
    cards[player] = FormatHand(player, /*mark_voids=*/false);
  constexpr int kColumnWidth = 8;
  std::string padding(kColumnWidth, ' ');
  for (int suit = kNumSuits - 1; suit >= 0; --suit)
    absl::StrAppend(&rv, padding, cards[kNorth][suit], "\n");
  for (int suit = kNumSuits - 1; suit >= 0; --suit)
    absl::StrAppend(&rv, absl::StrFormat("%-8s", cards[kWest][suit]), padding,
                    cards[kEast][suit], "\n");
  for (int suit = kNumSuits - 1; suit >= 0; --suit)
    absl::StrAppend(&rv, padding, cards[kSouth][suit], "\n");
  return rv;
}

std::string EuchreState::FormatBidding() const {
  SPIEL_CHECK_GE(history_.size(), kFirstBiddingActionInHistory);
  std::string rv;
  absl::StrAppend(&rv, "\nBidding:");
  absl::StrAppend(&rv, "\nNorth    East     South    West\n");
  if (dealer_ == 0) absl::StrAppend(&rv, absl::StrFormat("%-9s", ""));
  if (dealer_ == 1) absl::StrAppend(&rv, absl::StrFormat("%-18s", ""));
  if (dealer_ == 2) absl::StrAppend(&rv, absl::StrFormat("%-27s", ""));

  for (int i = kFirstBiddingActionInHistory; i < history_.size(); ++i) {
    if (i < kFirstBiddingActionInHistory + kNumPlayers - 1) {
      // Players can pass or "order up" the upcard to the dealer.
      if (history_[i].action == kPassAction)
        absl::StrAppend(&rv, absl::StrFormat("%-9s", "Pass"));
      else
        absl::StrAppend(&rv, absl::StrFormat("%-9s", "Order up!"));
    } else if (i == kFirstBiddingActionInHistory + kNumPlayers - 1) {
      // Dealer can pass or "pick up" the upcard.
      if (history_[i].action == kPassAction)
        absl::StrAppend(&rv, absl::StrFormat("%-9s", "Pass"));
      else
        absl::StrAppend(&rv, absl::StrFormat("%-9s", "Pick up!"));
    } else {
      absl::StrAppend(
          &rv, absl::StrFormat(
               "%-9s", ActionToString(kInvalidPlayer, history_[i].action)));
    }
    if (history_[i].player == kNumPlayers - 1) rv.push_back('\n');
    if (history_[i].action > kPassAction) break;
  }

  absl::StrAppend(&rv, "\n");
  return rv;
}

std::string EuchreState::FormatPlay() const {
  SPIEL_CHECK_GT(num_cards_played_, 0);
  std::string rv = "\nTricks:";
  absl::StrAppend(&rv, "\nN  E  S  W  N  E  S");
  for (int i = 0; i <= (num_cards_played_ - 1) / num_active_players_; ++i) {
    Player player_id = tricks_[i].Leader();
    absl::StrAppend(&rv, "\n", std::string(3 * player_id, ' '));
    for (auto card : tricks_[i].Cards()) {
      absl::StrAppend(&rv, CardString(card), " ");
      player_id = (player_id + 1) % kNumPlayers;
      while (!active_players_[player_id]) {
        absl::StrAppend(&rv, "   ");
        player_id = (player_id + 1) % kNumPlayers;
      }
    }
  }
  return rv;
}

std::string EuchreState::FormatPoints() const {
  std::string rv;
  absl::StrAppend(&rv, "\n\nPoints:");
  for (int i = 0; i < kNumPlayers; ++i)
    absl::StrAppend(&rv, "\n", DirString(i), ": ", points_[i]);
  return rv;
}

std::string EuchreState::InformationStateString(Player player) const {
  SPIEL_CHECK_GE(player, 0);
  SPIEL_CHECK_LT(player, num_players_);
  if (IsTerminal()) return ToString();
  std::string rv = "Dealer: ";
  absl::StrAppend(&rv, DirString(dealer_), "\n");
  if (upcard_ != kInvalidAction)
    absl::StrAppend(&rv, "Upcard: ", CardString(upcard_), "\n");
  absl::StrAppend(&rv, "Hand:\n");
  auto cards = FormatHand(player, /*mark_voids=*/true);
  for (int suit = kNumSuits - 1; suit >= 0; --suit)
    absl::StrAppend(&rv, cards[suit], "\n");
  if (history_.size() > kFirstBiddingActionInHistory)
    absl::StrAppend(&rv, FormatBidding());
  if (declarer_go_alone_.has_value()) {
    absl::StrAppend(&rv, "Declarer go alone: ",
                    declarer_go_alone_.value() ? "true" : "false", "\n");
    if (allow_lone_defender_) {
      absl::StrAppend(&rv, "Defender go alone: ",
                      lone_defender_ != kInvalidPlayer ? "true" : "false",
                      "\n");
    }
  }
  // The discard is face down: only the dealer knows it.
  if (player == dealer_ && discard_ != kInvalidAction) {
    absl::StrAppend(&rv, "Discard: ", CardString(discard_), "\n");
  }
  if (num_cards_played_ > 0) absl::StrAppend(&rv, FormatPlay(), FormatPoints());
  return rv;
}

std::string EuchreState::ObservationString(Player player) const {
  return InformationStateString(player);
}

void EuchreState::InformationStateTensor(Player player,
                                         absl::Span<float> values) const {
  SPIEL_CHECK_GE(player, 0);
  SPIEL_CHECK_LT(player, num_players_);

  std::fill(values.begin(), values.end(), 0.0);
  SPIEL_CHECK_EQ(values.size(), kInformationStateTensorSize);
  if (upcard_ == kInvalidAction) return;
  auto ptr = values.begin();
  // Dealer position
  ptr[static_cast<int>(dealer_)] = 1;
  ptr += kNumPlayers;
  // Upcard
  ptr[upcard_] = 1;
  ptr += kNumCards;
  // Bidding [Clubs, Diamonds, Hearts, Spades, Pass]
  for (int i = 0; i < num_passes_; ++i) {
    ptr[kNumSuits] = 1;  // The Pass slot of this bid.
    ptr += (kNumSuits + 1);
  }
  if (num_passes_ == 2 * kNumPlayers) return;
  if (trump_suit_ != Suit::kInvalidSuit) {
    ptr[static_cast<int>(trump_suit_)] = 1;
  }
  ptr += (kNumSuits + 1);
  for (int i = 0; i < 2 * kNumPlayers - num_passes_ - 1; ++i)
    ptr += (kNumSuits + 1);
  // Go alone
  if (declarer_go_alone_.value_or(false)) {
    ptr[0] = 1;
  }
  if (lone_defender_ != kInvalidPlayer && lone_defender_ == first_defender_) {
    ptr[1] = 1;
  }
  if (lone_defender_ != kInvalidPlayer && lone_defender_ == second_defender_) {
    ptr[2] = 1;
  }
  ptr += 3;
  // Dealer's discard, known only to the dealer.
  if (player == dealer_ && discard_ != kInvalidAction) {
    ptr[discard_] = 1;
  }
  ptr += kNumCards;
  // Current hand
  for (int i = 0; i < kNumCards; ++i)
    if (holder_[i] == player) ptr[i] = 1;
  ptr += kNumCards;
  // History of tricks, presented in the format: N E S W N E S
  int current_trick = std::min(num_cards_played_ / num_active_players_,
                               static_cast<int>(tricks_.size() - 1));
  for (int i = 0; i < current_trick; ++i) {
    Player leader = tricks_[i].Leader();
    ptr += leader * kNumCards;
    int offset = 0;
    for (auto card : tricks_[i].Cards()) {
      ptr[card] = 1;
      ptr += kNumCards;
      ++offset;
      while (!active_players_[(leader + offset) % kNumPlayers]) {
        ptr += kNumCards;
        ++offset;
      }
    }
    SPIEL_CHECK_EQ(offset, kNumPlayers);
    ptr += (kNumPlayers - leader - 1) * kNumCards;
  }
  Player leader = tricks_[current_trick].Leader();
  int offset = 0;
  if (leader != kInvalidPlayer) {
    auto cards = tricks_[current_trick].Cards();
    ptr += leader * kNumCards;
    for (auto card : cards) {
      ptr[card] = 1;
      ptr += kNumCards;
      ++offset;
      while (!active_players_[(leader + offset) % kNumPlayers]) {
        ptr += kNumCards;
        ++offset;
      }
    }
  }
  // Current trick may contain less than four cards.
  if (offset < kNumPlayers) {
    ptr += (kNumPlayers - offset) * kNumCards;
  }
  // Move to the end of current trick.
  ptr += (kNumPlayers - std::max(leader, 0) - 1) * kNumCards;
  // Skip over unplayed tricks.
  ptr += (kNumTricks - current_trick - 1) * kTrickTensorSize;
  SPIEL_CHECK_EQ(ptr, values.end());
}

std::vector<Action> EuchreState::LegalActions() const {
  switch (phase_) {
    case Phase::kDealerSelection:
      return DealerSelectionLegalActions();
    case Phase::kDeal:
      return DealLegalActions();
    case Phase::kBidding:
      return BiddingLegalActions();
    case Phase::kDiscard:
      return DiscardLegalActions();
    case Phase::kGoAlone:
      return GoAloneLegalActions();
    case Phase::kPlay:
      return PlayLegalActions();
    default:
      return {};
  }
}

std::vector<Action> EuchreState::DealerSelectionLegalActions() const {
  SPIEL_CHECK_EQ(history_.size(), 0);
  std::vector<Action> legal_actions;
  legal_actions.reserve(kNumPlayers);
  for (int i = 0; i < kNumPlayers; ++i) legal_actions.push_back(i);
  return legal_actions;
}

std::vector<Action> EuchreState::DealLegalActions() const {
  std::vector<Action> legal_actions;
  legal_actions.reserve(kNumCards - num_cards_dealt_);
  for (int i = 0; i < kNumCards; ++i) {
    if (!holder_[i].has_value()) legal_actions.push_back(i);
  }
  SPIEL_CHECK_GT(legal_actions.size(), 0);
  return legal_actions;
}

std::vector<Action> EuchreState::BiddingLegalActions() const {
  std::vector<Action> legal_actions;
  legal_actions.push_back(kPassAction);
  if (stick_the_dealer_ && num_passes_ == 2 * kNumPlayers - 1)
    legal_actions.pop_back();
  Suit suit = CardSuit(upcard_);
  if (num_passes_ < kNumPlayers) {
    switch (suit) {
      case Suit::kClubs:
        legal_actions.push_back(kClubsTrumpAction);
        break;
      case Suit::kDiamonds:
        legal_actions.push_back(kDiamondsTrumpAction);
        break;
      case Suit::kHearts:
        legal_actions.push_back(kHeartsTrumpAction);
        break;
      case Suit::kSpades:
        legal_actions.push_back(kSpadesTrumpAction);
        break;
      case Suit::kInvalidSuit:
        SpielFatalError("Suit of upcard is invalid.");
    }
  } else {
    switch (suit) {
      case Suit::kClubs:
        legal_actions.push_back(kDiamondsTrumpAction);
        legal_actions.push_back(kHeartsTrumpAction);
        legal_actions.push_back(kSpadesTrumpAction);
        break;
      case Suit::kDiamonds:
        legal_actions.push_back(kClubsTrumpAction);
        legal_actions.push_back(kHeartsTrumpAction);
        legal_actions.push_back(kSpadesTrumpAction);
        break;
      case Suit::kHearts:
        legal_actions.push_back(kClubsTrumpAction);
        legal_actions.push_back(kDiamondsTrumpAction);
        legal_actions.push_back(kSpadesTrumpAction);
        break;
      case Suit::kSpades:
        legal_actions.push_back(kClubsTrumpAction);
        legal_actions.push_back(kDiamondsTrumpAction);
        legal_actions.push_back(kHeartsTrumpAction);
        break;
      case Suit::kInvalidSuit:
        SpielFatalError("Suit of upcard is invalid.");
    }
  }
  return legal_actions;
}

std::vector<Action> EuchreState::DiscardLegalActions() const {
  std::vector<Action> legal_actions;
  for (int card = 0; card < kNumCards; ++card) {
    if (holder_[card] == current_player_) {
      legal_actions.push_back(card);
    }
  }
  SPIEL_CHECK_EQ(legal_actions.size(), kNumTricks + 1);
  return legal_actions;
}

std::vector<Action> EuchreState::GoAloneLegalActions() const {
  std::vector<Action> legal_actions;
  legal_actions.push_back(kGoAloneAction);
  legal_actions.push_back(kPlayWithPartnerAction);
  return legal_actions;
}

std::vector<Action> EuchreState::PlayLegalActions() const {
  std::vector<Action> legal_actions;
  // Check if we can follow suit.
  if (num_cards_played_ % num_active_players_ != 0) {
    Suit led_suit = CurrentTrick().LedSuit();
    if (led_suit == trump_suit_) {
      for (int rank = 0; rank < kNumCardsPerSuit; ++rank) {
        if (holder_[Card(led_suit, rank)] == current_player_) {
          legal_actions.push_back(Card(led_suit, rank));
        }
      }
      if (holder_[left_bower_] == current_player_) {
        // Left bower belongs to trump suit.
        legal_actions.push_back(left_bower_);
      }
    } else {
      for (int rank = 0; rank < kNumCardsPerSuit; ++rank) {
        if (holder_[Card(led_suit, rank)] == current_player_ &&
            Card(led_suit, rank) != left_bower_) {
          legal_actions.push_back(Card(led_suit, rank));
        }
      }
    }
  }
  if (!legal_actions.empty()) {
    absl::c_sort(legal_actions);  // Sort required because of left bower.
    return legal_actions;
  }
  // Can't follow suit, so we can play any of the cards in our hand.
  for (int card = 0; card < kNumCards; ++card) {
    if (holder_[card] == current_player_) legal_actions.push_back(card);
  }
  return legal_actions;
}

std::vector<std::pair<Action, double>> EuchreState::ChanceOutcomes() const {
  std::vector<std::pair<Action, double>> outcomes;
  if (history_.empty()) {
    outcomes.reserve(kNumPlayers);
    const double p = 1.0 / kNumPlayers;
    for (int dir = 0; dir < kNumPlayers; ++dir) {
      outcomes.emplace_back(dir, p);
    }
    return outcomes;
  }
  int num_cards_remaining = kNumCards - num_cards_dealt_;
  outcomes.reserve(num_cards_remaining);
  const double p = 1.0 / num_cards_remaining;
  for (int card = 0; card < kNumCards; ++card) {
    if (!holder_[card].has_value()) outcomes.emplace_back(card, p);
  }
  return outcomes;
}

void EuchreState::DoApplyAction(Action action) {
  if (phase_ == Phase::kGameOver) {
    SpielFatalError("Cannot act in terminal states");
  }
  if (IsChanceNode()) {
    std::vector<std::pair<Action, double>> outcomes = ChanceOutcomes();
    if (absl::c_none_of(outcomes,
                        [action](const std::pair<Action, double>& outcome) {
                          return outcome.first == action;
                        })) {
      SpielFatalError(absl::StrCat("Euchre: chance outcome ", action,
                                   " is not possible here"));
    }
  } else {
    std::vector<Action> legal_actions = LegalActions();
    if (absl::c_find(legal_actions, action) == legal_actions.end()) {
      SpielFatalError(absl::StrCat("Euchre: player ", current_player_,
                                   " cannot play illegal action ", action));
    }
  }
  switch (phase_) {
    case Phase::kDealerSelection:
      return ApplyDealerSelectionAction(action);
    case Phase::kDeal:
      return ApplyDealAction(action);
    case Phase::kBidding:
      return ApplyBiddingAction(action);
    case Phase::kDiscard:
      return ApplyDiscardAction(action);
    case Phase::kGoAlone:
      return ApplyGoAloneAction(action);
    case Phase::kPlay:
      return ApplyPlayAction(action);
    case Phase::kGameOver:
      SpielFatalError("Cannot act in terminal states");
  }
}

void EuchreState::ApplyDealerSelectionAction(int selected_dealer) {
  SPIEL_CHECK_EQ(history_.size(), 0);
  dealer_ = selected_dealer;
  phase_ = Phase::kDeal;
}

void EuchreState::ApplyDealAction(int card) {
  if (num_cards_dealt_ == kNumPlayers * kNumTricks) {
    initial_deal_ = holder_;  // Preserve the initial deal for easy retrieval.
    upcard_ = card;
    ++num_cards_dealt_;
    phase_ = Phase::kBidding;
    current_player_ = (dealer_ + 1) % kNumPlayers;
  } else {
    holder_[card] = (dealer_ + num_cards_dealt_) % kNumPlayers;
    ++num_cards_dealt_;
  }
}

void EuchreState::ApplyBiddingAction(int action) {
  if (action == kPassAction) {
    ++num_passes_;
    if (num_passes_ == kNumPlayers * 2) {
      phase_ = Phase::kGameOver;
      current_player_ = kTerminalPlayerId;
    } else {
      current_player_ = (current_player_ + 1) % kNumPlayers;
    }
  } else {
    // Trump suit selected.
    declarer_ = current_player_;
    first_defender_ = (declarer_ + 1) % kNumPlayers;
    declarer_partner_ = (declarer_ + 2) % kNumPlayers;
    second_defender_ = (declarer_ + 3) % kNumPlayers;
    switch (action) {
      case kClubsTrumpAction:
        trump_suit_ = Suit::kClubs;
        break;
      case kDiamondsTrumpAction:
        trump_suit_ = Suit::kDiamonds;
        break;
      case kHeartsTrumpAction:
        trump_suit_ = Suit::kHearts;
        break;
      case kSpadesTrumpAction:
        trump_suit_ = Suit::kSpades;
        break;
      default:
        SpielFatalError("Invalid bidding action.");
    }
    right_bower_ = Card(trump_suit_, kJackRank);
    left_bower_ = Card(same_color_suit[trump_suit_], kJackRank);
    // The declarer says whether they play alone with the call, before the
    // dealer takes up an accepted up-card (see EndGoAlonePhase).
    phase_ = Phase::kGoAlone;
  }
}

void EuchreState::ApplyDiscardAction(int card) {
  SPIEL_CHECK_TRUE(holder_[card] == current_player_);
  discard_ = card;
  holder_[card] = std::nullopt;
  StartPlay();
}

void EuchreState::EndGoAlonePhase() {
  if (UpcardAccepted() && active_players_[dealer_]) {
    // The dealer takes up the up-card and discards. A dealer who sits out
    // (their partner plays alone) lays the hand down and takes nothing.
    holder_[upcard_] = dealer_;
    phase_ = Phase::kDiscard;
    current_player_ = dealer_;
  } else {
    StartPlay();
  }
}

void EuchreState::StartPlay() {
  // The player to the dealer's left leads, or the next active player if that
  // player sits out.
  phase_ = Phase::kPlay;
  current_player_ = (dealer_ + 1) % kNumPlayers;
  while (!active_players_[current_player_]) {
    current_player_ = (current_player_ + 1) % kNumPlayers;
  }
}

void EuchreState::ApplyGoAloneAction(int action) {
  if (declarer_go_alone_.has_value() && allow_lone_defender_) {
    if (action == kGoAloneAction) {
      lone_defender_ = current_player_;
      active_players_[(lone_defender_ + 2) % kNumPlayers] = false;
      --num_active_players_;
      EndGoAlonePhase();
    } else if (action == kPlayWithPartnerAction) {
      if (current_player_ == (dealer_ + 1) % kNumPlayers ||
          current_player_ == (dealer_ + 2) % kNumPlayers) {
        current_player_ = (current_player_ + 2) % kNumPlayers;
      } else {
        EndGoAlonePhase();
      }
    } else {
      SpielFatalError("Invalid GoAlone action.");
    }
  } else {
    if (action == kGoAloneAction) {
      declarer_go_alone_ = true;
      active_players_[declarer_partner_] = false;
      --num_active_players_;
    } else if (action == kPlayWithPartnerAction) {
      declarer_go_alone_ = false;
    } else {
      SpielFatalError("Invalid GoAlone action.");
    }
    if (allow_lone_defender_) {
      current_player_ = (dealer_ + 1) % kNumPlayers;
      if (current_player_ == declarer_ || current_player_ == declarer_partner_)
        current_player_ = (current_player_ + 1) % kNumPlayers;
    } else {
      EndGoAlonePhase();
    }
  }
}

void EuchreState::ApplyPlayAction(int card) {
  SPIEL_CHECK_TRUE(holder_[card] == current_player_);
  holder_[card] = std::nullopt;
  if (num_cards_played_ % num_active_players_ == 0) {
    CurrentTrick() = Trick(current_player_, trump_suit_, card);
  } else {
    CurrentTrick().Play(current_player_, card);
  }
  // Update player and point totals.
  Trick current_trick = CurrentTrick();
  ++num_cards_played_;
  if (num_cards_played_ % num_active_players_ == 0) {
    current_player_ = current_trick.Winner();
  } else {
    current_player_ = (current_player_ + 1) % kNumPlayers;
    while (!active_players_[current_player_]) {
      current_player_ = (current_player_ + 1) % kNumPlayers;
    }
  }
  if (num_cards_played_ == num_active_players_ * kNumTricks) {
    phase_ = Phase::kGameOver;
    current_player_ = kTerminalPlayerId;
    ComputeScore();
  }
}

void EuchreState::ComputeScore() {
  SPIEL_CHECK_TRUE(IsTerminal());
  std::vector<int> tricks_won(kNumPlayers, 0);
  for (int i = 0; i < kNumTricks; ++i) {
    tricks_won[tricks_[i].Winner()] += 1;
  }
  int makers_tricks_won = tricks_won[declarer_] + tricks_won[declarer_partner_];
  int makers_score;
  if (makers_tricks_won >= 0 && makers_tricks_won <= 2) {
    if (lone_defender_ >= 0)
      makers_score = -4;
    else
      makers_score = -2;
  } else if (makers_tricks_won >= 3 && makers_tricks_won <= 4) {
    makers_score = 1;
  } else if (makers_tricks_won == 5) {
    if (declarer_go_alone_.value())
      makers_score = 4;
    else
      makers_score = 2;
  } else {
    SpielFatalError("Invalid number of tricks won by makers.");
  }
  for (Player i = 0; i < kNumPlayers; ++i) {
    if (i == declarer_ || i == declarer_partner_)
      points_[i] = makers_score;
    else
      points_[i] = -makers_score;
  }
}

std::vector<Trick> EuchreState::Tricks() const {
  return std::vector<Trick>(tricks_.begin(), tricks_.end());
}

Trick::Trick(Player leader, Suit trump_suit, int card)
    : winning_card_(card),
      led_suit_(CardSuit(card, trump_suit)),
      trump_suit_(trump_suit),
      trump_played_(trump_suit != Suit::kInvalidSuit &&
                    trump_suit == led_suit_),
      leader_(leader),
      winning_player_(leader),
      cards_{card} {}

// TODO(jhtschultz) Find a simpler way of computing this.
void Trick::Play(Player player, int card) {
  cards_.push_back(card);
  bool new_winner = false;
  if (winning_player_ == kInvalidPlayer) new_winner = true;
  if (CardSuit(card, trump_suit_) == trump_suit_) {
    trump_played_ = true;
    if (CardSuit(winning_card_, trump_suit_) == trump_suit_) {
      if (CardRank(card, trump_suit_) > CardRank(winning_card_, trump_suit_)) {
        new_winner = true;
      }
    } else {
      new_winner = true;
    }
  } else {
    if (CardSuit(winning_card_, trump_suit_) != trump_suit_ &&
        CardSuit(winning_card_, trump_suit_) == CardSuit(card, trump_suit_) &&
        CardRank(card, trump_suit_) > CardRank(winning_card_, trump_suit_)) {
      new_winner = true;
    }
  }
  if (new_winner) {
    winning_card_ = card;
    winning_player_ = player;
  }
}

namespace {

// Resampling bins: one per player's hidden hand, then the unseen pile (the
// kitty and, for anyone but the dealer, the dealer's discard).
constexpr int kPile = kNumPlayers;
constexpr int kNumBins = kNumPlayers + 1;
using Bins = std::array<int, kNumBins>;
using VoidTable = std::array<std::array<bool, kNumSuits>, kNumPlayers>;

// Counts the placements of the unseen cards into the bins that fill every
// bin's capacity exactly and put no card in the hand of a player void in its
// suit. Placements are of distinct cards, so sampling a placement in
// proportion to these counts is sampling uniformly among consistent deals.
class PlacementCounter {
 public:
  PlacementCounter(const std::array<std::vector<int>, kNumSuits>& unseen,
                   const VoidTable& void_in)
      : unseen_(unseen), void_in_(void_in) {
    factorial_[0] = 1.0;
    for (int num = 1; num <= kNumCards; ++num) {
      factorial_[num] = factorial_[num - 1] * num;
    }
  }

  // Every split of the unseen cards of `suit` among the bins that respects
  // the voids and `capacity`, with the number of ways to choose its cards.
  std::vector<std::pair<Bins, double>> Splits(int suit,
                                              const Bins& capacity) const {
    const int num_cards = static_cast<int>(unseen_[suit].size());
    Bins limit{};
    for (int bin = 0; bin < kNumBins; ++bin) {
      if (bin == kPile || !void_in_[bin][suit]) {
        limit[bin] = std::min(num_cards, capacity[bin]);
      }
    }
    std::vector<std::pair<Bins, double>> splits;
    Bins split{};
    while (true) {
      int in_hands = 0;
      for (int bin = 0; bin < kPile; ++bin) {
        in_hands += split[bin];
      }
      const int rest = num_cards - in_hands;
      if (rest >= 0 && rest <= limit[kPile]) {
        split[kPile] = rest;
        double ways = factorial_[num_cards];
        for (int count : split) {
          ways /= factorial_[count];
        }
        splits.emplace_back(split, ways);
      }
      // Advance the odometer over the hand bins.
      int bin = 0;
      while (bin < kPile && split[bin] == limit[bin]) {
        split[bin] = 0;
        ++bin;
      }
      if (bin == kPile) {
        break;
      }
      ++split[bin];
    }
    return splits;
  }

  // The number of placements of the unseen cards of suits [suit, kNumSuits)
  // that fill `capacity` exactly.
  double Count(int suit, const Bins& capacity) {
    if (suit == kNumSuits) {
      return absl::c_all_of(capacity, [](int left) { return left == 0; }) ? 1.0
                                                                          : 0.0;
    }
    const auto key = std::make_pair(suit, capacity);
    const auto found = memo_.find(key);
    if (found != memo_.end()) {
      return found->second;
    }
    double total = 0.0;
    for (const auto& split : Splits(suit, capacity)) {
      total += split.second * Count(suit + 1, Remaining(capacity, split));
    }
    memo_[key] = total;
    return total;
  }

  // `capacity` minus `split`, bin by bin.
  static Bins Remaining(Bins capacity, const std::pair<Bins, double>& split) {
    for (int bin = 0; bin < kNumBins; ++bin) {
      capacity[bin] -= split.first[bin];
    }
    return capacity;
  }

 private:
  const std::array<std::vector<int>, kNumSuits>& unseen_;
  const VoidTable& void_in_;
  std::array<double, kNumCards + 1> factorial_{};
  std::map<std::pair<int, Bins>, double> memo_;
};

}  // namespace

// Samples uniformly from compatible deals and face-down discards in
// player_id's information state. Known cards stay put: the
// player's own original hand, the up-card, every card played (its player is
// public) and, for the dealer, the dealer's own discard. Every other card is
// unseen and is redistributed: into the other players' unplayed hands
// (respecting the voids each showed by failing to follow suit) or into the
// unseen pile, which holds the kitty and can also hold the dealer's discard.
// Bidding, go-alone and play actions are public and replayed verbatim. For a
// viewer other than the dealer, the discard is resampled with the hidden deal.
// An unplayed up-card may be in the dealer's hand or in the discard. Its
// identity is always public.
std::unique_ptr<State> EuchreState::ResampleFromInfostate(
    int player_id, std::function<double()> rng) const {
  SPIEL_CHECK_GE(player_id, 0);
  SPIEL_CHECK_LT(player_id, kNumPlayers);
  SPIEL_CHECK_TRUE(phase_ == Phase::kBidding || phase_ == Phase::kDiscard ||
                   phase_ == Phase::kGoAlone || phase_ == Phase::kPlay ||
                   phase_ == Phase::kGameOver);
  const int post_deal_start = 1 + (kNumPlayers * kNumTricks) + 1;
  const int history_size = static_cast<int>(history_.size());
  const int play_start = history_size - num_cards_played_;

  // Cards each player has played, from the public play history.
  std::array<std::vector<int>, kNumPlayers> played_by;
  for (int index = play_start; index < history_size; ++index) {
    played_by[history_[index].player].push_back(
        static_cast<int>(history_[index].action));
  }
  // The dealer's discard, if one was made: the only card action between the
  // deal and the play.
  int discard_index = -1;
  for (int index = post_deal_start; index < play_start; ++index) {
    if (history_[index].action < kNumCards) {
      SPIEL_CHECK_EQ(discard_index, -1);
      SPIEL_CHECK_EQ(history_[index].action, discard_);
      discard_index = index;
    }
  }
  const bool discard_hidden = discard_index >= 0 && player_id != dealer_;

  // Voids shown in play: a player who did not follow the led suit holds none
  // of it. Suits are effective suits (the left bower is trump).
  VoidTable void_in{};
  for (int played = 0; played < num_cards_played_; ++played) {
    const int position = played % num_active_players_;
    if (position == 0) {
      continue;
    }
    const int led_card =
        static_cast<int>(history_[play_start + played - position].action);
    const Suit led_suit = CardSuit(led_card, trump_suit_);
    const PlayerAction& play = history_[play_start + played];
    if (CardSuit(static_cast<int>(play.action), trump_suit_) != led_suit) {
      void_in[play.player][static_cast<int>(led_suit)] = true;
    }
  }

  // Known cards: the viewer's original hand, the up-card and played cards.
  std::array<bool, kNumCards> known{};
  for (int card = 0; card < kNumCards; ++card) {
    if (initial_deal_[card] == player_id) {
      known[card] = true;
    }
  }
  known[upcard_] = true;
  for (const auto& cards : played_by) {
    for (int card : cards) {
      known[card] = true;
    }
  }

  // Bin capacities: each other player's unplayed cards, excluding the up-card.
  // The pile takes the rest. When the up-card's location is hidden, the
  // dealer's and the pile's capacities are recomputed below.
  Bins capacity{};
  for (int card = 0; card < kNumCards; ++card) {
    const Player holder = holder_[card].value_or(kInvalidPlayer);
    if (holder != kInvalidPlayer && holder != player_id && card != upcard_) {
      ++capacity[holder];
    }
  }
  std::array<std::vector<int>, kNumSuits> unseen_by_suit;
  int num_unseen = 0;
  for (int card = 0; card < kNumCards; ++card) {
    if (!known[card]) {
      unseen_by_suit[static_cast<int>(CardSuit(card, trump_suit_))].push_back(
          card);
      ++num_unseen;
    }
  }
  int num_in_hands = 0;
  for (int player = 0; player < kNumPlayers; ++player) {
    num_in_hands += capacity[player];
  }
  const int kitty_size = kNumCards - kNumPlayers * kNumTricks - 1;
  capacity[kPile] = num_unseen - num_in_hands;

  PlacementCounter counter(unseen_by_suit, void_in);
  bool resampled_upcard_discard = false;
  if (discard_hidden && !absl::c_linear_search(played_by[dealer_], upcard_)) {
    // If the up-card was discarded, it is outside the unseen bins. If the
    // dealer kept it, it occupies one unplayed hand slot and a different
    // card must be chosen from the unseen pile as the discard.
    Bins discarded = capacity;
    discarded[dealer_] =
        kNumTricks - static_cast<int>(played_by[dealer_].size());
    discarded[kPile] = kitty_size;
    Bins retained = discarded;
    --retained[dealer_];
    ++retained[kPile];

    const int upcard_suit = static_cast<int>(CardSuit(upcard_, trump_suit_));
    const double discarded_weight = counter.Count(0, discarded);
    const double retained_weight =
        retained[dealer_] >= 0 && !void_in[dealer_][upcard_suit]
            ? counter.Count(0, retained) * retained[kPile]
            : 0.0;
    SPIEL_CHECK_GT(discarded_weight + retained_weight, 0.0);
    // Weight placements by the number of compatible face-down discards.
    resampled_upcard_discard =
        retained_weight == 0.0 ||
        (discarded_weight > 0.0 &&
         rng() * (discarded_weight + retained_weight) < discarded_weight);
    capacity = resampled_upcard_discard ? discarded : retained;
  }
  SPIEL_CHECK_EQ(capacity[kPile],
                 kitty_size + (discard_hidden && !resampled_upcard_discard));
  SPIEL_CHECK_GT(counter.Count(0, capacity), 0.0);
  std::mt19937 shuffle_rng(
      static_cast<std::mt19937::result_type>(rng() * std::mt19937::max()));
  std::array<std::vector<int>, kNumBins> bin_cards;
  Bins remaining = capacity;
  for (int suit = 0; suit < kNumSuits; ++suit) {
    // Choose how many cards of this suit go to each bin, weighted by the
    // number of ways to complete the placement, then which cards, uniformly.
    double target = rng() * counter.Count(suit, remaining);
    std::pair<Bins, double> chosen{};
    for (const auto& split : counter.Splits(suit, remaining)) {
      const double weight =
          split.second * counter.Count(suit + 1, PlacementCounter::Remaining(
                                                     remaining, split));
      if (weight <= 0.0) {
        continue;
      }
      chosen = split;  // The last positive split absorbs rounding.
      if (target < weight) {
        break;
      }
      target -= weight;
    }
    SPIEL_CHECK_EQ(absl::c_accumulate(chosen.first, 0),
                   static_cast<int>(unseen_by_suit[suit].size()));
    std::vector<int> cards = unseen_by_suit[suit];
    std::shuffle(cards.begin(), cards.end(), shuffle_rng);
    int next = 0;
    for (int bin = 0; bin < kNumBins; ++bin) {
      for (int count = 0; count < chosen.first[bin]; ++count) {
        bin_cards[bin].push_back(cards[next++]);
      }
    }
    remaining = PlacementCounter::Remaining(remaining, chosen);
  }
  for (int bin = 0; bin < kNumBins; ++bin) {
    SPIEL_CHECK_EQ(remaining[bin], 0);
  }

  int resampled_discard = discard_;
  if (resampled_upcard_discard) {
    resampled_discard = upcard_;
  } else if (discard_hidden) {
    const std::vector<int>& pile = bin_cards[kPile];
    std::uniform_int_distribution<int> pick(0,
                                            static_cast<int>(pile.size()) - 1);
    resampled_discard = pile[pick(shuffle_rng)];
  }

  // Rebuild each player's original five cards.
  std::array<std::vector<int>, kNumPlayers> original;
  for (int player = 0; player < kNumPlayers; ++player) {
    if (player == player_id) {
      for (int card = 0; card < kNumCards; ++card) {
        if (initial_deal_[card] == player) {
          original[player].push_back(card);
        }
      }
    } else {
      original[player] = bin_cards[player];
      for (int card : played_by[player]) {
        if (card != upcard_) {
          original[player].push_back(card);
        }
      }
      if (player == dealer_ && discard_hidden && resampled_discard != upcard_) {
        original[player].push_back(resampled_discard);
      }
    }
    SPIEL_CHECK_EQ(original[player].size(), kNumTricks);
  }

  std::unique_ptr<State> clone = game_->NewInitialState();
  clone->ApplyAction(dealer_);  // Dealer selection is public.
  // Deal in the original order: card i goes to (dealer + i) % kNumPlayers.
  for (int dealt = 0; dealt < kNumPlayers * kNumTricks; ++dealt) {
    const Player deal_to = (dealer_ + dealt) % kNumPlayers;
    clone->ApplyAction(original[deal_to].back());
    original[deal_to].pop_back();
  }
  clone->ApplyAction(upcard_);  // The up-card is public.
  for (int index = post_deal_start; index < history_size; ++index) {
    clone->ApplyAction(index == discard_index ? resampled_discard
                                              : history_[index].action);
  }

  SPIEL_CHECK_EQ(History().size(), clone->History().size());
  SPIEL_CHECK_EQ(State::InformationStateTensor(player_id),
                 clone->InformationStateTensor(player_id));
  if (!IsTerminal()) {
    SPIEL_CHECK_EQ(InformationStateString(player_id),
                   clone->InformationStateString(player_id));
  }
  return clone;
}

}  // namespace euchre
}  // namespace open_spiel
