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

#ifndef OPEN_SPIEL_GAMES_RORO_PRICING_H_
#define OPEN_SPIEL_GAMES_RORO_PRICING_H_

#include <array>
#include <memory>
#include <string>
#include <vector>

#include "absl/types/optional.h"
#include "open_spiel/game_parameters.h"
#include "open_spiel/spiel.h"

namespace open_spiel {
namespace roro_pricing {

inline constexpr int kNumPlayers = 2;

struct ActionSpec {
  double price;
  double frequency;
};

struct ScenarioDraw {
  double beta_price_roro;
  double beta_time_roro;
  double beta_price_road;
  double beta_time_road;
  double asc_roro;
  double demand_multiplier;
  double marginal_cost_roro;
  double marginal_cost_road;
};

class RoroPricingGame;

class RoroPricingState : public State {
 public:
  explicit RoroPricingState(std::shared_ptr<const Game> game);
  RoroPricingState(const RoroPricingState&) = default;

  Player CurrentPlayer() const override;
  std::string ActionToString(Player player, Action action_id) const override;
  std::string ToString() const override;
  bool IsTerminal() const override { return terminal_; }
  std::vector<double> Returns() const override;
  std::string InformationStateString(Player player) const override;
  std::string ObservationString(Player player) const override;
  std::unique_ptr<State> Clone() const override;
  std::vector<Action> LegalActions() const override;

 protected:
  void DoApplyAction(Action action_id) override;

 private:
  const RoroPricingGame& parent_game_;
  Player current_player_ = 0;
  bool terminal_ = false;
  std::array<int, kNumPlayers> selected_action_ids_{{-1, -1}};
  std::array<double, kNumPlayers> returns_{{0.0, 0.0}};
};

class RoroPricingGame : public Game {
 public:
  explicit RoroPricingGame(const GameParameters& params);

  int NumDistinctActions() const override { return num_distinct_actions_; }
  std::unique_ptr<State> NewInitialState() const override {
    return std::unique_ptr<State>(new RoroPricingState(shared_from_this()));
  }
  int NumPlayers() const override { return kNumPlayers; }
  double MinUtility() const override { return -max_abs_return_bound_; }
  double MaxUtility() const override { return max_abs_return_bound_; }
  absl::optional<double> UtilitySum() const override { return absl::nullopt; }
  int MaxGameLength() const override { return 2; }
  std::string ActionToString(Player player, Action action_id) const override;

  const std::vector<ActionSpec>& action_grid(Player player) const {
    return action_grids_[player];
  }
  const std::vector<ScenarioDraw>& scenario_draws() const {
    return scenario_draws_;
  }
  int num_saa_draws() const { return num_saa_draws_; }
  int random_seed() const { return random_seed_; }
  double shock_stddev() const { return shock_stddev_; }
  double total_market_demand() const { return total_market_demand_; }
  std::array<double, kNumPlayers> EvaluateActions(
      const ActionSpec& roro_action, const ActionSpec& road_action) const;
  std::array<double, kNumPlayers> EvaluateActionsForDraw(
      const ActionSpec& roro_action, const ActionSpec& road_action,
      const ScenarioDraw& draw) const;

 private:
  std::array<std::vector<ActionSpec>, kNumPlayers> action_grids_;
  std::vector<ScenarioDraw> scenario_draws_;
  std::array<double, kNumPlayers> base_utilities_;
  std::array<double, kNumPlayers> marginal_costs_;
  std::array<double, kNumPlayers> frequency_costs_;
  double total_market_demand_;
  double outside_option_utility_;
  double price_sensitivity_;
  double frequency_sensitivity_;
  // Transit + waiting-time terms of the utility (parameterised so a corridor's real
  // times can be supplied instead of the toy defaults). Waiting = coeff / frequency;
  // set road_waiting_coeff_ = 0 to drop road waiting (matches the PricingSSS model,
  // where road has no service frequency).
  double roro_transit_time_;
  double road_transit_time_;
  double roro_waiting_coeff_;
  double road_waiting_coeff_;
  double shock_stddev_;
  int num_saa_draws_;
  int random_seed_;
  int num_distinct_actions_;
  double max_abs_return_bound_;
};

}  // namespace roro_pricing
}  // namespace open_spiel

#endif  // OPEN_SPIEL_GAMES_RORO_PRICING_H_
