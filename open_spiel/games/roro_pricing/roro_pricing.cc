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

#include "open_spiel/games/roro_pricing/roro_pricing.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "open_spiel/game_parameters.h"
#include "open_spiel/spiel.h"
#include "open_spiel/spiel_utils.h"

namespace open_spiel {
namespace roro_pricing {
namespace {

constexpr double kDefaultPriceMin = 20.0;
constexpr double kDefaultPriceMax = 60.0;
constexpr double kDefaultPriceStep = 20.0;
constexpr double kDefaultFrequencyMin = 1.0;
constexpr double kDefaultFrequencyMax = 3.0;
constexpr double kDefaultFrequencyStep = 1.0;
constexpr double kDefaultTotalMarketDemand = 100.0;
constexpr double kDefaultBaseUtility = 2.0;
constexpr double kDefaultOutsideOptionUtility = 0.0;
constexpr double kDefaultPriceSensitivity = 0.05;
constexpr double kDefaultFrequencySensitivity = 0.5;
constexpr double kDefaultMarginalCost = 10.0;
constexpr double kDefaultFrequencyCost = 50.0;
constexpr double kDefaultShockStddev = 0.0;
constexpr int kDefaultNumSaaDraws = 1;
constexpr int kDefaultRandomSeed = 7;
constexpr double kTolerance = 1e-9;
constexpr double kMinPositive = 1e-6;
constexpr double kRoroTransitTime = 0.36;
constexpr double kRoadTransitTime = 0.18;
constexpr double kDefaultWaitingCoeff = 0.5;  // waiting time = coeff / frequency

const GameType kGameType{
    /*short_name=*/"roro_pricing",
    /*long_name=*/"RoRo Pricing",
    GameType::Dynamics::kSequential,
    GameType::ChanceMode::kDeterministic,
    GameType::Information::kPerfectInformation,
    GameType::Utility::kGeneralSum,
    GameType::RewardModel::kTerminal,
    /*max_num_players=*/kNumPlayers,
    /*min_num_players=*/kNumPlayers,
    /*provides_information_state_string=*/true,
    /*provides_information_state_tensor=*/false,
    /*provides_observation_string=*/true,
    /*provides_observation_tensor=*/false,
    /*parameter_specification=*/
    {{"roro_price_min", GameParameter(kDefaultPriceMin)},
     {"roro_price_max", GameParameter(kDefaultPriceMax)},
     {"roro_price_step", GameParameter(kDefaultPriceStep)},
     {"roro_frequency_min", GameParameter(kDefaultFrequencyMin)},
     {"roro_frequency_max", GameParameter(kDefaultFrequencyMax)},
     {"roro_frequency_step", GameParameter(kDefaultFrequencyStep)},
     {"road_price_min", GameParameter(kDefaultPriceMin)},
     {"road_price_max", GameParameter(kDefaultPriceMax)},
     {"road_price_step", GameParameter(kDefaultPriceStep)},
     {"road_frequency_min", GameParameter(kDefaultFrequencyMin)},
     {"road_frequency_max", GameParameter(kDefaultFrequencyMax)},
     {"road_frequency_step", GameParameter(kDefaultFrequencyStep)},
     {"total_market_demand", GameParameter(kDefaultTotalMarketDemand)},
     {"roro_base_utility", GameParameter(kDefaultBaseUtility)},
     {"road_base_utility", GameParameter(kDefaultBaseUtility)},
     {"outside_option_utility", GameParameter(kDefaultOutsideOptionUtility)},
     {"price_sensitivity", GameParameter(kDefaultPriceSensitivity)},
     {"frequency_sensitivity", GameParameter(kDefaultFrequencySensitivity)},
     // Corridor transit + waiting-time parameters (defaults reproduce the toy game).
     {"roro_transit_time", GameParameter(kRoroTransitTime)},
     {"road_transit_time", GameParameter(kRoadTransitTime)},
     {"roro_waiting_coeff", GameParameter(kDefaultWaitingCoeff)},
     {"road_waiting_coeff", GameParameter(kDefaultWaitingCoeff)},
     // Explicit per-mode preference parameters. When explicit_betas > 0.5 the draws
     // use these directly (distinct sea/road sensitivities), instead of deriving both
     // from the single price_sensitivity/frequency_sensitivity above.
     {"explicit_betas", GameParameter(0.0)},
     {"beta_price_roro", GameParameter(0.0)},
     {"beta_time_roro", GameParameter(0.0)},
     {"beta_price_road", GameParameter(0.0)},
     {"beta_time_road", GameParameter(0.0)},
     {"asc_roro", GameParameter(0.0)},
     {"roro_marginal_cost", GameParameter(kDefaultMarginalCost)},
     {"road_marginal_cost", GameParameter(kDefaultMarginalCost)},
     {"roro_frequency_cost", GameParameter(kDefaultFrequencyCost)},
     {"road_frequency_cost", GameParameter(kDefaultFrequencyCost)},
     {"shock_stddev", GameParameter(kDefaultShockStddev)},
     {"num_saa_draws", GameParameter(kDefaultNumSaaDraws)},
     {"random_seed", GameParameter(kDefaultRandomSeed)}}};

std::shared_ptr<const Game> Factory(const GameParameters& params) {
  return std::shared_ptr<const Game>(new RoroPricingGame(params));
}

REGISTER_SPIEL_GAME(kGameType, Factory);

std::string PlayerName(Player player) {
  switch (player) {
    case 0:
      return "RoRo operator";
    case 1:
      return "Road operator";
    default:
      return DefaultPlayerString(player);
  }
}

std::string FormatValue(double value) {
  return absl::StrFormat("%.3f", value);
}

std::string FormatAction(const ActionSpec& action) {
  return absl::StrCat("price=", FormatValue(action.price),
                      ", frequency=", FormatValue(action.frequency));
}

std::vector<double> BuildAxis(const std::string& label, double min_value,
                              double max_value, double step) {
  SPIEL_CHECK_GT(step, 0.0);
  SPIEL_CHECK_GE(max_value, min_value);
  std::vector<double> values;
  values.push_back(min_value);
  if (std::abs(max_value - min_value) <= kTolerance) {
    values[0] = max_value;
    return values;
  }

  const double expected_steps = (max_value - min_value) / step;
  const int rounded_steps = static_cast<int>(std::round(expected_steps));
  SPIEL_CHECK_LE(std::abs(expected_steps - rounded_steps), kTolerance);

  values.reserve(rounded_steps + 1);
  for (int i = 1; i <= rounded_steps; ++i) {
    values.push_back(min_value + i * step);
  }

  if (std::abs(values.back() - max_value) > kTolerance) {
    SpielFatalError(absl::StrCat("Invalid grid for ", label));
  }
  values.back() = max_value;
  return values;
}

std::vector<ActionSpec> BuildActionGrid(const std::vector<double>& prices,
                                        const std::vector<double>& frequencies) {
  std::vector<ActionSpec> actions;
  actions.reserve(prices.size() * frequencies.size());
  for (double price : prices) {
    for (double frequency : frequencies) {
      actions.push_back(ActionSpec{price, frequency});
    }
  }
  return actions;
}

double GetDoubleParameter(const GameParameters& params, const std::string& key,
                          double default_value) {
  auto it = params.find(key);
  if (it == params.end()) return default_value;
  if (it->second.has_double_value()) return it->second.double_value();
  if (it->second.has_int_value()) return static_cast<double>(it->second.int_value());
  SpielFatalError(absl::StrCat("Wrong type for parameter ", key,
                               ". Expected a numeric value."));
}

std::array<double, 3> DemandShares(double roro_utility, double road_utility,
                                   double outside_option_utility) {
  const double max_utility =
      std::max({roro_utility, road_utility, outside_option_utility});
  const double roro_term = std::exp(roro_utility - max_utility);
  const double road_term = std::exp(road_utility - max_utility);
  const double outside_term = std::exp(outside_option_utility - max_utility);
  const double denominator = roro_term + road_term + outside_term;
  SPIEL_CHECK_GT(denominator, 0.0);
  return {roro_term / denominator, road_term / denominator,
          outside_term / denominator};
}

double MaxAbsReturnBound(const std::vector<ActionSpec>& actions,
                         double marginal_cost_upper, double frequency_cost,
                         double demand_upper) {
  double max_abs_margin = 0.0;
  double max_frequency = 0.0;
  for (const ActionSpec& action : actions) {
    max_abs_margin =
        std::max(max_abs_margin, std::abs(action.price - marginal_cost_upper));
    max_frequency = std::max(max_frequency, action.frequency);
  }
  return demand_upper * max_abs_margin + max_frequency * frequency_cost;
}

}  // namespace

RoroPricingState::RoroPricingState(std::shared_ptr<const Game> game)
    : State(game), parent_game_(static_cast<const RoroPricingGame&>(*game)) {}

Player RoroPricingState::CurrentPlayer() const {
  return terminal_ ? kTerminalPlayerId : current_player_;
}

std::vector<Action> RoroPricingState::LegalActions() const {
  if (terminal_) return {};
  const int num_actions =
      static_cast<int>(parent_game_.action_grid(current_player_).size());
  std::vector<Action> actions;
  actions.reserve(num_actions);
  for (Action action = 0; action < num_actions; ++action) {
    actions.push_back(action);
  }
  return actions;
}

std::string RoroPricingState::ActionToString(Player player,
                                             Action action_id) const {
  return parent_game_.ActionToString(player, action_id);
}

void RoroPricingState::DoApplyAction(Action action_id) {
  SPIEL_CHECK_FALSE(terminal_);
  const auto& action_grid = parent_game_.action_grid(current_player_);
  SPIEL_CHECK_GE(action_id, 0);
  SPIEL_CHECK_LT(action_id, static_cast<int>(action_grid.size()));
  selected_action_ids_[current_player_] = action_id;

  if (current_player_ == 0) {
    current_player_ = 1;
    return;
  }

  const ActionSpec& roro_action =
      parent_game_.action_grid(0)[selected_action_ids_[0]];
  const ActionSpec& road_action =
      parent_game_.action_grid(1)[selected_action_ids_[1]];
  returns_ = parent_game_.EvaluateActions(roro_action, road_action);
  terminal_ = true;
}

std::vector<double> RoroPricingState::Returns() const {
  return {returns_[0], returns_[1]};
}

std::string RoroPricingState::ToString() const {
  std::string result = absl::StrCat("Current player: ", PlayerName(CurrentPlayer()));
  for (Player player = 0; player < kNumPlayers; ++player) {
    absl::StrAppend(&result, "\nP", player, " (", PlayerName(player), "): ");
    if (selected_action_ids_[player] < 0) {
      absl::StrAppend(&result, "pending");
    } else {
      absl::StrAppend(
          &result,
          FormatAction(parent_game_.action_grid(player)[selected_action_ids_[player]]));
    }
  }
  if (terminal_) {
    absl::StrAppend(&result, "\nReturns: [", FormatValue(returns_[0]), ", ",
                    FormatValue(returns_[1]), "]");
  }
  return result;
}

std::string RoroPricingState::InformationStateString(Player player) const {
  SPIEL_CHECK_GE(player, 0);
  SPIEL_CHECK_LT(player, num_players_);
  return ToString();
}

std::string RoroPricingState::ObservationString(Player player) const {
  SPIEL_CHECK_GE(player, 0);
  SPIEL_CHECK_LT(player, num_players_);
  return ToString();
}

std::unique_ptr<State> RoroPricingState::Clone() const {
  return std::unique_ptr<State>(new RoroPricingState(*this));
}

RoroPricingGame::RoroPricingGame(const GameParameters& params)
    : Game(kGameType, params),
      action_grids_({
          BuildActionGrid(
              BuildAxis("roro_price",
                        GetDoubleParameter(params, "roro_price_min",
                                           kDefaultPriceMin),
                        GetDoubleParameter(params, "roro_price_max",
                                           kDefaultPriceMax),
                        GetDoubleParameter(params, "roro_price_step",
                                           kDefaultPriceStep)),
              BuildAxis("roro_frequency",
                        GetDoubleParameter(params, "roro_frequency_min",
                                           kDefaultFrequencyMin),
                        GetDoubleParameter(params, "roro_frequency_max",
                                           kDefaultFrequencyMax),
                        GetDoubleParameter(params, "roro_frequency_step",
                                           kDefaultFrequencyStep))),
          BuildActionGrid(
              BuildAxis("road_price",
                        GetDoubleParameter(params, "road_price_min",
                                           kDefaultPriceMin),
                        GetDoubleParameter(params, "road_price_max",
                                           kDefaultPriceMax),
                        GetDoubleParameter(params, "road_price_step",
                                           kDefaultPriceStep)),
              BuildAxis("road_frequency",
                        GetDoubleParameter(params, "road_frequency_min",
                                           kDefaultFrequencyMin),
                        GetDoubleParameter(params, "road_frequency_max",
                                           kDefaultFrequencyMax),
                        GetDoubleParameter(params, "road_frequency_step",
                                           kDefaultFrequencyStep)))}),
      base_utilities_(
          {{GetDoubleParameter(params, "roro_base_utility", kDefaultBaseUtility),
            GetDoubleParameter(params, "road_base_utility", kDefaultBaseUtility)}}),
      marginal_costs_(
          {{GetDoubleParameter(params, "roro_marginal_cost", kDefaultMarginalCost),
            GetDoubleParameter(params, "road_marginal_cost", kDefaultMarginalCost)}}),
      frequency_costs_(
          {{GetDoubleParameter(params, "roro_frequency_cost", kDefaultFrequencyCost),
            GetDoubleParameter(params, "road_frequency_cost", kDefaultFrequencyCost)}}),
      total_market_demand_(
          GetDoubleParameter(params, "total_market_demand",
                             kDefaultTotalMarketDemand)),
      outside_option_utility_(GetDoubleParameter(
          params, "outside_option_utility", kDefaultOutsideOptionUtility)),
      price_sensitivity_(
          GetDoubleParameter(params, "price_sensitivity",
                             kDefaultPriceSensitivity)),
      frequency_sensitivity_(GetDoubleParameter(
          params, "frequency_sensitivity", kDefaultFrequencySensitivity)),
      roro_transit_time_(
          GetDoubleParameter(params, "roro_transit_time", kRoroTransitTime)),
      road_transit_time_(
          GetDoubleParameter(params, "road_transit_time", kRoadTransitTime)),
      roro_waiting_coeff_(
          GetDoubleParameter(params, "roro_waiting_coeff", kDefaultWaitingCoeff)),
      road_waiting_coeff_(
          GetDoubleParameter(params, "road_waiting_coeff", kDefaultWaitingCoeff)),
      shock_stddev_(GetDoubleParameter(params, "shock_stddev",
                                       kDefaultShockStddev)),
      num_saa_draws_(ParameterValue<int>("num_saa_draws")),
      random_seed_(ParameterValue<int>("random_seed")),
      num_distinct_actions_(static_cast<int>(
          std::max(action_grids_[0].size(), action_grids_[1].size()))),
      max_abs_return_bound_(0.0) {
  SPIEL_CHECK_GT(total_market_demand_, 0.0);
  SPIEL_CHECK_GE(num_saa_draws_, 1);
  SPIEL_CHECK_GE(shock_stddev_, 0.0);

  std::mt19937 rng(random_seed_);
  std::normal_distribution<double> standard_normal(0.0, 1.0);

  const auto sample_positive_scale = [&](double sigma) {
    if (sigma <= 0.0) return 1.0;
    return std::max(kMinPositive, 1.0 + sigma * standard_normal(rng));
  };

  // Explicit per-mode preference parameters (used when explicit_betas > 0.5).
  const bool explicit_betas =
      GetDoubleParameter(params, "explicit_betas", 0.0) > 0.5;
  const double bp_roro_base = GetDoubleParameter(params, "beta_price_roro", 0.0);
  const double bt_roro_base = GetDoubleParameter(params, "beta_time_roro", 0.0);
  const double bp_road_base = GetDoubleParameter(params, "beta_price_road", 0.0);
  const double bt_road_base = GetDoubleParameter(params, "beta_time_road", 0.0);
  const double asc_roro_base = GetDoubleParameter(params, "asc_roro", 0.0);

  scenario_draws_.reserve(num_saa_draws_);
  for (int i = 0; i < num_saa_draws_; ++i) {
    ScenarioDraw draw;

    if (explicit_betas) {
      // Distinct sea/road sensitivities from the instance (shocked when shock_stddev>0).
      draw.beta_price_roro =
          std::max(kMinPositive, bp_roro_base * sample_positive_scale(shock_stddev_));
      draw.beta_time_roro =
          std::max(kMinPositive, bt_roro_base * sample_positive_scale(shock_stddev_));
      draw.beta_price_road =
          std::max(kMinPositive, bp_road_base * sample_positive_scale(shock_stddev_));
      draw.beta_time_road =
          std::max(kMinPositive, bt_road_base * sample_positive_scale(shock_stddev_));
      draw.asc_roro = asc_roro_base + shock_stddev_ * standard_normal(rng);
    } else {
      // Legacy toy path: both modes share price_sensitivity / frequency_sensitivity.
      draw.beta_price_roro =
          std::max(kMinPositive, price_sensitivity_ * sample_positive_scale(shock_stddev_));
      draw.beta_time_roro = std::max(
          kMinPositive, frequency_sensitivity_ * sample_positive_scale(shock_stddev_));
      draw.beta_price_road =
          std::max(kMinPositive, price_sensitivity_ * sample_positive_scale(shock_stddev_));
      draw.beta_time_road = std::max(
          kMinPositive, frequency_sensitivity_ * sample_positive_scale(shock_stddev_));
      draw.asc_roro = (base_utilities_[0] - base_utilities_[1]) +
                      shock_stddev_ * standard_normal(rng);
    }
    draw.demand_multiplier =
        std::max(0.05, 1.0 + shock_stddev_ * standard_normal(rng));
    draw.marginal_cost_roro =
        std::max(kMinPositive,
                 marginal_costs_[0] * sample_positive_scale(shock_stddev_));
    draw.marginal_cost_road =
        std::max(kMinPositive,
                 marginal_costs_[1] * sample_positive_scale(shock_stddev_));

    scenario_draws_.push_back(draw);
  }

  double max_demand_multiplier = 1.0;
  double max_roro_cost = marginal_costs_[0];
  double max_road_cost = marginal_costs_[1];
  for (const ScenarioDraw& draw : scenario_draws_) {
    max_demand_multiplier =
        std::max(max_demand_multiplier, draw.demand_multiplier);
    max_roro_cost = std::max(max_roro_cost, draw.marginal_cost_roro);
    max_road_cost = std::max(max_road_cost, draw.marginal_cost_road);
  }

  const double demand_upper = total_market_demand_ * max_demand_multiplier;
  max_abs_return_bound_ =
      std::max(MaxAbsReturnBound(action_grids_[0], max_roro_cost,
                                 frequency_costs_[0], demand_upper),
               MaxAbsReturnBound(action_grids_[1], max_road_cost,
                                 frequency_costs_[1], demand_upper));
}

std::string RoroPricingGame::ActionToString(Player player,
                                            Action action_id) const {
  SPIEL_CHECK_GE(player, 0);
  SPIEL_CHECK_LT(player, kNumPlayers);
  const auto& grid = action_grids_[player];
  SPIEL_CHECK_GE(action_id, 0);
  SPIEL_CHECK_LT(action_id, static_cast<int>(grid.size()));
  return absl::StrCat(PlayerName(player), " -> ", FormatAction(grid[action_id]));
}

std::array<double, kNumPlayers> RoroPricingGame::EvaluateActions(
    const ActionSpec& roro_action, const ActionSpec& road_action) const {
  std::array<double, kNumPlayers> total_returns{{0.0, 0.0}};
  for (const ScenarioDraw& draw : scenario_draws_) {
  const std::array<double, kNumPlayers> draw_returns =
    EvaluateActionsForDraw(roro_action, road_action, draw);
  total_returns[0] += draw_returns[0];
  total_returns[1] += draw_returns[1];
  }

  for (double& value : total_returns) {
  value /= static_cast<double>(scenario_draws_.size());
  }
  return total_returns;
}

std::array<double, kNumPlayers> RoroPricingGame::EvaluateActionsForDraw(
  const ActionSpec& roro_action, const ActionSpec& road_action,
  const ScenarioDraw& draw) const {
  const double roro_waiting_time =
    roro_waiting_coeff_ / std::max(roro_action.frequency, kMinPositive);
  const double road_waiting_time =
    road_waiting_coeff_ / std::max(road_action.frequency, kMinPositive);

  const double roro_utility =
    draw.asc_roro - draw.beta_price_roro * roro_action.price -
    draw.beta_time_roro * (roro_transit_time_ + roro_waiting_time);
  const double road_utility =
    -draw.beta_price_road * road_action.price -
    draw.beta_time_road * (road_transit_time_ + road_waiting_time);

  const std::array<double, 3> shares =
    DemandShares(roro_utility, road_utility, outside_option_utility_);
  const double draw_demand = total_market_demand_ * draw.demand_multiplier;
  const double roro_demand = draw_demand * shares[0];
  const double road_demand = draw_demand * shares[1];

  std::array<double, kNumPlayers> total_returns{{0.0, 0.0}};
  total_returns[0] =
    (roro_action.price - draw.marginal_cost_roro) * roro_demand -
    frequency_costs_[0] * roro_action.frequency;
  total_returns[1] =
    (road_action.price - draw.marginal_cost_road) * road_demand -
    frequency_costs_[1] * road_action.frequency;
  return total_returns;
}

}  // namespace roro_pricing
}  // namespace open_spiel
