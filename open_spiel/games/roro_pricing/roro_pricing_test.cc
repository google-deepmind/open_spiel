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

#include <cmath>
#include <memory>

#include "open_spiel/spiel.h"
#include "open_spiel/tests/basic_tests.h"

namespace open_spiel {
namespace roro_pricing {
namespace {

namespace testing = open_spiel::testing;

void BasicRoroPricingTests() {
  testing::LoadGameTest("roro_pricing");
  testing::NoChanceOutcomesTest(*LoadGame("roro_pricing"));
  testing::RandomSimTest(*LoadGame("roro_pricing"), 20);
}

void DeterministicPayoffTest() {
  std::shared_ptr<const Game> game = LoadGame(
      "roro_pricing(roro_price_min=10.0,roro_price_max=20.0,"
      "roro_price_step=10.0,roro_frequency_min=1.0,"
      "roro_frequency_max=1.0,roro_frequency_step=1.0,"
      "road_price_min=10.0,road_price_max=20.0,road_price_step=10.0,"
      "road_frequency_min=1.0,road_frequency_max=1.0,"
      "road_frequency_step=1.0,total_market_demand=1.0,"
      "roro_base_utility=0.0,road_base_utility=0.0,"
      "outside_option_utility=-1000.0,price_sensitivity=0.0,"
      "frequency_sensitivity=0.0,roro_marginal_cost=0.0,"
      "road_marginal_cost=0.0,roro_frequency_cost=0.0,"
      "road_frequency_cost=0.0,shock_stddev=0.0,"
      "num_saa_draws=1,random_seed=7)");

  std::unique_ptr<State> state = game->NewInitialState();
  SPIEL_CHECK_EQ(state->LegalActions().size(), 2);
  state->ApplyAction(1);
  SPIEL_CHECK_EQ(state->CurrentPlayer(), 1);
  SPIEL_CHECK_EQ(state->LegalActions().size(), 2);
  state->ApplyAction(0);
  SPIEL_CHECK_TRUE(state->IsTerminal());
  SPIEL_CHECK_TRUE(std::abs(state->PlayerReturn(0) - 10.0) < 1e-3);
  SPIEL_CHECK_TRUE(std::abs(state->PlayerReturn(1) - 5.0) < 1e-3);
}

void SAAReproducibilityTest() {
  const std::string game_string_seed_17 =
      "roro_pricing(roro_price_min=10.0,roro_price_max=10.0,"
      "roro_price_step=10.0,roro_frequency_min=1.0,"
      "roro_frequency_max=1.0,roro_frequency_step=1.0,"
      "road_price_min=10.0,road_price_max=10.0,road_price_step=10.0,"
      "road_frequency_min=1.0,road_frequency_max=1.0,"
      "road_frequency_step=1.0,total_market_demand=100.0,"
      "roro_base_utility=2.0,road_base_utility=2.0,"
      "outside_option_utility=0.0,price_sensitivity=0.05,"
      "frequency_sensitivity=0.5,roro_marginal_cost=1.0,"
      "road_marginal_cost=1.0,roro_frequency_cost=1.0,"
      "road_frequency_cost=1.0,shock_stddev=1.0,"
      "num_saa_draws=4,random_seed=17)";
  const std::string game_string_seed_18 =
      "roro_pricing(roro_price_min=10.0,roro_price_max=10.0,"
      "roro_price_step=10.0,roro_frequency_min=1.0,"
      "roro_frequency_max=1.0,roro_frequency_step=1.0,"
      "road_price_min=10.0,road_price_max=10.0,road_price_step=10.0,"
      "road_frequency_min=1.0,road_frequency_max=1.0,"
      "road_frequency_step=1.0,total_market_demand=100.0,"
      "roro_base_utility=2.0,road_base_utility=2.0,"
      "outside_option_utility=0.0,price_sensitivity=0.05,"
      "frequency_sensitivity=0.5,roro_marginal_cost=1.0,"
      "road_marginal_cost=1.0,roro_frequency_cost=1.0,"
      "road_frequency_cost=1.0,shock_stddev=1.0,"
      "num_saa_draws=4,random_seed=18)";
  std::shared_ptr<const Game> game_a = LoadGame(game_string_seed_17);
  std::shared_ptr<const Game> game_b = LoadGame(game_string_seed_17);
  std::shared_ptr<const Game> game_c = LoadGame(game_string_seed_18);

  const auto& roro_game_a = static_cast<const RoroPricingGame&>(*game_a);
  const auto& roro_game_b = static_cast<const RoroPricingGame&>(*game_b);
  const auto& roro_game_c = static_cast<const RoroPricingGame&>(*game_c);

  SPIEL_CHECK_EQ(roro_game_a.num_saa_draws(), 4);
  SPIEL_CHECK_EQ(roro_game_b.num_saa_draws(), 4);
  SPIEL_CHECK_EQ(roro_game_a.random_seed(), 17);
  SPIEL_CHECK_EQ(roro_game_b.random_seed(), 17);
  SPIEL_CHECK_EQ(roro_game_c.random_seed(), 18);

  const auto& draws_a = roro_game_a.scenario_draws();
  const auto& draws_b = roro_game_b.scenario_draws();
  const auto& draws_c = roro_game_c.scenario_draws();
  SPIEL_CHECK_EQ(draws_a.size(), draws_b.size());
  SPIEL_CHECK_EQ(draws_a.size(), draws_c.size());

  for (int i = 0; i < static_cast<int>(draws_a.size()); ++i) {
    SPIEL_CHECK_FLOAT_EQ(draws_a[i].beta_price_roro, draws_b[i].beta_price_roro);
    SPIEL_CHECK_FLOAT_EQ(draws_a[i].beta_time_roro, draws_b[i].beta_time_roro);
    SPIEL_CHECK_FLOAT_EQ(draws_a[i].beta_price_road, draws_b[i].beta_price_road);
    SPIEL_CHECK_FLOAT_EQ(draws_a[i].beta_time_road, draws_b[i].beta_time_road);
    SPIEL_CHECK_FLOAT_EQ(draws_a[i].asc_roro, draws_b[i].asc_roro);
    SPIEL_CHECK_FLOAT_EQ(draws_a[i].demand_multiplier, draws_b[i].demand_multiplier);
    SPIEL_CHECK_FLOAT_EQ(draws_a[i].marginal_cost_roro,
                         draws_b[i].marginal_cost_roro);
    SPIEL_CHECK_FLOAT_EQ(draws_a[i].marginal_cost_road,
                         draws_b[i].marginal_cost_road);
  }

  bool any_draw_diff = false;
  for (int i = 0; i < static_cast<int>(draws_a.size()); ++i) {
    const double diff =
        std::abs(draws_a[i].beta_price_roro - draws_c[i].beta_price_roro) +
        std::abs(draws_a[i].asc_roro - draws_c[i].asc_roro) +
        std::abs(draws_a[i].demand_multiplier - draws_c[i].demand_multiplier);
    if (diff > 1e-12) {
      any_draw_diff = true;
      break;
    }
  }
  SPIEL_CHECK_TRUE(any_draw_diff);

  std::unique_ptr<State> state_a = game_a->NewInitialState();
  std::unique_ptr<State> state_b = game_b->NewInitialState();
  std::unique_ptr<State> state_c = game_c->NewInitialState();
  state_a->ApplyAction(0);
  state_a->ApplyAction(0);
  state_b->ApplyAction(0);
  state_b->ApplyAction(0);
  state_c->ApplyAction(0);
  state_c->ApplyAction(0);
  SPIEL_CHECK_FLOAT_EQ(state_a->PlayerReturn(0), state_b->PlayerReturn(0));
  SPIEL_CHECK_FLOAT_EQ(state_a->PlayerReturn(1), state_b->PlayerReturn(1));

  const bool same_payoff_as_other_seed =
      std::abs(state_a->PlayerReturn(0) - state_c->PlayerReturn(0)) < 1e-12 &&
      std::abs(state_a->PlayerReturn(1) - state_c->PlayerReturn(1)) < 1e-12;
  SPIEL_CHECK_FALSE(same_payoff_as_other_seed);
}

}  // namespace
}  // namespace roro_pricing
}  // namespace open_spiel

int main(int argc, char** argv) {
  open_spiel::roro_pricing::BasicRoroPricingTests();
  open_spiel::roro_pricing::DeterministicPayoffTest();
  open_spiel::roro_pricing::SAAReproducibilityTest();
}
