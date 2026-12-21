// Copyright 2021 DeepMind Technologies Limited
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

#include "open_spiel/spiel.h"

#include <algorithm>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/str_cat.h"
#include "nlohmann/json.hpp"
#include "nlohmann/json_fwd.hpp"
#include "open_spiel/game_parameters.h"
#include "open_spiel/policy.h"
#include "open_spiel/utils/nlohmann_json.h"  // IWYU pragma: keep
#include "open_spiel/simultaneous_move_game.h"
#include "open_spiel/spiel_globals.h"
#include "open_spiel/spiel_utils.h"
#include "open_spiel/tests/basic_tests.h"

namespace open_spiel {

// Defined in spiel_utils.cc, restored after a test installs its own handler.
void SpielDefaultErrorHandler(const std::string& error_msg);

namespace testing {
namespace {

void GeneralTests() {
  // Number of supported games should be > 0.
  std::vector<std::string> game_names = RegisteredGames();
  SPIEL_CHECK_GT(game_names.size(), 0);
}

void KuhnTests() {
  // Default params (2 players)
  RandomSimTest(*LoadGame("kuhn_poker"), /*num_sims=*/100);

  // More than two players.
  for (Player players = 3; players <= 5; players++) {
    RandomSimTest(
        *LoadGame("kuhn_poker", {{"players", GameParameter(players)}}),
        /*num_sims=*/100);
  }
}

void GameEqualityTests() {
  // 2 players is the default in kuhn poker.
  SPIEL_CHECK_TRUE(
      *LoadGame("kuhn_poker") == *LoadGame("kuhn_poker(players=2)"));
  SPIEL_CHECK_FALSE(
      *LoadGame("kuhn_poker") == *LoadGame("kuhn_poker(players=3)"));
}

void TicTacToeTests() {
  auto tic_tac_toe = LoadGame("tic_tac_toe");
  NoChanceOutcomesTest(*tic_tac_toe);
  RandomSimTest(*tic_tac_toe, /*num_sims=*/100);
}

// Dummy game to test flat joint action logic.
class FlatJointActionTestGame : public SimMoveGame {
 public:
  explicit FlatJointActionTestGame(const GameParameters& params)
      : SimMoveGame(GameType{}, params) {}
  int NumDistinctActions() const override { return 8; }
  std::unique_ptr<State> NewInitialState() const override { return nullptr; }
  int MaxChanceOutcomes() const override { return 4; }
  int NumPlayers() const override { return 3; }
  double MinUtility() const override { return -10; }
  double MaxUtility() const override { return 10; }
  std::vector<int> InformationStateTensorShape() const override { return {}; }
  int MaxGameLength() const override { return 1; }
  int MaxChanceNodesInHistory() const override { return 0; }
};

// Dummy state to test flat joint action logic.
class FlatJointActionTestState : public SimMoveState {
 public:
  FlatJointActionTestState()
      : SimMoveState(std::shared_ptr<const FlatJointActionTestGame>(
            new FlatJointActionTestGame({}))) {}
  const std::vector<Action>& JointAction() const { return joint_action_; }
  std::vector<Action> LegalActions(Player player) const override {
    if (player == kSimultaneousPlayerId) return LegalFlatJointActions();
    switch (player) {
      case 0:
        return {2, 4, 6};
      case 1:
        return {1, 3, 5};
      case 2:
        return {0, 100};
    }
    SpielFatalError("Invalid player id");
  }
  Player CurrentPlayer() const override { return kSimultaneousPlayerId; }
  std::string ActionToString(Player player, Action action_id) const override {
    if (player == kSimultaneousPlayerId)
      return FlatJointActionToString(action_id);
    return absl::StrCat("(p=", player, ",a=", action_id, ")");
  }
  std::string ToString() const override { return ""; }
  bool IsTerminal() const override { return false; }
  std::vector<double> Returns() const override { return {}; }
  std::unique_ptr<State> Clone() const override { return nullptr; }

 protected:
  void DoApplyActions(const std::vector<Action>& actions) override {
    joint_action_ = actions;
  }

 protected:
  std::vector<Action> joint_action_;
};

void FlatJointactionTest() {
  FlatJointActionTestState state;
  auto legal_flat_joint_actions = state.LegalActions(kSimultaneousPlayerId);
  SPIEL_CHECK_EQ(legal_flat_joint_actions.size(), 18);
  for (int i = 0; i < 18; ++i) {
    std::cerr << "Joint action " << i << " expands to "
              << state.ActionToString(kSimultaneousPlayerId, i) << std ::endl;
  }
  // Last-but-one joint action --> last action for everyone except p0 (which
  // takes its last-but-one action).
  SPIEL_CHECK_EQ(state.ActionToString(kSimultaneousPlayerId, 16),
                 "[(p=0,a=4), (p=1,a=5), (p=2,a=100)]");
  state.ApplyAction(16);
  std::vector<Action> expected_joint_action{4, 5, 100};
  SPIEL_CHECK_EQ(state.JointAction(), expected_joint_action);
}

using PolicyGenerator = std::function<TabularPolicy(const Game& game)>;

void PolicyTest() {
  auto random_policy_default_seed = [](const Game& game) {
    return GetRandomPolicy(game);
  };
  auto flat_dirichlet_policy_default_seed = [](const Game& game) {
    return GetFlatDirichletPolicy(game);
  };
  std::vector<PolicyGenerator> policy_generators = {
      GetUniformPolicy, random_policy_default_seed, GetFirstActionPolicy,
      flat_dirichlet_policy_default_seed,
  };

  // For some reason, this can't seem to be brace-initialized, so instead we use
  // push_back.
  std::unique_ptr<Policy> uniform_policy = std::make_unique<UniformPolicy>();
  for (const std::string& game_name :
       {"leduc_poker", "kuhn_poker", "liars_dice"}) {
    std::shared_ptr<const Game> game = LoadGame(game_name);
    for (const auto& policy_generator : policy_generators) {
      TestEveryInfostateInPolicy(policy_generator, *game);
      TestPoliciesCanPlay(policy_generator, *game);
    }
    TestPoliciesCanPlay(*uniform_policy, *game);
  }
}

void LeducPokerDeserializeTest() {
  // Example Leduc state: player 1 gets the 0th card, player 2 gets the 3rd card
  // and the first two actions are: check, check.
  std::string serialized_game_and_state =
      "# Automatically generated by OpenSpiel SerializeGameAndState\n"
      "[Meta]\n"
      "Version: 1\n"
      "\n"
      "[Game]\n"
      "leduc_poker()\n"
      "[State]\n"
      "0\n"  // first chance event (deal to first player)
      "3\n"  // second chance event (deal to second player)
      "1\n"  // check
      "1\n"  // check
      "\n";

  std::pair<std::shared_ptr<const Game>, std::unique_ptr<State>>
      game_and_state =
          open_spiel::DeserializeGameAndState(serialized_game_and_state);

  // Should be at round 2 deal (chance node).
  SPIEL_CHECK_TRUE(game_and_state.second->IsChanceNode());

  // Check that the game got deserialized properly.
  SPIEL_CHECK_EQ(game_and_state.first->ToString(),
                 LoadGame("leduc_poker")->ToString());

  // And now check that serializing this game and state gives the same string as
  // above.
  SPIEL_CHECK_EQ(
      SerializeGameAndState(*game_and_state.first, *game_and_state.second),
      serialized_game_and_state);
}

void ThrowingErrorHandler(const std::string& error_msg) {
  throw std::runtime_error(error_msg);
}

// Returns true if deserializing the given action lines fails with a Spiel
// error. The lines are the [State] section of a serialized game and state.
bool DeserializationFails(const std::string& game_string,
                          const std::string& state_lines) {
  const std::string serialized =
      absl::StrCat("[Meta]\nVersion: 1\n\n[Game]\n", game_string,
                   "\n[State]\n", state_lines, "\n");
  SetErrorHandler(ThrowingErrorHandler);
  bool failed = false;
  try {
    DeserializeGameAndState(serialized);
  } catch (const std::runtime_error&) {
    failed = true;
  }
  SetErrorHandler(SpielDefaultErrorHandler);
  return failed;
}

// Actions that are not legal must be rejected when a state is deserialized,
// rather than being applied (which reads or writes out of bounds).
void DeserializeIllegalActionTest() {
  SPIEL_CHECK_TRUE(DeserializationFails("kuhn_poker()", "5"));
  SPIEL_CHECK_TRUE(DeserializationFails("tic_tac_toe()", "4673"));
  SPIEL_CHECK_TRUE(DeserializationFails("connect_four()", "2147483647"));
  SPIEL_CHECK_TRUE(DeserializationFails("bargaining()", "999999"));
  SPIEL_CHECK_TRUE(DeserializationFails("chess()", "99999"));
  // Simultaneous move node: the second player's action is out of range.
  SPIEL_CHECK_TRUE(DeserializationFails("matrix_pd()", "0\n7"));
  // Legal actions still deserialize.
  SPIEL_CHECK_FALSE(DeserializationFails("kuhn_poker()", "0\n1"));
  SPIEL_CHECK_FALSE(DeserializationFails("matrix_pd()", "0\n1"));
}

void GameParametersTest() {
  // Basic types
  SPIEL_CHECK_TRUE(GameParameter(1).has_int_value());
  SPIEL_CHECK_TRUE(GameParameter(1.0).has_double_value());
  SPIEL_CHECK_TRUE(GameParameter(true).has_bool_value());
  SPIEL_CHECK_TRUE(GameParameter(std::string("1")).has_string_value());
  SPIEL_CHECK_TRUE(GameParameter("1").has_string_value());  // See issue #380.

  // Writing to string
  SPIEL_CHECK_EQ(GameParameter("1").ToString(), "1");
  SPIEL_CHECK_EQ(GameParameter(1).ToString(), "1");
  // -- Currently we serialize doubles with 10 digits after the point.
  SPIEL_CHECK_EQ(GameParameter(1.0).ToString(), "1.0");
  SPIEL_CHECK_EQ(GameParameter(1.).ToString(), "1.0");
  SPIEL_CHECK_EQ(GameParameter(1.5).ToString(), "1.5");
  SPIEL_CHECK_EQ(GameParameter(001.0485760000).ToString(), "1.048576");
  SPIEL_CHECK_EQ(GameParameter(1e-9).ToString(), "0.000000001");

  // Parsing from string
  //
  // XXX: Game parameter parsing from string is a bit quirky at the
  //     moment. For example, the strings "+" or "-" make the parser
  //     throw since the parses eagerly tries to parse those as integers and
  //     passes them to std::stoi.
  //
  //     Similarly, "." would be parsed using std::stod with a similar outcome.
  //
  //     Doubles must contain a point . inside, or they would be parsed as
  //     integer, and exponential notation is not allowed for now.
  //
  //     Leading or trailing whitespace is not stripped before parsing, so " 1"
  //     would be parsed as a string instead of an integer.
  //
  //     See also: #382.
  //
  //
  // The next few tests are not always intended to check the long term desired
  // behavior, but rather that no accidental regression is introduced in the
  // current behavior.

  // -- Quirks
  // TODO: find a way to test the failures. These four fail (on purpose).
  // GameParameterFromString("+");
  // GameParameterFromString("---");
  // GameParameterFromString(".");
  // GameParameterFromString("...");
  SPIEL_CHECK_TRUE(GameParameterFromString("1.2e-1").has_string_value());

  // -- Whitespace related
  SPIEL_CHECK_TRUE(GameParameterFromString(" 1").has_string_value());
  SPIEL_CHECK_TRUE(GameParameterFromString("1 ").has_string_value());

  // -- Intended behavior
  SPIEL_CHECK_TRUE(GameParameterFromString("true").has_bool_value());
  SPIEL_CHECK_TRUE(GameParameterFromString("True").has_bool_value());
  SPIEL_CHECK_TRUE(GameParameterFromString("false").has_bool_value());
  SPIEL_CHECK_TRUE(GameParameterFromString("False").has_bool_value());
  SPIEL_CHECK_TRUE(GameParameterFromString("1").has_int_value());
  SPIEL_CHECK_TRUE(GameParameterFromString("1.0").has_double_value());
  SPIEL_CHECK_TRUE(GameParameterFromString("1. 0").has_string_value());

  // Tests for GameParametersFromString
  // Empty string
  auto params = GameParametersFromString("");
  SPIEL_CHECK_TRUE(params.empty());

  // Bare name
  params = GameParametersFromString("game_one");
  SPIEL_CHECK_EQ(params.size(), 1);
  SPIEL_CHECK_EQ(params["name"].string_value(), "game_one");

  // Name with empty list
  params = GameParametersFromString("game_two()");
  SPIEL_CHECK_EQ(params.size(), 1);
  SPIEL_CHECK_EQ(params["name"].string_value(), "game_two");

  // Single string parameter
  params = GameParametersFromString("game_three(foo=bar)");
  SPIEL_CHECK_EQ(params.size(), 2);
  SPIEL_CHECK_EQ(params["name"].string_value(), "game_three");
  SPIEL_CHECK_EQ(params["foo"].string_value(), "bar");

  // Every type of parameter
  params = GameParametersFromString(
      "game_four(str=strval,int=42,float=-1.2,game1=nested(),"
      "game2=nested2(param=val),bool1=True,bool2=False)");
  SPIEL_CHECK_EQ(params.size(), 8);
  SPIEL_CHECK_EQ(params["name"].string_value(), "game_four");
  SPIEL_CHECK_EQ(params["str"].string_value(), "strval");
  SPIEL_CHECK_EQ(params["int"].int_value(), 42);
  SPIEL_CHECK_EQ(params["float"].double_value(), -1.2);
  SPIEL_CHECK_EQ(params["bool1"].bool_value(), true);
  SPIEL_CHECK_EQ(params["bool2"].bool_value(), false);

  auto game1 = params["game1"].game_value();
  SPIEL_CHECK_EQ(game1.size(), 1);
  SPIEL_CHECK_EQ(game1["name"].string_value(), "nested");

  auto game2 = params["game2"].game_value();
  SPIEL_CHECK_EQ(game2.size(), 2);
  SPIEL_CHECK_EQ(game2["name"].string_value(), "nested2");
  SPIEL_CHECK_EQ(game2["param"].string_value(), "val");
}

void PolicySerializationTest() {
  // Check empty tabular policy
  auto policy = std::make_unique<TabularPolicy>();
  std::shared_ptr<Policy> deserialized_policy =
      DeserializePolicy(policy->Serialize());
  auto deserialized =
      std::static_pointer_cast<TabularPolicy>(deserialized_policy);
  SPIEL_CHECK_EQ(policy->PolicyTable().size(), 0);
  SPIEL_CHECK_EQ(deserialized->PolicyTable().size(), 0);

  // Check non-empty tabular policy
  auto game = LoadGame("tic_tac_toe");
  policy = std::make_unique<TabularPolicy>(*game);
  deserialized_policy = DeserializePolicy(policy->Serialize(6));
  deserialized = std::static_pointer_cast<TabularPolicy>(deserialized_policy);
  SPIEL_CHECK_EQ(policy->PolicyTable().size(),
                 deserialized->PolicyTable().size());
  for (const auto& [info_state, policy] : policy->PolicyTable()) {
    for (int i = 0; i < policy.size(); i++) {
      auto original_val = policy.at(i);
      auto deserialized_val = deserialized->PolicyTable().at(info_state).at(i);
      SPIEL_CHECK_EQ(original_val.first, deserialized_val.first);
      SPIEL_CHECK_FLOAT_NEAR(original_val.second, deserialized_val.second,
                             1e-6);
    }
  }

  // Check uniform policy
  DeserializePolicy(std::make_unique<UniformPolicy>()->Serialize());
}

void ConcreteGamesTest() {
  // Note: not intended to be an exhaustive list.
  std::vector<std::string> non_concrete_game_names = {
      "add_noise",     "cached_tree",
      "coop_to_1p",    "efg_game",
      "misere",        "normal_form_extensive_game",
      "repeated_game", "restricted_nash_response",
      "start_at",      "turn_based_simultaneous_game",
      "zero_sum"};
  std::vector<GameType> concrete_game_types =
      GameRegisterer::RegisteredConcreteGames();
  SPIEL_CHECK_GT(concrete_game_types.size(), 0);
  for (const auto& game_type : concrete_game_types) {
    std::cout << "Loading game: " << game_type.short_name << std::endl;
    SPIEL_CHECK_TRUE(game_type.is_concrete);
    auto iter = std::find(non_concrete_game_names.begin(),
                          non_concrete_game_names.end(), game_type.short_name);
    SPIEL_CHECK_TRUE(iter == non_concrete_game_names.end());
  }
}

void PlayerIdToStringTest() {
  SPIEL_CHECK_EQ(DefaultPlayerString(0), "Player_0");
  SPIEL_CHECK_EQ(DefaultPlayerString(1), "Player_1");
  SPIEL_CHECK_EQ(DefaultPlayerString(10), "Player_10");
  SPIEL_CHECK_EQ(DefaultPlayerString(kChancePlayerId), "Chance");
  SPIEL_CHECK_EQ(DefaultPlayerString(kSimultaneousPlayerId), "Simultaneous");
  SPIEL_CHECK_EQ(DefaultPlayerString(kInvalidPlayer), "Invalid");
  SPIEL_CHECK_EQ(DefaultPlayerString(kTerminalPlayerId), "Terminal");
  SPIEL_CHECK_EQ(DefaultPlayerString(kMeanFieldPlayerId), "MeanField");
}

void GetParametersFromStringTest() {
  std::string params_str = "(betting=nolimit,bettingAbstraction=fullgame,"
      "blind=100 50,boardCards=,firstPlayer=2 1 1 1,handReaches=,maxRaises=,"
      "numBoardCards=0 3 1 1,numHoleCards=2,numPlayers=2,numRanks=13,"
      "numRounds=4,numSuits=4,potSize=0,stack=20000 20000)";
  auto params = GameParametersFromString(params_str);
  SPIEL_CHECK_EQ(params.size(), 16);  // extra one for "name"
}

struct DummyStateStruct : StateStruct {
  int x;
  std::string y;
  std::optional<std::string> z;

  DummyStateStruct() = default;
  explicit DummyStateStruct(const std::string& json_str) {
    nlohmann::json::parse(json_str).get_to(*this);
  }

  // Json serialization.
  nlohmann::json to_json_base() const override {
    nlohmann::json j = *this;
    return j;
  }

  NLOHMANN_DEFINE_TYPE_INTRUSIVE(DummyStateStruct, x, y, z);
};

void BasicStructTests() {
  DummyStateStruct s;
  s.x = 123;
  s.y = "abc";

  // Check serialization with value.
  s.z = "def";
  std::string json_str_with_val = s.ToJson();
  SPIEL_CHECK_EQ(json_str_with_val, R"({"x":123,"y":"abc","z":"def"})");

  // Check deserialization with value.
  DummyStateStruct s2(json_str_with_val);
  SPIEL_CHECK_EQ(s2.x, 123);
  SPIEL_CHECK_EQ(s2.y, "abc");
  SPIEL_CHECK_TRUE(s2.z.has_value());
  SPIEL_CHECK_EQ(s2.z.value(), "def");

  // Check serialization with nullopt.
  s.z = std::nullopt;
  std::string json_str_null = s.ToJson();
  SPIEL_CHECK_EQ(json_str_null, R"({"x":123,"y":"abc","z":null})");

  // Check deserialization with nullopt.
  DummyStateStruct s3(json_str_null);
  SPIEL_CHECK_EQ(s3.x, 123);
  SPIEL_CHECK_EQ(s3.y, "abc");
  SPIEL_CHECK_FALSE(s3.z.has_value());
}

// Note: Invalid game name and missing game_name tests are handled in Python.
void LoadGameFromJsonTest() {
  // Test basic game loading from JSON.
  {
    auto game = LoadGameFromJson(R"({"game_name": "tic_tac_toe"})");
    SPIEL_CHECK_EQ(game->GetType().short_name, "tic_tac_toe");
  }

  // Test game loading with parameters.
  {
    auto game = LoadGameFromJson(
        R"({"game_name": "connect_four", "columns": 8})");
    SPIEL_CHECK_EQ(game->GetType().short_name, "connect_four");
  }
}


}  // namespace
}  // namespace testing
}  // namespace open_spiel

int main(int argc, char** argv) {
  open_spiel::testing::GeneralTests();
  open_spiel::testing::KuhnTests();
  open_spiel::testing::GameEqualityTests();
  open_spiel::testing::TicTacToeTests();
  open_spiel::testing::FlatJointactionTest();
  open_spiel::testing::PolicyTest();
  open_spiel::testing::LeducPokerDeserializeTest();
  open_spiel::testing::DeserializeIllegalActionTest();
  open_spiel::testing::GameParametersTest();
  open_spiel::testing::PolicySerializationTest();
  open_spiel::testing::ConcreteGamesTest();
  open_spiel::testing::PlayerIdToStringTest();
  open_spiel::testing::GetParametersFromStringTest();
  open_spiel::testing::BasicStructTests();
  open_spiel::testing::LoadGameFromJsonTest();
}
