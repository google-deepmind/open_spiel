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

#include "open_spiel/games/efg_game/efg_game.h"

#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>

#include "absl/types/optional.h"
#include "open_spiel/games/efg_game/efg_game_data.h"
#include "open_spiel/spiel.h"
#include "open_spiel/spiel_utils.h"
#include "open_spiel/tests/basic_tests.h"
#include "open_spiel/utils/init.h"

namespace open_spiel {

void SpielDefaultErrorHandler(const std::string& error_msg);

namespace efg_game {
namespace {

namespace testing = open_spiel::testing;

#define EFG_PATH_PREFIX "open_spiel/games/efg_game/games/"
// Sample game from Gambit
const char* kCommasFilename = EFG_PATH_PREFIX "commas.efg";
const char* kSampleFilename = EFG_PATH_PREFIX "sample.efg";
const char* kKuhnFilename = EFG_PATH_PREFIX "kuhn_poker.efg";
const char* kLeducFilename = EFG_PATH_PREFIX "leduc_poker.efg";
const char* kSignalingFilename = EFG_PATH_PREFIX
    "signaling_vonstengel_forges_2008.efg";

// Example games from Morrill et al.
// "Hindsight and Sequential Rationality of Correlated Play"
const char* kExtendedBosFilename = EFG_PATH_PREFIX "extended_bos.efg";
const char* kExtendedMPFilename = EFG_PATH_PREFIX "extended_mp.efg";
const char* kExtendedShapleysFilename = EFG_PATH_PREFIX "extended_shapleys.efg";

std::string SingleActionChain(char node_type, int depth) {
  std::string tree = "EFG 2 R \"chain\" { \"P1\" \"P2\" }\n";
  for (int infoset = 1; infoset <= depth; ++infoset) {
    if (node_type == 'p') {
      tree += "p \"\" 1 " + std::to_string(infoset) + " { \"a\" } 0\n";
    } else {
      tree += "c \"\" 1 { \"a\" 1 } 0\n";
    }
  }
  return tree + "t \"\" 1 { 0 0 }\n";
}

struct ScopedThrowingErrorHandler {
  ScopedThrowingErrorHandler() {
    SetErrorHandler(
        [](const std::string& msg) { throw std::runtime_error(msg); });
  }
  ~ScopedThrowingErrorHandler() { SetErrorHandler(SpielDefaultErrorHandler); }
};

std::string ParseError(const std::string& tree) {
  ScopedThrowingErrorHandler handler;
  try {
    LoadEFGGame(tree);
  } catch (const std::runtime_error& e) {
    return e.what();
  }
  return "";
}

void EFGGameParseDepthTest() {
  constexpr int kMaxDepth = 1000;
  for (char node_type : {'c', 'p'}) {
    auto game = LoadEFGGame(SingleActionChain(node_type, kMaxDepth));
    SPIEL_CHECK_EQ(game->MaxGameLength(), kMaxDepth);

    // Put first a terminal, then an internal node at the first excessive depth.
    for (int depth : {kMaxDepth + 1, kMaxDepth + 2}) {
      std::string error = ParseError(SingleActionChain(node_type, depth));
      SPIEL_CHECK_NE(error.find("depth = 1001"), std::string::npos);
    }
  }
}

void EFGGameSimTestsSampleFromData() {
  std::shared_ptr<const Game> game = LoadEFGGame(GetSampleEFGData());
  SPIEL_CHECK_TRUE(game != nullptr);

  // EFG games loaded directly via string cannot be properly deserialized
  // because there is no way to pass the data back vai the game string.
  testing::RandomSimTestNoSerialize(*game, 100);
}

void EFGGameSimTestsKuhnFromData() {
  std::shared_ptr<const Game> game = LoadEFGGame(GetKuhnPokerEFGData());
  SPIEL_CHECK_TRUE(game != nullptr);
  GameType type = game->GetType();
  SPIEL_CHECK_EQ(type.dynamics, GameType::Dynamics::kSequential);
  SPIEL_CHECK_EQ(type.information,
                 GameType::Information::kImperfectInformation);
  SPIEL_CHECK_EQ(type.utility, GameType::Utility::kZeroSum);
  SPIEL_CHECK_EQ(type.chance_mode, GameType::ChanceMode::kExplicitStochastic);
  SPIEL_CHECK_EQ(game->NumDistinctActions(), 2);
  SPIEL_CHECK_EQ(game->MaxChanceOutcomes(), 3);

  // EFG games loaded directly via string cannot be properly deserialized
  // because there is no way to pass the data back vai the game string.
  testing::RandomSimTestNoSerialize(*game, 100);
}

void EFGGameSimTestsSignalingFromData() {
  std::shared_ptr<const Game> game = LoadEFGGame(GetSignalingEFGData());
  SPIEL_CHECK_TRUE(game != nullptr);
  GameType type = game->GetType();
  SPIEL_CHECK_EQ(type.dynamics, GameType::Dynamics::kSequential);
  SPIEL_CHECK_EQ(type.information,
                 GameType::Information::kImperfectInformation);
  SPIEL_CHECK_EQ(type.utility, GameType::Utility::kGeneralSum);
  SPIEL_CHECK_EQ(type.chance_mode, GameType::ChanceMode::kExplicitStochastic);
  SPIEL_CHECK_EQ(game->NumDistinctActions(), 8);
  SPIEL_CHECK_EQ(game->MaxChanceOutcomes(), 2);
  testing::RandomSimTestNoSerialize(*game, 100);
}

void EFGGameSimpleForkFromData() {
  std::shared_ptr<const Game> game = LoadEFGGame(GetSimpleForkEFGData());
  SPIEL_CHECK_TRUE(game != nullptr);

  // EFG games loaded directly via string cannot be properly deserialized
  // because there is no way to pass the data back vai the game string.
  testing::RandomSimTestNoSerialize(*game, 100);
}

void EFGGameCommasFromFile() {
  absl::optional<std::string> file = FindFile(kCommasFilename, 2);
  if (file != std::nullopt) {
    std::cout << "Found file: " << file.value() << "; running sim test.";
    std::shared_ptr<const Game> game =
        LoadGame("efg_game", {{"filename", GameParameter(file.value())}});
    SPIEL_CHECK_TRUE(game != nullptr);
    GameType type = game->GetType();
    SPIEL_CHECK_EQ(type.dynamics, GameType::Dynamics::kSequential);
    SPIEL_CHECK_EQ(type.information,
                   GameType::Information::kImperfectInformation);
    SPIEL_CHECK_EQ(type.utility, GameType::Utility::kGeneralSum);
    SPIEL_CHECK_EQ(type.chance_mode, GameType::ChanceMode::kExplicitStochastic);
    SPIEL_CHECK_EQ(game->NumDistinctActions(), 4);
    SPIEL_CHECK_EQ(game->NumPlayers(), 2);
  }
}

void EFGGameSimTestsSampleFromFile() {
  absl::optional<std::string> file = FindFile(kSampleFilename, 2);
  if (file != std::nullopt) {
    std::cout << "Found file: " << file.value() << "; running sim test.";
    std::shared_ptr<const Game> game =
        LoadGame("efg_game", {{"filename", GameParameter(file.value())}});
    SPIEL_CHECK_TRUE(game != nullptr);
    testing::RandomSimTest(*game, 100);
  }
}

void EFGGameSimTestsKuhnFromFile() {
  absl::optional<std::string> file = FindFile(kKuhnFilename, 2);
  if (file != std::nullopt) {
    std::cout << "Found file: " << file.value() << "; running sim test.";
    std::shared_ptr<const Game> game =
        LoadGame("efg_game", {{"filename", GameParameter(file.value())}});
    SPIEL_CHECK_TRUE(game != nullptr);
    GameType type = game->GetType();
    SPIEL_CHECK_EQ(type.dynamics, GameType::Dynamics::kSequential);
    SPIEL_CHECK_EQ(type.information,
                   GameType::Information::kImperfectInformation);
    SPIEL_CHECK_EQ(type.utility, GameType::Utility::kZeroSum);
    SPIEL_CHECK_EQ(type.chance_mode, GameType::ChanceMode::kExplicitStochastic);
    SPIEL_CHECK_EQ(game->NumDistinctActions(), 2);
    SPIEL_CHECK_EQ(game->MaxChanceOutcomes(), 3);
    testing::RandomSimTest(*game, 100);
  }
}

void EFGGameSimTestsLeducFromFile() {
  absl::optional<std::string> file = FindFile(kLeducFilename, 2);
  if (file != std::nullopt) {
    std::cout << "Found file: " << file.value() << "; running sim test.";
    std::shared_ptr<const Game> game =
        LoadGame("efg_game", {{"filename", GameParameter(file.value())}});
    SPIEL_CHECK_TRUE(game != nullptr);
    GameType type = game->GetType();
    SPIEL_CHECK_EQ(type.dynamics, GameType::Dynamics::kSequential);
    SPIEL_CHECK_EQ(type.information,
                   GameType::Information::kImperfectInformation);
    SPIEL_CHECK_EQ(type.utility, GameType::Utility::kZeroSum);
    SPIEL_CHECK_EQ(type.chance_mode, GameType::ChanceMode::kExplicitStochastic);
    SPIEL_CHECK_EQ(game->NumDistinctActions(), 3);
    SPIEL_CHECK_EQ(game->MaxChanceOutcomes(), 24);
    testing::RandomSimTest(*game, 100);
  }
}

void EFGGameSimTestsSignalingFromFile() {
  absl::optional<std::string> file = FindFile(kSignalingFilename, 2);
  if (file != std::nullopt) {
    std::cout << "Found file: " << file.value() << "; running sim test.";
    std::shared_ptr<const Game> game =
        LoadGame("efg_game", {{"filename", GameParameter(file.value())}});
    SPIEL_CHECK_TRUE(game != nullptr);
    GameType type = game->GetType();
    SPIEL_CHECK_EQ(type.dynamics, GameType::Dynamics::kSequential);
    SPIEL_CHECK_EQ(type.information,
                   GameType::Information::kImperfectInformation);
    SPIEL_CHECK_EQ(type.utility, GameType::Utility::kGeneralSum);
    SPIEL_CHECK_EQ(type.chance_mode, GameType::ChanceMode::kExplicitStochastic);
    SPIEL_CHECK_EQ(game->NumDistinctActions(), 8);
    SPIEL_CHECK_EQ(game->MaxChanceOutcomes(), 2);
    testing::RandomSimTest(*game, 100);
  }
}

void EFGGameSimTestsExtendedFromFile() {
  for (const char* filename : { kExtendedBosFilename,
                                kExtendedMPFilename,
                                kExtendedShapleysFilename}) {
    absl::optional<std::string> file = FindFile(filename, 2);
    if (file != std::nullopt) {
      std::cout << "Found file: " << file.value() << "; running sim test.";
      std::shared_ptr<const Game> game =
          LoadGame("efg_game", {{"filename", GameParameter(file.value())}});
      SPIEL_CHECK_TRUE(game != nullptr);
      GameType type = game->GetType();
      SPIEL_CHECK_EQ(type.dynamics, GameType::Dynamics::kSequential);
      SPIEL_CHECK_EQ(type.information,
                     GameType::Information::kImperfectInformation);
      SPIEL_CHECK_EQ(type.chance_mode,
                     GameType::ChanceMode::kDeterministic);
      testing::RandomSimTest(*game, 1);
    }
  }
}

}  // namespace
}  // namespace efg_game
}  // namespace open_spiel

int main(int argc, char** argv) {
  open_spiel::Init("", &argc, &argv, true);
  open_spiel::efg_game::EFGGameParseDepthTest();
  open_spiel::efg_game::EFGGameSimTestsSampleFromData();
  open_spiel::efg_game::EFGGameSimTestsKuhnFromData();
  open_spiel::efg_game::EFGGameCommasFromFile();
  open_spiel::efg_game::EFGGameSimTestsSampleFromFile();
  open_spiel::efg_game::EFGGameSimTestsKuhnFromFile();
  open_spiel::efg_game::EFGGameSimTestsLeducFromFile();
  open_spiel::efg_game::EFGGameSimTestsSignalingFromData();
  open_spiel::efg_game::EFGGameSimTestsSignalingFromFile();
  open_spiel::efg_game::EFGGameSimTestsExtendedFromFile();
  open_spiel::efg_game::EFGGameSimpleForkFromData();
}
