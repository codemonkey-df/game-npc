# Phase 3: Environment & Reward Function

**Duration:** 1 day  
**Dependencies:** Phase 0 (Setup) ✓, Phase 2 (SFT Model) ✓  
**Output:** Generated TextWorld game corpus, working reward function, integration tests

---

## Overview

This phase sets up the training environment and reward function for GRPO. Unlike the original plan's flawed single-action approach, we implement **episode-level reward computation**: the model generates a full game trajectory, then the reward is calculated at the end.

**Key Design:**
- Episode-level generation: Model produces `<think>...<action>...<think>...<action>...` sequences
- No state restoration needed: Reward function plays through all actions, computes final reward
- Shaped rewards: Progress bonuses, efficiency rewards, action validity penalties
- Curriculum: Games of varying difficulty (simple, medium, complex)

---

## User Stories

### US-3.1: Generate Training Game Corpus

**Description:**
As a trainer, I want to generate a curriculum of TextWorld games at different difficulty levels so that GRPO can train on varied scenarios.

**Acceptance Criteria:**
- ✅ Generate 3 difficulty levels: simple (2 rooms), medium (4 rooms), complex (6 rooms)
- ✅ Generate 5 games per difficulty = 15 total training games
- ✅ Each game has quest length = difficulty factor (simple:1, medium:2, complex:3)
- ✅ Games stored as `.ulx` files in `tw_games/` directory
- ✅ Games are reproducible (fixed seeds)
- ✅ All games are playable (can be won)
- ✅ Log game statistics: room count, object count, quest length

**Definition of Done:**
- [ ] Function `generate_training_games(output_dir="./tw_games/")` in `environments/game_generator.py`
- [ ] Returns list of game file paths
- [ ] Game structure:
  ```python
  configs = [
      ("simple", {"nb_rooms": 2, "quest_length": 1, "nb_objects": 2}),
      ("medium", {"nb_rooms": 4, "quest_length": 2, "nb_objects": 4}),
      ("complex", {"nb_rooms": 6, "quest_length": 3, "nb_objects": 6}),
  ]
  ```
- [ ] Generate 5 games per config (15 total)
- [ ] Output: `tw_games/simple_0.ulx`, `tw_games/simple_1.ulx`, etc.
- [ ] Test: can load and run one step on each game
- [ ] Log output:
  ```
  Generated 15 training games:
  - simple_0.ulx: 2 rooms, 1 quest
  - simple_1.ulx: 2 rooms, 1 quest
  ...
  - complex_4.ulx: 6 rooms, 3 quests
  ```

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| Game generation fails for some seeds | Incomplete corpus | If fails, try next seed, report which games failed |
| Generated games unsolvable | Training impossible | Manually test each game, verify can be won |
| Games are too easy (1 step to win) | Poor training signal | Adjust quest_length parameter |
| Games are too hard (never won) | Model gets negative rewards only | Verify game winnable before saving |
| Disk space issue | Can't save 15 .ulx files | Check available space (each ~50KB) |

---

### US-3.2: Implement Game Environment Wrapper

**Description:**
As a trainer, I want a clean wrapper around TextWorld that handles environment setup, action execution, and state tracking so that reward function code is simple.

**Acceptance Criteria:**
- ✅ Class `TextWorldEnvironment` wraps TextWorld gym
- ✅ Constructor takes game file path
- ✅ Method `reset()` returns (observation, infos)
- ✅ Method `step(action)` returns (obs, reward, done, infos)
- ✅ Method `get_valid_actions()` returns list of admissible commands
- ✅ Method `close()` cleans up environment
- ✅ Properly requests all needed infos: inventory, description, admissible_commands, won, lost, score
- ✅ Handles errors gracefully (invalid actions, environment closed, etc.)

**Definition of Done:**
- [ ] Class `TextWorldEnvironment` in `environments/game_wrapper.py`
- [ ] Methods:
  - `__init__(game_file: str)`
  - `reset() -> (str, dict)` 
  - `step(action: str) -> (str, float, bool, dict)`
  - `get_valid_actions() -> list[str]`
  - `close()`
  - `__enter__` and `__exit__` for context manager
- [ ] Integration with TextWorld gym API
- [ ] Test: step through simple game to completion
- [ ] Test: invalid action handling
- [ ] Test: resource cleanup with context manager

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| Environment already closed | Error on step() | Check if closed, raise clear error |
| Invalid action provided | Game error or strange behavior | Validate against admissible_commands before step() |
| Environment not registered | Can't create gym instance | Use proper gym.register_game() API |
| Memory leak (env not closed) | VRAM accumulates | Implement `__del__` method to force close |

---

### US-3.3: Design Episode-Level Reward Function

**Description:**
As a trainer, I want to define reward shaping that encourages the model to win games while penalizing invalid actions and rewarding efficiency.

**Acceptance Criteria:**
- ✅ Reward structure:
  - +10 for winning game
  - -3 for losing/giving up
  - +score_delta for each valid action that advances score
  - +0.5 bonus for each action with positive score delta
  - -0.5 penalty for each invalid action (not in admissible list)
  - +2 bonus if win in <= 10 steps (efficiency)
- ✅ Episode total reward = sum of step rewards
- ✅ Document reward engineering decisions
- ✅ Shaped rewards motivate learning without being too sparse

**Definition of Done:**
- [ ] Constants in `training/reward_function.py`:
  ```python
  REWARD_WIN = 10.0
  REWARD_LOSS = -3.0
  REWARD_PROGRESS = 0.5          # For score_delta > 0
  REWARD_INVALID_ACTION = -0.5
  REWARD_EFFICIENCY = 2.0        # For win in <= 10 steps
  ```
- [ ] Document why each reward value chosen
- [ ] Test reward calculation on sample trajectory
- [ ] Expected range: -5 to 15 per episode
- [ ] Verify reward incentivizes winning over random play

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| Reward values too large | Training instability, gradient explosion | Start conservative, increase if needed |
| Reward values too small | Model doesn't learn | Monitor reward curve, adjust upward |
| Reward heavily penalizes exploration | Model plays it safe | Reduce invalid action penalty from -1 to -0.5 |
| Efficiency reward makes model rush | Win quality decreases | Make efficiency bonus optional, not required |

---

### US-3.4: Implement Episode-Level Reward Computation

**Description:**
As a trainer, I want to execute a full game episode using model actions and compute total reward so that reward function is ready for GRPO.

**Acceptance Criteria:**
- ✅ Function takes: list of actions (from model generation)
- ✅ Executes each action in TextWorld environment
- ✅ Computes reward for each valid action
- ✅ Returns total episode reward
- ✅ Stops early if game ends (won/lost)
- ✅ Limits episode to max 20 steps (prevent runaway generation)
- ✅ Handles action parsing (extract from `<action>...</action>` tags)
- ✅ Validates actions exist before execution

**Definition of Done:**
- [ ] Function `compute_episode_reward(game_file: str, actions: list[str])` in `training/reward_function.py`
- [ ] Parameters:
  - `game_file`: path to `.ulx` file
  - `actions`: list of action strings extracted from model output
  - `max_steps`: default 20
- [ ] Returns: float (total episode reward)
- [ ] Process:
  1. Load environment
  2. Reset environment
  3. For each action (max 20):
     - Check if valid
     - Execute step
     - Accumulate reward
     - Check if done
  4. Clean up environment
  5. Return total_reward
- [ ] Test with example trajectories
- [ ] Test with invalid actions
- [ ] Test with completed game

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| Environment fails to load | Crash during reward calculation | Wrap in try-except, return -10 penalty |
| Action causes game exception | Crash mid-episode | Catch exception, treat as invalid action |
| Environment stuck in infinite loop | Reward calc hangs | Enforce max_steps=20 as hard limit |
| Reward underflow/overflow | Numerical instability | Clamp rewards to [-10, 20] range |

---

### US-3.5: Create Reward Function for GRPO Trainer

**Description:**
As a trainer, I want a reward function compatible with GRPO that computes rewards for model generations so that GRPO can optimize with execution-based rewards.

**Acceptance Criteria:**
- ✅ Reward function signature: `reward_fn(prompts: list[str], completions: list[str], **kwargs) -> list[float]`
- ✅ For each prompt/completion pair:
  - Extract game file from kwargs (or determine from prompt)
  - Parse actions from completion
  - Compute episode reward
  - Return reward for that generation
- ✅ Vectorized: processes batch of completions
- ✅ Error handling: invalid generations get -1.0 reward
- ✅ Logging: track reward statistics

**Definition of Done:**
- [ ] Function `create_episode_reward_function(game_files: list[str])` in `training/reward_function.py`
- [ ] Returns callable: `reward_fn(prompts, completions, **kwargs) -> list[float]`
- [ ] Signature matches GRPOTrainer API
- [ ] Test with batch of 4 samples
- [ ] Test with mixed valid/invalid completions
- [ ] Log reward statistics: mean, min, max per batch

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| Completion contains no actions | Model generated nothing useful | Return -2.0 penalty |
| Completion extremely short | Truncated generation | Still parse and compute reward |
| Multiple games in batch | Which game_file to use? | Pass game_indices in kwargs, map 1:1 |
| Reward computation slow (network I/O) | GRPO training slows down | Cache game environments if possible |

---

### US-3.6: Test Reward Function on SFT Model Outputs

**Description:**
As a trainer, I want to verify the reward function works by running it on SFT model outputs so that I have confidence before GRPO training.

**Acceptance Criteria:**
- ✅ Load SFT model from Phase 2
- ✅ Generate completions on 10 test prompts
- ✅ Compute reward for each completion
- ✅ Verify rewards make sense:
  - Winning trajectories get higher reward
  - Invalid actions get penalized
  - Longer successful games get reasonable rewards
- ✅ Test with both simple and complex games
- [ ] Log sample generations and their rewards

**Definition of Done:**
- [ ] Function `test_reward_function(model_path, game_files, num_tests=10)` in `training/reward_function.py`
- [ ] Process:
  1. Load SFT model
  2. For each test game:
     - Create prompt
     - Generate completion
     - Parse actions
     - Compute reward
     - Log result
- [ ] Output example:
  ```
  Test 1 (simple_0.ulx):
  - Completion: "<think>Find door</think><action>north</action><think>...</think>..."
  - Actions: ["north", "open door", "take key"]
  - Valid: 3/3
  - Game result: WON in 3 steps
  - Reward: +14.5 (win +10, efficiency +2, progress +2.5)
  
  Test 2 (medium_0.ulx):
  - Completion: "<think>Go explore</think><action>invalid_action</action>"
  - Actions: ["invalid_action"]
  - Valid: 0/1
  - Reward: -2.0 (invalid action penalty)
  ```
- [ ] Overall statistics: mean reward, % wins, % valid actions

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| SFT model generates invalid format | Can't parse actions | Reward -1.0, note in log |
| All test completions fail | Concerning, but expected for SFT | Run on more tests to get average |
| Some games crash reward function | Debugging needed | Catch and log which game/action causes crash |

---

### US-3.7: Create Test/Evaluation Game Set

**Description:**
As a trainer, I want a separate set of games for evaluation so that I can measure generalization without contaminating training.

**Acceptance Criteria:**
- ✅ Generate 5 test games (different from training)
- ✅ Use different seeds than training games (e.g., seed 1000+)
- ✅ Same difficulty distribution: 2 simple, 2 medium, 1 complex
- ✅ Store in separate directory: `tw_games/test/`
- ✅ Verify test games are playable
- ✅ Document differences from training set

**Definition of Done:**
- [ ] Function `generate_test_games(output_dir="./tw_games/test/")` in `environments/game_generator.py`
- [ ] Generate 5 games:
  - 2 simple (different seeds: 50, 51)
  - 2 medium (different seeds: 52, 53)
  - 1 complex (seed: 54)
- [ ] Verify all games playable
- [ ] Output: `tw_games/test/simple_0.ulx`, etc.
- [ ] Log test game info separately

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| Test game seeds conflict with training | Contamination | Use clearly separated ranges: training [0-4], test [50-54] |
| Not enough test games | Can't evaluate properly | Minimum 5 test games |
| Test games too similar to training | Overfitting signal | Use different random seeds |

---

### US-3.8: Integration Test: Full Episode Execution

**Description:**
As a developer, I want to verify the full episode execution pipeline works end-to-end so that I catch integration issues before GRPO.

**Acceptance Criteria:**
- ✅ Load SFT model
- ✅ Load training game
- ✅ Generate completion (200 tokens, 2 attempts to see variation)
- ✅ Parse actions from completion
- ✅ Execute actions in environment
- ✅ Compute reward
- ✅ Verify output structure matches GRPO expectations
- ✅ Log full execution trace for debugging

**Definition of Done:**
- [ ] Test script: `tests/test_phase3_integration.py`
- [ ] Test function: `test_full_episode_execution()`
- [ ] Process:
  1. Load model from `outputs/sft_model/final/`
  2. Load game from `tw_games/simple_0.ulx`
  3. Create prompt
  4. Generate 2 completions (for GRPO num_generations=2)
  5. For each completion:
     - Parse actions
     - Compute reward
     - Verify reward is valid (float)
  6. Log all steps
- [ ] Expected output:
  ```
  ✓ Model loaded (270M params)
  ✓ Game loaded (simple_0.ulx)
  ✓ Prompt created (256 tokens)
  ✓ Completions generated (2 variations)
    - Completion 1: <think>...</think><action>...</action> (3 actions)
      Reward: +8.5
    - Completion 2: <think>...</think><action>...</action> (4 actions)
      Reward: +11.0
  ✓ Integration test passed
  ```

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| Generation too short (< 1 action) | No useful data | Extend max_length in generate() |
| Generation parsing fails | Can't extract actions | Debug regex pattern |
| Reward computation crashes | Integration broken | Catch and log traceback |

---

### US-3.9: Benchmark Reward Function Performance

**Description:**
As an ML engineer, I want to measure reward function speed so that I know GRPO training won't be bottlenecked by reward computation.

**Acceptance Criteria:**
- ✅ Measure time to compute reward for 1 episode (16 actions)
- ✅ Expected: < 1 second per episode
- ✅ Measure batched reward computation (4 episodes)
- ✅ Expected: < 2 seconds for batch of 4
- ✅ Log results and flag if slow

**Definition of Done:**
- [ ] Benchmark function in `training/reward_function.py`
- [ ] Time:
  - Game environment load
  - Action execution loop
  - Reward accumulation
- [ ] Test on 10 episodes, report average
- [ ] Output:
  ```
  Reward function benchmark:
  - Avg time per episode: 0.34s
  - Batch of 4: 1.28s
  - Status: ✓ PASS (under 1s threshold)
  ```
- [ ] Flag warning if > 1 second

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| First episode slow (startup overhead) | Benchmark inflated | Warm up before timing |
| Network latency to game server | Timing varies | Use local TextWorld (should be) |
| VRAM swapping | Intermittent slowness | Check VRAM availability |

---

### US-3.10: Document Environment & Reward Design

**Description:**
As a project manager, I want clear documentation of the environment setup and reward function design so that future work can build on this.

**Acceptance Criteria:**
- ✅ Create `environments/README.md` with:
  - Game corpus description
  - Difficulty progression rationale
  - Environment wrapper API
- ✅ Create `training/REWARD_FUNCTION.md` with:
  - Reward shaping decisions and values
  - Episode-level vs single-step rationale
  - Reward computation process
  - Expected reward ranges
- ✅ Document edge cases and mitigations
- ✅ Provide examples of good/bad reward computations

**Definition of Done:**
- [ ] File: `environments/README.md`
  - Game corpus: 15 training, 5 test
  - Difficulty: simple (2), medium (4), complex (6) rooms
  - Rationale for curriculum learning
  
- [ ] File: `training/REWARD_FUNCTION.md`
  - Episode-level design explanation
  - Reward values and rationale:
    ```
    +10: Game won
    -3: Game lost or timeout
    +0.5: Progress (score_delta > 0)
    -0.5: Invalid action
    +2: Win efficiency (<= 10 steps)
    ```
  - No state restoration needed (episode-level)
  - Examples:
    - Winning in 5 steps: +14.5
    - Losing in 3 steps: -3.0
    - 3 invalid actions then win: +6.5

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| Documentation becomes outdated | Confusion for next phase | Add "Last Updated" timestamp, link to code |

---

## Integration Checklist

### Pre-Implementation
- [ ] Verify Phase 2 SFT model saved to `outputs/sft_model/final/`
- [ ] Verify Phase 0 setup complete
- [ ] Plan VRAM budget for Phase 4 (based on findings here)

### Implementation Order
1. US-3.1: Generate training game corpus
2. US-3.2: TextWorld environment wrapper
3. US-3.3: Design reward function
4. US-3.4: Episode-level reward computation
5. US-3.5: GRPO-compatible reward function
6. US-3.6: Test reward function on SFT outputs
7. US-3.7: Generate test game set
8. US-3.8: Integration test
9. US-3.9: Benchmark performance
10. US-3.10: Documentation

### Testing
- [ ] Unit tests for environment wrapper (load, step, close)
- [ ] Unit tests for reward computation (valid, invalid, edge cases)
- [ ] Integration test: full episode execution
- [ ] Benchmark: reward function speed < 1s per episode
- [ ] Manual inspection: generated games all playable
- [ ] Manual inspection: reward values make sense

### Monitoring/Metrics
- [ ] All 15 training games playable: ✓
- [ ] All 5 test games playable: ✓
- [ ] Reward function execution: < 1s per episode
- [ ] No crashes during integration test

---

## Success Criteria for Phase 3

✅ **Environment Setup:**
- 15 training games generated and verified playable
- 5 test games generated (separate from training)
- Environment wrapper functional and tested
- All games stored and accessible

✅ **Reward Function:**
- Episode-level reward computation working
- Reward values make semantic sense
- Function compatible with GRPO API
- Performance: < 1s per episode

✅ **Integration:**
- Full episode execution tested end-to-end
- SFT model generates valid actions that can be executed
- Reward function correctly evaluates trajectories

✅ **Documentation:**
- Environment design documented
- Reward shaping rationale explained
- Integration test passing

---

## Timeline & Resources

**Estimated Time:** 1 day
- Game generation: 1 hour
- Environment wrapper: 2 hours
- Reward function implementation: 3 hours
- Testing & documentation: 2 hours

**Owner:** ML Engineer  
**Reviewers:** Project Lead  
**Compute:** CPU (game generation), GPU (model inference test)

---

## Acceptance Criteria for Phase 3 Completion

- [ ] All 10 user stories implemented and tested
- [ ] 15 training games generated, all playable
- [ ] 5 test games generated, all playable
- [ ] Environment wrapper class complete and tested
- [ ] Reward function working and benchmarked
- [ ] GRPO-compatible reward function API ready
- [ ] Integration test passing
- [ ] SFT model successfully generates and executes actions
- [ ] Documentation complete
- [ ] Team lead approval of environment and reward design
- [ ] Ready to proceed to Phase 4 (GRPO Training)

