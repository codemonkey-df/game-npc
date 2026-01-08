# Phase 1: Expert Data Collection

**Duration:** 1.5 days  
**Dependencies:** Phase 0 (Setup & Validation) ✓  
**Output:** 300-500 expert trajectories (JSON format), teacher agent implementation, data statistics report

---

## Overview

This phase uses an LLM proxy teacher (GPT-4, Claude, etc.) to play through TextWorld games and collect expert gameplay trajectories. These trajectories serve as the foundation for supervised fine-tuning in Phase 2 and later GRPO training in Phase 4.

**Critical Design Decision:** Episode-level data collection (full game playthroughs) vs single-state snapshots. We collect full trajectories because:
1. Solves state restoration problem from original plan
2. Provides diverse game states for training
3. Captures multi-step reasoning patterns

---

## User Stories

### US-1.1: Implement LLM Proxy Teacher Agent Interface

**Description:**
As a data collector, I want a TeacherAgent class that can query an LLM proxy so that I can generate expert gameplay decisions.

**Acceptance Criteria:**
- ✅ TeacherAgent class accepts `llm_proxy_url` and `api_key` in `__init__`
- ✅ Method `query_teacher(system_prompt, user_prompt)` makes HTTP POST request
- ✅ Request includes proper authorization header
- ✅ Request includes temperature and max_tokens parameters
- ✅ Response parsing extracts message content
- ✅ Error handling for HTTP errors with retry logic (3 attempts)
- ✅ Timeout handling (30 second timeout per request)

**Definition of Done:**
- [ ] File: `data_collection/teacher_agent.py`
- [ ] Class `TeacherAgent` with `__init__(llm_proxy_url, api_key)`
- [ ] Method `query_teacher()` returns string response
- [ ] Method handles connection errors gracefully with logging
- [ ] Retry logic: exponential backoff (1s, 2s, 4s)
- [ ] Type hints on all methods
- [ ] Docstrings explaining parameters and return values
- [ ] Unit tests in `tests/test_teacher_agent.py`
- [ ] Test query_teacher with mocked HTTP responses

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| API timeout on slow network | Phase 1 hangs | Implement 30s timeout, log and retry |
| Rate limiting (429 response) | Request fails, data collection stops | Catch 429, implement exponential backoff |
| Invalid API key | All requests fail | Catch 401, provide clear error message |
| Malformed API response | JSON parsing fails | Wrap in try-except, log raw response for debugging |
| Network interrupted mid-response | Partial response causes error | Retry logic catches exception |
| API suddenly returns different schema | Code crashes on missing keys | Add defensive key access with get() |

---

### US-1.2: Format Game State into Teacher Prompts

**Description:**
As a data collector, I want to format game observations into prompts that guide the teacher to make good decisions so that expert data is high quality.

**Acceptance Criteria:**
- ✅ Method creates prompt with current observation
- ✅ Prompt includes available inventory
- ✅ Prompt includes list of valid commands
- ✅ Prompt includes recent action history (last 5 actions)
- ✅ Prompt uses clear formatting with sections
- ✅ Prompt fits in 4000 tokens (buffer for response)
- ✅ Prompt instructs teacher to use `<think>...</think>` and `<action>...</action>` tags

**Definition of Done:**
- [ ] Method `format_teacher_prompt()` in TeacherAgent class
- [ ] Parameters: `obs: str`, `inventory: str`, `valid_commands: list[str]`, `history: list[str]`
- [ ] Returns formatted prompt string
- [ ] Test with various game states
- [ ] Prompt template:
  ```
  You are an expert text adventure player...
  
  Current Situation:
  {obs}
  
  Your Inventory: {inventory}
  
  Valid Commands:
  {commands_list}
  
  Recent History:
  {last_5_actions_or_message}
  
  Think step-by-step, then output:
  <think>reasoning</think>
  <action>command</action>
  ```

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| obs is extremely long (>2000 tokens) | Prompt exceeds context | Truncate obs to first 500 chars + "..." |
| valid_commands list is huge (50+ items) | Prompt becomes unwieldy | Show first 20, note "(and X more)" |
| inventory is empty | Confusing if not handled | Show "Empty" instead of blank |
| history is very long | Prompt exceeds limits | Keep last 5 actions (sliding window) |
| Special characters in obs cause formatting issues | Prompt malformed | Escape/sanitize all user-provided text |

---

### US-1.3: Parse Teacher Response into XML Tags

**Description:**
As a data collector, I want to parse teacher responses to extract `<think>` and `<action>` tags so that I can validate and use the extracted values.

**Acceptance Criteria:**
- ✅ Function extracts text between `<think>` and `</think>` tags
- ✅ Function extracts text between `<action>` and `</action>` tags
- ✅ Both extractions handle case variations (`<THINK>`, `<Think>`)
- ✅ Function handles multiline content inside tags
- ✅ Function detects missing or malformed tags
- ✅ Function returns (think: str, action: str, is_valid: bool)
- ✅ Logging warns about malformed responses

**Definition of Done:**
- [ ] Function `parse_teacher_response(response: str)` returns dict
- [ ] Dict keys: `thinking`, `action`, `is_valid`, `error_message`
- [ ] Use regex with re.DOTALL flag for multiline matching
- [ ] Example: `r'<think>(.*?)</think>'` 
- [ ] Test with:
  - Valid responses with both tags
  - Missing tags
  - Extra text before/after tags
  - Nested tags (should grab outermost)
  - Case variations
- [ ] Integration test with actual teacher responses

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| Teacher outputs plain text without tags | Parsing fails | Detect missing tags, log warning, return `is_valid=False` |
| Teacher uses different tag format `[think]...[/think]` | Parsing fails | Update regex to handle both formats or ask teacher to use correct format |
| Nested tags `<think>reason<think>inner</think></think>` | Regex captures too much | Use non-greedy `.*?` to grab innermost/first occurrence |
| HTML entities in response `&lt;think&gt;` | Regex doesn't match | Decode HTML entities before regex |
| Very long thinking trace (>500 tokens) | May exceed game command limits | Truncate action to first 100 chars if needed |

---

### US-1.4: Validate Teacher Actions Against Admissible Commands

**Description:**
As a data collector, I want to validate that teacher actions are in the list of valid game commands so that trajectories contain playable actions.

**Acceptance Criteria:**
- ✅ Function checks if action exactly matches an admissible command
- ✅ Function implements fuzzy matching for near-matches
- ✅ Function logs rejected actions with reason
- ✅ Function returns (is_valid: bool, matched_action: str)
- ✅ Fuzzy matching uses string similarity (e.g., SequenceMatcher)
- ✅ Only accept fuzzy matches with > 80% similarity
- ✅ Fallback to first valid command if no match found (last resort)

**Definition of Done:**
- [ ] Method `validate_and_match_action()` in TeacherAgent
- [ ] Parameters: `action: str`, `admissible_commands: list[str]`
- [ ] Returns: `(is_valid: bool, final_action: str, match_type: str)`
  - `match_type`: "exact" | "fuzzy" | "fallback" | "invalid"
- [ ] Use `difflib.SequenceMatcher` for fuzzy matching
- [ ] Log action validation with match type
- [ ] Test with:
  - Exact matches
  - Typos (1-2 char differences)
  - Missing/extra spaces
  - Case differences
  - Completely invalid actions

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| Teacher outputs "examine table" but command is "examine the table" | Fuzzy match should catch it | Implement substring matching (action contained in command) |
| Teacher hallucinates action not in game | Fuzzy match fails | Fall back to first admissible command, log as fallback |
| Admissible commands list is empty | No valid commands to match | Skip step, log error, skip episode |
| Multiple fuzzy matches with same similarity | Ambiguous which to choose | Return highest similarity, or first match |
| Action contains special characters | Fuzzy matching confused | Normalize actions before comparison (strip punctuation) |

---

### US-1.5: Play Single Episode with Teacher

**Description:**
As a data collector, I want to run a full game episode with the teacher agent so that I can collect diverse game states and multi-step reasoning.

**Acceptance Criteria:**
- ✅ Method `play_episode(game_file, max_steps=50)` executes full episode
- ✅ Creates TextWorld gym environment with proper EnvInfos requests
- ✅ Requests: inventory, description, admissible_commands, won, lost, score
- ✅ For each step: gets teacher decision, validates action, executes step
- ✅ Records each step: observation, thinking, action, reward, valid_commands
- ✅ Stops when game ends (won/lost) or max_steps reached
- ✅ Handles teacher failures gracefully (skip step, try next)
- ✅ Returns complete episode trajectory as dict

**Definition of Done:**
- [ ] Method `play_episode()` in TeacherAgent class
- [ ] Parameters: `game_file: str`, `max_steps: int = 50`
- [ ] Returns dict:
  ```python
  {
    "game_file": str,
    "episode_length": int,
    "won": bool,
    "lost": bool,
    "final_score": float,
    "steps": [
      {
        "observation": str,
        "thinking": str,
        "action": str,
        "reward": float,
        "valid_commands": list[str],
        "step_number": int
      },
      ...
    ]
  }
  ```
- [ ] Test with simple 2-room game
- [ ] Test with complex 6-room game
- [ ] Verify episode length <= max_steps

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| Teacher fails on step 5 of 10 | Episode incomplete, wasted API calls | Log failure, continue to next step instead of aborting |
| Game hangs on one action | Episode never completes | Add timeout per step (30s), skip if timeout |
| Infinite loop of same actions | Episode wastes max_steps | Detect repeated actions, break after 3 repeats |
| Invalid action causes exception | Episode crashes | Wrap step() in try-except, skip invalid actions |
| TextWorld environment not closing | Resource leak | Use context manager or explicit close() in finally block |
| Empty trajectory (all steps failed) | No data to save | Skip episode, log as failed |

---

### US-1.6: Collect Multiple Episodes into Dataset

**Description:**
As a data collector, I want to orchestrate collecting 300-500 episodes so that I have sufficient data for SFT training.

**Acceptance Criteria:**
- ✅ Function `collect_expert_dataset()` loops through games
- ✅ Collects `num_episodes` episodes (default 300)
- ✅ Cycles through available games (load distribution)
- ✅ Tracks success rate and episode statistics
- ✅ Saves episodes to JSON file incrementally
- ✅ Provides progress updates every N episodes
- ✅ Handles and logs individual episode failures
- ✅ Final output: statistics summary

**Definition of Done:**
- [ ] Function `collect_expert_dataset()` in `data_collection/collect_expert_data.py`
- [ ] Parameters: `llm_proxy_url`, `api_key`, `num_episodes: int = 300`
- [ ] Uses generated games from `environments/game_generator.py`
- [ ] Saves to: `./expert_data/expert_trajectories.json`
- [ ] Progress output every 10 episodes:
  ```
  Episode 1: SUCCESS in 8 steps
  Episode 2: TIMEOUT (max_steps reached)
  Episode 3: FAILED - Teacher error
  ...
  Episode 10: SUCCESS in 12 steps
  ```
- [ ] Final stats:
  ```
  Episodes collected: 287 (out of 300 requested)
  Success rate: 65.5% (188 won, 99 lost/timeout)
  Avg steps: 15.3
  Total API calls: 4,200
  Estimated cost: $X.XX
  ```

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| API costs exceed budget | Phase 1 incomplete | Start with 100 episodes, monitor cost, expand cautiously |
| Partial collection interrupted (power loss) | Loss of progress | Save JSON incrementally (append, not write at end) |
| All episodes fail (API down) | No data collected | Detect 0 successes in first 10, halt with error |
| Some games always fail (bug in game?) | Skew success rate | Log per-game statistics, investigate failures |
| Network interrupted mid-collection | Incomplete episodes | Catch exception, save what completed, allow resume from checkpoint |
| Out of memory (JSON getting huge) | Python crashes | Implement streaming save (write each episode separately) |

---

### US-1.7: Save and Validate Expert Dataset

**Description:**
As a data engineer, I want to save expert trajectories in a structured format and validate them so that Phase 2 training receives clean data.

**Acceptance Criteria:**
- ✅ Dataset saved to `./expert_data/expert_trajectories.json`
- ✅ JSON structure matches expected format exactly
- ✅ Validation checks:
  - All episodes have required fields
  - No truncated records
  - All actions are strings
  - All observations are strings
  - Step count matches actual steps list length
  - Valid_commands lists are non-empty
- ✅ Create backup: `expert_trajectories_backup_TIMESTAMP.json`
- ✅ Generate summary statistics file: `expert_data/statistics.json`

**Definition of Done:**
- [ ] Function `save_expert_dataset(episodes: list, output_dir: str)`
- [ ] File: `./expert_data/expert_trajectories.json` (main)
- [ ] File: `./expert_data/expert_trajectories_backup_*.json` (backup)
- [ ] File: `./expert_data/statistics.json` with:
  ```python
  {
    "total_episodes": 287,
    "successful_episodes": 188,
    "failed_episodes": 99,
    "success_rate": 0.655,
    "avg_steps": 15.3,
    "median_steps": 14,
    "min_steps": 2,
    "max_steps": 50,
    "total_transitions": 4401,
    "timestamp": "2025-01-07T10:30:45Z"
  }
  ```
- [ ] Validation function checks all episodes
- [ ] Raises exception if validation fails

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| JSON file corrupted (invalid syntax) | Data loss | Validate JSON before writing, check syntax |
| Out of disk space | Save fails | Check available space before saving |
| Permission denied on output directory | Can't write file | Create directory if missing, check write permissions |
| Very large JSON (500MB+) | Slow to load later | Use line-delimited JSON (JSONL) format instead |
| Duplicate episodes (same game, same trajectory) | Biased data | Track checksums, warn if 10%+ duplicates |
| Some episodes have missing fields | Validation fails | Log which episodes are invalid, exclude from dataset |

---

### US-1.8: Profile API Costs and Provide Budget Report

**Description:**
As a project manager, I want to track API costs during collection so that we stay within budget and can justify expenses.

**Acceptance Criteria:**
- ✅ Track number of API calls made
- ✅ Estimate cost based on:
  - Model used (GPT-4, Claude, etc.)
  - Input tokens per call
  - Output tokens per call
  - Published pricing
- ✅ Log cost per episode
- ✅ Display final budget report with:
  - Total API calls
  - Estimated total cost
  - Cost per successful episode
  - Cost efficiency metrics
- ✅ Warn if cost exceeds pre-set budget

**Definition of Done:**
- [ ] Class `CostTracker` tracks API usage
- [ ] Methods: `log_call(input_tokens, output_tokens)`, `get_summary()`
- [ ] Configuration: `LLM_PROXY_PRICING` dict with model rates
- [ ] Report format:
  ```
  ═══════════════════════════════════════
  API Cost Report (GPT-4)
  ═══════════════════════════════════════
  Total calls: 4,200
  Avg input tokens/call: 320
  Avg output tokens/call: 45
  
  Total input tokens: 1,344,000
  Total output tokens: 189,000
  
  Cost @ $0.01/1K input: $13.44
  Cost @ $0.03/1K output: $5.67
  Total estimated cost: $19.11
  
  Cost per episode: $0.067
  Cost per successful episode: $0.102
  
  Budget: $50.00
  Status: ✓ UNDER BUDGET ($30.89 remaining)
  ═══════════════════════════════════════
  ```

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| Model pricing not in config | Cost calculation skipped | Provide sensible defaults, document how to update |
| Different models used (fallback) | Cost estimate wrong | Track which model used per call, recalculate |
| API doesn't return token counts | Can't track usage accurately | Estimate based on prompt length heuristics |
| Actual charges differ from estimate | Budget exceeded | Log actual charges from API response if available |

---

### US-1.9: Implement Graceful Failure & Recovery

**Description:**
As a data collector, I want the system to gracefully handle failures without losing already-collected data so that Phase 1 is resilient.

**Acceptance Criteria:**
- ✅ Individual episode failures don't stop collection
- ✅ Periodic checkpoints saved (every 50 episodes)
- ✅ On interrupt (Ctrl+C), save current progress and exit cleanly
- ✅ Resume capability: can restart collection from last checkpoint
- [ ] Checkpoint file: `expert_data/checkpoint_latest.json` with:
  - episodes_collected
  - current_episode_number
  - timestamp

**Definition of Done:**
- [ ] Implement checkpointing in `collect_expert_dataset()`
- [ ] Save checkpoint every 50 episodes
- [ ] Signal handler for SIGINT (Ctrl+C) saves and exits
- [ ] Function `resume_collection()` to continue from checkpoint
- [ ] Test: simulate interruption mid-collection, verify checkpoint saved
- [ ] Test: resume from checkpoint, verify continues from correct episode

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| Checkpoint corrupted | Resume fails | Keep 2 most recent checkpoints, use fallback |
| Power loss during checkpoint write | Incomplete checkpoint | Write to temp file first, then rename (atomic) |
| User wants to start fresh (not resume) | Confusion about mode | Provide `--force-fresh` flag to delete checkpoints |
| Multiple instances run simultaneously | Data corruption | Add file lock, warn if checkpoint locked |

---

### US-1.10: Create Data Collection Entry Point

**Description:**
As a developer, I want a main entry point for Phase 1 so that data collection is easy to run.

**Acceptance Criteria:**
- ✅ File: `data_collection/main.py` (or in root `main.py` Phase 1 section)
- ✅ Entry point: `collect_expert_data()`
- ✅ CLI interface with argument parsing:
  - `--num-episodes` (default 300)
  - `--output-dir` (default ./expert_data)
  - `--resume` (resume from checkpoint)
  - `--force-fresh` (start fresh, ignore checkpoint)
- ✅ Calls TeacherAgent to play episodes
- ✅ Saves dataset and generates report

**Definition of Done:**
- [ ] File: `data_collection/main.py` with `main()` function
- [ ] Command: `uv run python data_collection/main.py --num-episodes 300`
- [ ] Command: `uv run python data_collection/main.py --resume`
- [ ] Output:
  - Progress to stdout
  - Logs to `expert_data/phase1.log`
  - Results to `expert_data/expert_trajectories.json`
  - Stats to `expert_data/statistics.json`
  - Cost report to `expert_data/cost_report.txt`

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| CLI arguments missing/invalid | Confusing error | Use argparse, provide helpful error messages |
| Output directory doesn't exist | Fails to save | Create directory if missing |

---

## Integration Checklist

### Pre-Implementation
- [ ] Create `data_collection/` directory structure
- [ ] Set up `.env` template with LLM proxy variables
- [ ] Choose LLM proxy (GPT-4, Claude, Gemini, local LLM)
- [ ] Document API pricing for cost tracking

### Implementation Order
1. US-1.1: TeacherAgent base class
2. US-1.2: Prompt formatting
3. US-1.3: Response parsing
4. US-1.4: Action validation
5. US-1.5: Single episode execution
6. US-1.6: Multi-episode collection
7. US-1.7: Dataset saving and validation
8. US-1.8: Cost tracking
9. US-1.9: Failure recovery
10. US-1.10: Entry point

### Testing
- [ ] Unit tests for each story (mocked LLM responses)
- [ ] Integration test with real LLM (100 episodes on test budget)
- [ ] Test failure scenarios (API timeout, invalid actions, etc.)
- [ ] Test data validation (corrupt JSON, missing fields)
- [ ] Test checkpoint/resume functionality
- [ ] Load and verify expert_trajectories.json is valid JSON
- [ ] Verify dataset format matches Phase 2 expectations

### Documentation
- [ ] README for `data_collection/` with usage examples
- [ ] Document LLM proxy setup (API key, environment variables)
- [ ] Document expected dataset format (schema)
- [ ] Budget planning guide (cost per 100 episodes)
- [ ] Troubleshooting guide (API errors, timeouts)

---

## Success Criteria for Phase 1

✅ **Data Collection Complete:**
- 300+ successful expert episodes collected
- 50%+ episodes result in game win
- All episodes saved to `expert_data/expert_trajectories.json`
- Dataset validation passed (0 corrupted records)

✅ **Quality Metrics:**
- Average episode length: 10-20 steps
- Valid action format: 99%+ of teacher actions valid/matched
- Teacher response parsing success: 95%+

✅ **Cost Control:**
- API costs tracked and logged
- Final cost within pre-set budget
- Cost report generated

✅ **Robustness:**
- Resume capability tested and working
- Individual episode failures don't stop collection
- All error messages logged clearly

✅ **Documentation:**
- Dataset schema documented
- Cost report clear and auditable
- Setup instructions in README

---

## Timeline & Resources

**Estimated Time:** 1.5 days (assuming LLM API stable)  
- Design & implementation: 4 hours
- Testing with real LLM: 6 hours (includes API costs)
- Documentation: 2 hours

**Owner:** ML Data Engineer  
**Reviewers:** Project Lead  
**Tools/Services:** LLM API (GPT-4, Claude, etc.)  
**Estimated Cost:** $20-50 depending on API and episode count

---

## Acceptance Criteria for Phase 1 Completion

- [ ] All 10 user stories implemented
- [ ] `data_collection/` directory structure complete
- [ ] 300+ expert episodes collected and saved
- [ ] Dataset validation reports 0 errors
- [ ] Cost report generated and reviewed
- [ ] Integration tests passing
- [ ] README with phase 1 instructions
- [ ] Team lead approval of dataset quality
- [ ] Ready to hand off to Phase 2 (SFT training)

