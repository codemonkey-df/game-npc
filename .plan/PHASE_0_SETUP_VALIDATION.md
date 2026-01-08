# Phase 0: Setup & Validation

**Duration:** 0.5 days  
**Dependencies:** None (start here)  
**Output:** Verified development environment, VRAM budget confirmed, all dependencies installed

---

## Overview

This phase ensures all technical prerequisites are met before starting expensive operations like data collection and model training. Critical verification of GPU availability, model loading, and library compatibility prevents cascading failures in later phases.

---

## User Stories

### US-0.1: GPU & CUDA Availability Check

**Description:**
As a developer, I want to verify GPU availability and VRAM before starting the project so that I catch hardware incompatibilities early.

**Acceptance Criteria:**
- ✅ Script detects CUDA availability
- ✅ Script reports total GPU VRAM in GB (with 1 decimal place)
- ✅ Script fails gracefully if CUDA not available with helpful error message
- ✅ Script verifies minimum 7.5GB VRAM requirement (safety buffer)
- ✅ Script detects GPU name/model (e.g., "NVIDIA RTX 3060")
- ✅ Script reports available free VRAM (not just total)

**Definition of Done:**
- [ ] `setup/verify_requirements.py` includes GPU check function
- [ ] Function returns dict with keys: `cuda_available`, `total_vram_gb`, `free_vram_gb`, `device_name`
- [ ] Minimum VRAM assertion throws clear error if < 7.5GB
- [ ] Script execution: `uv run setup/verify_requirements.py` prints GPU details
- [ ] Test with both GPU available and unavailable scenarios
- [ ] No hardcoded device IDs (use device 0 as default)

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| No CUDA installed | Complete failure | Clear error: "CUDA not available. Install NVIDIA drivers" |
| Multiple GPUs detected | Confusion about which one to use | Log all GPUs, default to index 0, document in output |
| GPU memory exhausted by other processes | VRAM check passes but training fails later | Check free VRAM not just total; warn if <8GB free |
| GPU driver version incompatible with PyTorch | Module import fails | Try import with error context, suggest driver update |

---

### US-0.2: FunctionGemma Model Loading Test

**Description:**
As a developer, I want to verify that FunctionGemma-270M can be loaded with 4-bit quantization so that I know the model architecture is compatible.

**Acceptance Criteria:**
- ✅ Script loads AutoProcessor from "google/functiongemma-270m-it"
- ✅ Script loads model with 4-bit quantization (`load_in_4bit=True`)
- ✅ Model device mapping works (`device_map="auto"`)
- ✅ Model loads on GPU (verify with `model.device`)
- ✅ Script verifies model has expected parameter count (~270M)
- ✅ Script tests tokenizer functionality with sample input
- ✅ No model saved to disk (dry run only)

**Definition of Done:**
- [ ] Function `load_and_verify_functiongemma()` in `setup/verify_requirements.py`
- [ ] Returns dict with keys: `processor_loaded`, `model_loaded`, `param_count`, `device`, `quantization_bits`
- [ ] Tokenizer test: can tokenize sample text and get token IDs
- [ ] Model test: can accept input tokens and produce output
- [ ] Assert param_count is within 250M-290M range
- [ ] No HuggingFace model files remain in cache after verification (optional cleanup)

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| HuggingFace token required but not set | Download fails, confusing error | Catch auth error, provide clear instruction: `huggingface-cli login` |
| Model file corrupted from previous download | Load fails, user confused | Check model hash, suggest `--force-download` flag |
| 4-bit quantization not supported | Script succeeds but training fails later | Verify BitsAndBytesConfig is available, test quantization on real tensor |
| Insufficient VRAM to load quantized model | OOM error during loading | Catch CUDA OOM, suggest removing processes or upgrading GPU |
| Tokenizer max_length mismatch | Later training fails on length issues | Log tokenizer config, verify supports 2048 token sequences |

---

### US-0.3: TextWorld Installation & Basic Test

**Description:**
As a developer, I want to verify TextWorld is installed and functional so that I can generate games in Phase 1.

**Acceptance Criteria:**
- ✅ Script detects TextWorld package and version
- ✅ Script imports EnvInfos, GameOptions, and gym from textworld
- ✅ Script generates a simple test game (ulx file)
- ✅ Script can create a TextWorld gym environment from generated game
- ✅ Script can call env.reset() and env.step() without errors
- ✅ Script verifies environment returns proper observation and infos dict
- ✅ Test game file cleaned up after verification

**Definition of Done:**
- [ ] Function `verify_textworld_installation()` in `setup/verify_requirements.py`
- [ ] Returns dict with keys: `textworld_version`, `game_created`, `env_created`, `step_successful`
- [ ] Generated test game exists temporarily at `./tw_test_game.ulx`
- [ ] Test env.reset() returns (observation: str, infos: dict)
- [ ] Test env.step("examine") returns (obs: str, reward: float, done: bool, infos: dict)
- [ ] Test cleanup removes `./tw_test_game.ulx`
- [ ] Script handles missing admissible_commands gracefully

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| TextWorld not installed | ImportError | Catch and suggest: `uv add textworld` |
| Java not installed (TextWorld dependency) | Game generation fails with Java error | Check for Java availability, provide installation link |
| Game file generation fails | Can't create test game | Catch game generation error, ensure temp directory writable |
| Environment registration fails | Can't test gameplay | Verify env.register_game API, check for naming conflicts |
| env.step() returns unexpected structure | Later code assumes different format | Print actual infos dict structure, compare with expected keys |

---

### US-0.4: Unsloth & GRPO Library Availability

**Description:**
As a developer, I want to verify Unsloth and GRPO support are available so that Phase 2-4 training won't fail due to missing dependencies.

**Acceptance Criteria:**
- ✅ Script imports FastLanguageModel from unsloth
- ✅ Script imports PatchFastRL from unsloth (GRPO support)
- ✅ Script imports GRPOTrainer, GRPOConfig from trl
- ✅ Script imports SFTTrainer, SFTConfig from trl (for Phase 2)
- ✅ Script verifies TRL version >= 0.8.0
- ✅ Script verifies unsloth has colab-new extras installed

**Definition of Done:**
- [ ] Function `verify_training_libraries()` in `setup/verify_requirements.py`
- [ ] Returns dict with keys: `unsloth_available`, `grpo_available`, `sft_available`, `trl_version`
- [ ] All imports succeed without errors
- [ ] TRL version logged and checked >= 0.8.0
- [ ] Detailed error if any library missing with installation hint

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| Unsloth not installed or old version | GRPO training unavailable | Suggest: `uv add unsloth[colab-new] --upgrade` |
| GRPOTrainer not available in TRL | Training script fails later | Check TRL version, provide version requirement |
| Incompatible TRL + Unsloth combination | Runtime errors during training | Test both imports together, not separately |
| PatchFastRL signature changed in new version | Code fails during GRPO setup | Document expected API, add version-specific handling |

---

### US-0.5: PyTorch & CUDA Compatibility Check

**Description:**
As a developer, I want to verify PyTorch version and CUDA version compatibility so that GPU operations work correctly.

**Acceptance Criteria:**
- ✅ Script reports PyTorch version (>= 2.1.0)
- ✅ Script reports CUDA version (>= 12.1)
- ✅ Script verifies CUDA compute capability (>= 3.5 for 4-bit quantization)
- ✅ Script tests basic tensor operations on GPU
- ✅ Script creates a simple model and forwards pass works

**Definition of Done:**
- [ ] Function `verify_pytorch_cuda()` in `setup/verify_requirements.py`
- [ ] Returns dict with keys: `pytorch_version`, `cuda_version`, `compute_capability`, `tensor_ops_work`
- [ ] PyTorch version assertion >= 2.1.0
- [ ] CUDA version assertion >= 12.1
- [ ] Test: create tensor on GPU, perform matmul operation
- [ ] Test: backward pass works on GPU

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| PyTorch CPU-only build installed | No GPU acceleration | Reinstall: `uv add torch[cuda]` |
| CUDA version mismatch with PyTorch | Mysterious runtime errors | Log both versions, suggest compatibility matrix link |
| Compute capability too low | 4-bit quantization unsupported | Warn but continue (will fail at training if needed) |
| Insufficient free VRAM during test | Misleading VRAM report | Catch OOM during test, report actual usable memory |

---

### US-0.6: Dependencies Installation Orchestration

**Description:**
As a developer, I want a single setup command that installs all dependencies so that I can go from fresh environment to ready for Phase 1.

**Acceptance Criteria:**
- ✅ `pyproject.toml` lists all required dependencies with pinned versions
- ✅ `uv add` commands documented in README
- ✅ All dependencies resolve without conflicts
- ✅ Optional: `setup/install_dependencies.sh` script available
- ✅ Installation takes < 10 minutes on stable internet

**Definition of Done:**
- [ ] `pyproject.toml` includes:
  - unsloth[colab-new] >= 2025.1
  - transformers >= 4.37.0
  - trl >= 0.8.0
  - textworld >= 1.6.0
  - gymnasium >= 0.29.0
  - torch >= 2.1.0
  - wandb >= 0.16.0
  - datasets >= 2.14.0
  - litellm (for LLM proxy)
- [ ] `uv.lock` generated and committed
- [ ] README has clear installation instructions
- [ ] Verify all imports work: `python -c "from unsloth import FastLanguageModel; ..."`

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| Version conflicts between packages | Installation fails | Use `uv sync` for deterministic resolution, commit `uv.lock` |
| Old cached version prevents install | Wrong version used | Clear cache: `uv cache clean` |
| Network interruption during download | Partial install, confusing errors | Use retry logic, verify all packages downloaded |

---

### US-0.7: Environment Configuration Validation

**Description:**
As a developer, I want to verify environment variables for LLM proxy and wandb are set (or will be set in Phase 1) so that I know the setup is complete.

**Acceptance Criteria:**
- ✅ Script checks for `.env` file or environment variable presence
- ✅ Script validates LLM_PROXY_* variables (if set)
- ✅ Script logs warning if wandb not logged in
- ✅ Script is non-blocking (warning, not error)
- ✅ Script provides instructions for setting variables

**Definition of Done:**
- [ ] Function `verify_environment_config()` in `setup/verify_requirements.py`
- [ ] Returns dict with keys: `env_file_exists`, `llm_proxy_configured`, `wandb_logged_in`
- [ ] Check .env file in project root
- [ ] Check env vars: LLM_PROXY_MODEL, LLM_PROXY_BASE_URL, LLM_PROXY_API_KEY
- [ ] Warn if missing, provide example .env template
- [ ] Optional wandb login (not blocking)

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| .env file has syntax errors | Parse fails | Use python-dotenv library, catch parse errors |
| API key exposed in .env | Security issue | Remind to add .env to .gitignore |
| API key invalid but present | Error in Phase 1 | Don't validate key here, just check presence |

---

### US-0.8: Create Verification Summary Report

**Description:**
As a developer, I want a clear summary report showing all checks passed/failed so that I have confidence the setup is correct.

**Acceptance Criteria:**
- ✅ Script prints human-readable summary table
- ✅ Each check shows status: ✓ PASS or ✗ FAIL
- ✅ Summary shows total checks and pass/fail count
- ✅ Script returns exit code 0 if all critical checks pass
- ✅ Script returns exit code 1 if any critical check fails

**Definition of Done:**
- [ ] `main()` function orchestrates all checks
- [ ] Output format:
  ```
  ╔═══════════════════════════════════════╗
  ║  Phase 0: Setup Verification Report   ║
  ╚═══════════════════════════════════════╝
  
  GPU & CUDA................... ✓ PASS (RTX 3060, 12GB VRAM)
  FunctionGemma Loading........ ✓ PASS (270M params, 4-bit)
  TextWorld & Games............ ✓ PASS (v1.6.0)
  Training Libraries........... ✓ PASS (Unsloth, GRPO)
  PyTorch & CUDA............... ✓ PASS (v2.1.0, CUDA 12.1)
  Dependencies................. ✓ PASS (all resolved)
  Environment Config........... ⚠ WARN (LLM proxy not set yet)
  
  ═════════════════════════════════════════
  Critical Checks: 7/7 PASS
  Optional Checks: 1/1 WARN
  
  ✓ All requirements verified. Ready for Phase 1.
  ```
- [ ] Exit code reflects critical failures only
- [ ] Command: `uv run setup/verify_requirements.py`

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| Long output scrolls off screen | User misses critical info | Add separator and summary at bottom |
| Error messages are cryptic | User can't debug | Add helpful hints for each error |

---

## Integration Checklist

### Pre-Implementation
- [ ] Decide on structure: single file or separate modules in `setup/` directory
- [ ] Choose logging library (built-in `logging` recommended)
- [ ] Plan error recovery strategy (skip vs. exit)

### Implementation
- [ ] Create `setup/` directory structure
- [ ] Implement all 8 user stories
- [ ] Add docstrings to all functions
- [ ] Add type hints to all functions

### Testing
- [ ] Test on machine with GPU available
- [ ] Test on machine without CUDA (should fail gracefully)
- [ ] Test with minimum VRAM (7.5GB)
- [ ] Test with older PyTorch/CUDA versions
- [ ] Test with missing optional dependencies
- [ ] Verify exit codes (0 for success, 1 for critical failure)

### Documentation
- [ ] Add `setup/README.md` with usage instructions
- [ ] Document expected output for each check
- [ ] Add troubleshooting guide
- [ ] Link to Phase 1 next steps

---

## Success Criteria for Phase 0

✅ **All Critical Checks Pass:**
- GPU available with >= 7.5GB VRAM
- FunctionGemma loads successfully
- TextWorld games can be created and executed
- GRPO training libraries available
- PyTorch & CUDA compatible
- All dependencies resolved

✅ **User Can Execute Phase 1:**
- Setup script completes without critical errors
- Output clearly shows what's ready vs. what needs configuration
- Developer has confidence in environment before spending API costs

✅ **Documentation Complete:**
- Clear instructions for first-time setup
- Troubleshooting guide for common failures
- Links to official documentation for each library

---

## Timeline & Resources

**Estimated Time:** 4 hours implementation + 1 hour testing = 0.5 days  
**Owner:** DevOps / ML Engineer  
**Reviewers:** Project Lead  
**Tools:** Python, logging, pytest (for test verification)

---

## Acceptance Criteria for Phase 0 Completion

- [ ] All 8 user stories implemented and tested
- [ ] `uv run setup/verify_requirements.py` completes successfully on developer machine
- [ ] README updated with Phase 0 instructions
- [ ] All functions properly documented with docstrings
- [ ] Type hints on all functions
- [ ] Error handling covers edge cases listed in each story
- [ ] Exit codes correct (0 = success, 1 = critical failure)
- [ ] Team lead approval of setup verification approach

