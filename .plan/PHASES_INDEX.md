# Game NPC Project: Complete Phase Breakdown

**Project:** Reasoning NPC - GRPO-Trained Text Game Agent  
**Duration:** 7 days (6.5 days implementation + 0.5 buffer)  
**Architecture:** Imitation Learning → SFT → GRPO Pipeline  
**Target:** 70% success rate on TextWorld games with 270M parameter model

---

## 📋 Quick Navigation

| Phase | Duration | Goal | Status | Link |
|-------|----------|------|--------|------|
| **Phase 0** | 0.5 days | Setup & Validation | 📄 [Details](./PHASE_0_SETUP_VALIDATION.md) | ✅ Foundational |
| **Phase 1** | 1.5 days | Expert Data Collection | 📄 [Details](./PHASE_1_EXPERT_DATA_COLLECTION.md) | 🎓 Data Collection |
| **Phase 2** | 1 day | SFT Warmup Training | 📄 [Details](./PHASE_2_SFT_WARMUP_TRAINING.md) | 🏋️ Supervised Learning |
| **Phase 3** | 1 day | Environment & Reward | 📄 [Details](./PHASE_3_ENVIRONMENT_REWARD_FUNCTION.md) | 🎮 Setup |
| **Phase 4** | 2 days | GRPO Training | 📄 [Details](./PHASE_4_GRPO_TRAINING.md) | 🤖 RL Training |
| **Phase 5** | 1 day | Evaluation & Comparison | 📄 [Details](./PHASE_5_EVALUATION_COMPARISON.md) | 📊 Portfolio |

---

## 🎯 Project Overview

### Problem Statement
Small language models (270M parameters) struggle to learn game-playing tasks through direct RL due to:
- Sparse rewards (only at game end)
- State restoration complexity
- Training instability on small models
- Lack of interpretable reasoning

### Solution Approach
A three-stage training pipeline:
1. **Phase 1:** LLM teacher generates expert gameplay trajectories
2. **Phase 2:** SFT warmup to learn XML format and basic gameplay
3. **Phase 4:** GRPO optimization with execution-based rewards

### Expected Outcomes
- **Base Model:** 10-15% success rate (random baseline)
- **SFT Model:** 40-50% success rate (format learned)
- **GRPO Model:** 60-70% success rate (optimized through RL)
- **Improvement:** 7x over base model

---

## 📊 Phase Breakdown

### Phase 0: Setup & Validation (0.5 days)
**Goal:** Verify all technical prerequisites before expensive operations

**Key Deliverables:**
- ✅ GPU availability and VRAM confirmation (7.5GB+)
- ✅ FunctionGemma model loads with 4-bit quantization
- ✅ TextWorld and game generation working
- ✅ GRPO libraries (Unsloth, TRL) available
- ✅ All dependencies resolved without conflicts

**User Stories:** 8
- US-0.1: GPU & CUDA check
- US-0.2: FunctionGemma loading test
- US-0.3: TextWorld installation
- US-0.4: Unsloth & GRPO libraries
- US-0.5: PyTorch & CUDA compatibility
- US-0.6: Dependencies installation
- US-0.7: Environment configuration
- US-0.8: Verification summary report

**Success Criteria:**
- All critical checks pass (exit code 0)
- Clear summary report shows what's ready vs. what needs setup
- Developer has confidence in environment

**Output Files:**
- `setup/verify_requirements.py` - Verification script

---

### Phase 1: Expert Data Collection (1.5 days)
**Goal:** Generate 300-500 expert trajectories using LLM proxy teacher

**Key Deliverables:**
- ✅ 300+ expert game trajectories collected
- ✅ 50%+ success rate in expert play (winning games)
- ✅ Diverse game states (not just initial states)
- ✅ Structured JSON dataset ready for SFT
- ✅ Cost tracked and within budget
- ✅ Resume capability from checkpoints

**User Stories:** 10
- US-1.1: LLM proxy teacher interface
- US-1.2: Game prompt formatting
- US-1.3: Response parsing (XML tags)
- US-1.4: Action validation
- US-1.5: Single episode execution
- US-1.6: Multi-episode collection
- US-1.7: Dataset save & validation
- US-1.8: Cost tracking
- US-1.9: Failure recovery
- US-1.10: Entry point & CLI

**Critical Edge Cases Handled:**
| Issue | Solution |
|-------|----------|
| API timeout | Retry logic with exponential backoff |
| Invalid actions | Fuzzy matching against admissible commands |
| Partial collection interrupted | Incremental checkpoint saves |
| API costs exceed budget | Start with 100 episodes, scale cautiously |
| Teacher fails on step N | Continue to next step (no abort) |

**Output Files:**
- `expert_data/expert_trajectories.json` - Main dataset
- `expert_data/statistics.json` - Collection statistics
- `expert_data/cost_report.txt` - Budget tracking

**Expected Metrics:**
- Episodes collected: 300+
- Success rate: 50-65%
- Total transitions: 3000-5000
- API calls: 3000-5000
- Estimated cost: $30-50

---

### Phase 2: SFT Warmup Training (1 day)
**Goal:** Fine-tune model on expert trajectories to learn format and basic gameplay

**Key Deliverables:**
- ✅ SFT-trained model with 40-50% success baseline
- ✅ Model learns XML format (`<think>` and `<action>` tags)
- ✅ Valid action format > 90%
- ✅ Training loss converges to 0.5-0.8
- ✅ VRAM usage < 8GB throughout

**User Stories:** 10
- US-2.1: Load expert dataset
- US-2.2: Create SFT prompt format
- US-2.3: Load FunctionGemma with Unsloth
- US-2.4: Add LoRA adapters
- US-2.5: Prepare training dataset
- US-2.6: Configure SFT parameters
- US-2.7: Execute training loop
- US-2.8: Save model & tokenizer
- US-2.9: Evaluate on validation set
- US-2.10: Generate training report

**Critical Edge Cases Handled:**
| Issue | Solution |
|-------|----------|
| 4-bit quantization OOM | Reduce batch size to 1 |
| Learning rate too high | Monitor loss curve, restart if diverging |
| Dataset too small for validation split | Use minimum 100 examples for validation |
| Corrupted model file | Verify pytorch_model.bin integrity |

**Output Files:**
- `outputs/sft_model/final/` - Trained model checkpoint
- `outputs/sft_model/training_report.md` - Results and metrics
- `outputs/sft_model/training_loss.png` - Loss curve visualization

**Expected Metrics:**
- Final training loss: 0.65-0.75
- Format correctness: 95%+
- Action validity: 85%+
- Training time: 45-60 minutes
- Success rate on validation: 40-50%

---

### Phase 3: Environment & Reward Function (1 day)
**Goal:** Set up TextWorld games and episode-level reward function for GRPO

**Key Deliverables:**
- ✅ 15 training games (3 difficulties × 5 games each)
- ✅ 5 test games (held-out for evaluation)
- ✅ Episode-level reward function working
- ✅ Reward computation < 1 second per episode
- ✅ Integration test passing

**User Stories:** 10
- US-3.1: Generate training game corpus
- US-3.2: TextWorld environment wrapper
- US-3.3: Design reward function
- US-3.4: Episode-level reward computation
- US-3.5: GRPO-compatible reward function
- US-3.6: Test reward function on SFT outputs
- US-3.7: Generate test games
- US-3.8: Integration test
- US-3.9: Benchmark performance
- US-3.10: Documentation

**Critical Edge Cases Handled:**
| Issue | Solution |
|-------|----------|
| Game generation fails for some seeds | Try next seed, report failures |
| State restoration complexity | Use episode-level generation (no restoration needed) |
| Reward computation hangs | Enforce max_steps=20 hard limit |
| Environment resource leak | Use context managers and explicit close() |
| Large environment pools | Cache game environments when possible |

**Output Files:**
- `tw_games/simple_*.ulx`, `medium_*.ulx`, `complex_*.ulx` - Training games
- `tw_games/test/simple_*.ulx`, etc. - Test games
- `environments/game_wrapper.py` - Environment wrapper
- `training/reward_function.py` - Reward computation
- `environments/README.md` - Design documentation

**Reward Structure:**
```
+10: Game won
-3: Game lost/timeout
+0.5: Each valid action with progress
-0.5: Invalid action
+2: Efficiency bonus (win ≤ 10 steps)
```

**Expected Metrics:**
- All games playable: ✓
- Reward computation time: 0.3-0.5s per episode
- Expected reward range: -5 to +15

---

### Phase 4: GRPO Training (2 days)
**Goal:** Optimize SFT model using GRPO with execution-based rewards

**Key Deliverables:**
- ✅ GRPO-trained model with 60-70% success rate
- ✅ Reward curve shows improvement trend
- ✅ Training converges without divergence
- ✅ VRAM stayed < 8GB
- ✅ Model checkpoints saved every 25 steps

**User Stories:** 10
- US-4.1: Create GRPO dataset
- US-4.2: Load SFT-warmed model
- US-4.3: Configure GRPO trainer
- US-4.4: Setup W&B monitoring
- US-4.5: Training loop implementation
- US-4.6: Monitor training dynamics
- US-4.7: Gradient clipping & stability
- US-4.8: Checkpointing & resume
- US-4.9: Save final model
- US-4.10: Generate training report

**Critical Edge Cases Handled:**
| Issue | Solution |
|-----------|----------|
| Reward diverges (decreasing) | Lower learning rate, reduce gradient accumulation |
| Loss becomes NaN | Reset from checkpoint, debug reward function |
| Generation produces no actions | Return -1.0 penalty reward |
| Gradient explosion | Clip to max_grad_norm=1.0, monitor norms |
| Training interrupted | Resume from latest checkpoint |

**GRPO Configuration:**
```python
GRPOConfig(
    per_device_train_batch_size=1,
    gradient_accumulation_steps=16,  # Effective batch: 16
    num_generations=2,  # VRAM optimized
    learning_rate=5e-6,  # Conservative
    num_train_epochs=3,
    max_completion_length=512,  # Full episode
    gradient_checkpointing=True,
)
```

**Output Files:**
- `outputs/grpo_model/final/` - Trained model
- `outputs/grpo_model/training_report.md` - Results
- `outputs/grpo_model/training_loss.png` - Loss curve
- `outputs/grpo_model/reward_curve.png` - Reward curve
- Checkpoints: `outputs/grpo_model/checkpoint-100/`, etc.

**Expected Metrics:**
- Final success rate: 60-70%
- Reward improvement: +20-25 over SFT
- Training time: 3-4 hours
- Peak VRAM: 7.8GB

---

### Phase 5: Evaluation & Comparison (1 day)
**Goal:** Evaluate all three models and create portfolio-quality documentation

**Key Deliverables:**
- ✅ Base model evaluated: ~10% success
- ✅ SFT model evaluated: ~45% success
- ✅ GRPO model evaluated: ~70% success
- ✅ Comparison report with analysis
- ✅ Publication-quality visualizations
- ✅ Portfolio summary and demo

**User Stories:** 10
- US-5.1: Model evaluation pipeline
- US-5.2: Evaluate base model
- US-5.3: Evaluate SFT model
- US-5.4: Evaluate GRPO model
- US-5.5: Per-game analysis
- US-5.6: Comparison report
- US-5.7: Visualizations
- US-5.8: Sample generations
- US-5.9: Portfolio summary
- US-5.10: Jupyter demo

**Portfolio Highlights:**
- **7x improvement:** Base 10% → GRPO 70%
- **Efficiency:** 31% fewer steps with GRPO (11.3 → 7.8)
- **Format stability:** Maintained 95%+ valid actions
- **VRAM optimized:** Fits on 8GB GPU

**Critical Edge Cases Handled:**
| Issue | Solution |
|-----------|----------|
| Model load fails in eval | Catch and log, skip that model |
| Insufficient test games | Use available games, note in report |
| Extremely noisy rewards | Use moving average for trend analysis |
| Visualization rendering fails | Provide text summary as fallback |

**Output Files:**
- `outputs/evaluation/base_model_results.json`
- `outputs/evaluation/sft_model_results.json`
- `outputs/evaluation/grpo_model_results.json`
- `outputs/evaluation/COMPARISON_REPORT.md` - Technical analysis
- `outputs/evaluation/PORTFOLIO_SUMMARY.md` - High-level overview
- `outputs/evaluation/model_comparison.png` - 2×2 grid (300 DPI)
- `outputs/evaluation/sample_generations.md` - Example traces
- `outputs/evaluation/demo.ipynb` - Interactive notebook

**Expected Metrics:**
| Model | Success | Valid % | Efficiency |
|-------|---------|---------|-----------|
| Base | 10% | 42% | N/A |
| SFT | 45% | 91% | 11.3 steps |
| GRPO | 70% | 95% | 7.8 steps |

---

## 🔄 Dependencies & Flow

```
Phase 0 (Setup)
    ↓
Phase 1 (Expert Data) ──→ Phase 2 (SFT Training)
                               ↓
                         Phase 3 (Reward Function)
                               ↓
                         Phase 4 (GRPO Training)
                               ↓
                         Phase 5 (Evaluation)
```

**Critical Path:**
- Phase 0 must complete first (setup foundation)
- Phase 1 must complete before Phase 2 (need expert data)
- Phase 2 must complete before Phase 4 (need SFT model)
- Phase 3 can run in parallel with Phase 2 (independent setup)
- Phase 4 requires Phase 2 and Phase 3 complete
- Phase 5 requires Phase 4 complete

---

## 🎯 Success Criteria by Phase

### Phase 0: ✅ All prerequisites verified
- GPU with 7.5GB+ VRAM
- FunctionGemma loads successfully
- TextWorld working
- All libraries available
- Environment configured

### Phase 1: ✅ 300+ expert trajectories collected
- Success rate 50%+
- Dataset validates (0 corrupted)
- Cost within budget
- Resume capability tested
- Data ready for Phase 2

### Phase 2: ✅ SFT model trained
- Loss converges 0.5-0.8
- Format correctness 95%+
- Success rate 40-50%
- VRAM < 8GB
- Model saved and loadable

### Phase 3: ✅ Environment and reward working
- 15 training games generated
- 5 test games generated
- All games playable
- Reward function < 1s per episode
- Integration test passing

### Phase 4: ✅ GRPO training completes
- No divergence or OOM
- Reward curve improves
- Success rate 60-70%
- VRAM stayed < 8GB
- Model saved with checkpoint

### Phase 5: ✅ Portfolio complete
- All three models evaluated
- Clear 7x improvement demonstrated
- Report written and reviewed
- Visualizations generated
- Jupyter demo functional

---

## 📈 Expected Progression

```
Success Rate Over Time:
│
│                                      ✅ GRPO: 70%
│                              ╱────────╱
│                      ╱────────╱
│ ✅ SFT: 45%    ╱────────╱
│  ╱─────╱
│ ╱
│ ✅ Base: 10%
└─────────────────────────────────
  Day 1    Day 2    Day 3    Day 5    Day 7
  Phase 0  Phase 1  Phase 2  Phase 4  Phase 5
```

---

## 🛠️ Technology Stack

| Component | Technology | Version |
|-----------|-----------|---------|
| **Model** | FunctionGemma-270M | HuggingFace |
| **Training** | Unsloth + TRL | 2025.1+ |
| **RL Algorithm** | GRPO | TRL 0.8.0+ |
| **Games** | TextWorld | 1.6.0+ |
| **Infrastructure** | PyTorch | 2.1.0+ |
| **Monitoring** | Weights & Biases | 0.16.0+ |
| **Hardware** | Single GPU | 8GB+ VRAM |

---

## 📝 File Structure After Completion

```
game-npc/
├── PHASE_0_SETUP_VALIDATION.md
├── PHASE_1_EXPERT_DATA_COLLECTION.md
├── PHASE_2_SFT_WARMUP_TRAINING.md
├── PHASE_3_ENVIRONMENT_REWARD_FUNCTION.md
├── PHASE_4_GRPO_TRAINING.md
├── PHASE_5_EVALUATION_COMPARISON.md
├── PHASES_INDEX.md                    # This file
│
├── setup/
│   ├── __init__.py
│   └── verify_requirements.py
│
├── data_collection/
│   ├── __init__.py
│   ├── teacher_agent.py
│   └── collect_expert_data.py
│
├── environments/
│   ├── __init__.py
│   ├── game_generator.py
│   ├── game_wrapper.py
│   └── README.md
│
├── training/
│   ├── __init__.py
│   ├── prepare_sft_dataset.py
│   ├── sft_warmup.py
│   ├── reward_function.py
│   ├── train_grpo.py
│   └── REWARD_FUNCTION.md
│
├── evaluation/
│   ├── __init__.py
│   ├── compare_models.py
│   └── visualize_results.py
│
├── tests/
│   ├── test_teacher_agent.py
│   ├── test_reward_function.py
│   └── test_phase3_integration.py
│
├── expert_data/
│   ├── expert_trajectories.json
│   ├── statistics.json
│   ├── checkpoint_latest.json
│   └── cost_report.txt
│
├── tw_games/
│   ├── simple_0.ulx
│   ├── simple_1.ulx
│   ├── ... (15 total)
│   └── test/
│       ├── simple_0.ulx
│       └── ... (5 total)
│
├── outputs/
│   ├── sft_model/
│   │   ├── final/
│   │   │   ├── pytorch_model.bin
│   │   │   ├── config.json
│   │   │   └── tokenizer_config.json
│   │   ├── training_report.md
│   │   └── training_loss.png
│   │
│   ├── grpo_model/
│   │   ├── final/
│   │   │   ├── pytorch_model.bin
│   │   │   └── config.json
│   │   ├── checkpoint-100/
│   │   ├── checkpoint-200/
│   │   ├── training_report.md
│   │   ├── training_loss.png
│   │   └── reward_curve.png
│   │
│   └── evaluation/
│       ├── base_model_results.json
│       ├── sft_model_results.json
│       ├── grpo_model_results.json
│       ├── COMPARISON_REPORT.md
│       ├── PORTFOLIO_SUMMARY.md
│       ├── model_comparison.png
│       ├── sample_generations.md
│       ├── per_game_performance.json
│       └── demo.ipynb
│
├── pyproject.toml
├── uv.lock
├── README.md                          # Main project README
├── IMPLEMENTATION_PLAN.md             # Original plan
└── main.py                            # CLI orchestration
```

---

## 🚀 Getting Started

### Quick Setup
```bash
# 1. Verify environment (Phase 0)
uv run setup/verify_requirements.py

# 2. Collect expert data (Phase 1)
uv run python data_collection/main.py --num-episodes 300

# 3. Train SFT (Phase 2)
uv run python training/sft_warmup.py

# 4. Generate games (Phase 3)
uv run python environments/game_generator.py

# 5. Train GRPO (Phase 4)
uv run python training/train_grpo.py

# 6. Evaluate (Phase 5)
uv run python evaluation/compare_models.py
```

### Or Run All Phases
```bash
uv run main.py --phases all
```

### Run Individual Phase
```bash
uv run main.py --phase 2  # Run only SFT training
```

---

## 📊 Key Metrics Dashboard

**Model Performance:**
- ✅ Success Rate: 10% → 70% (7x improvement)
- ✅ Valid Actions: 42% → 95% (format learning)
- ✅ Efficiency: 11.3 → 7.8 steps (31% faster)

**Resource Usage:**
- ✅ VRAM: Peak 7.8GB (under 8GB limit)
- ✅ Training Time: 6-7 hours total
- ✅ API Cost: $30-50
- ✅ Disk Space: ~2GB outputs

**Quality Metrics:**
- ✅ Format Correctness: 97-98%
- ✅ Test Set Performance: 70% success
- ✅ Convergence: Smooth, no divergence
- ✅ Reproducibility: Fixed seeds, documented

---

## ⚠️ Common Issues & Solutions

| Issue | Phase | Solution |
|-------|-------|----------|
| CUDA not available | 0 | Install NVIDIA drivers, check `nvidia-smi` |
| OOM during training | 2/4 | Reduce batch size to 1, increase accumulation |
| LLM API costs high | 1 | Start with 100 episodes, scale up |
| Game generation fails | 3 | Verify TextWorld, Java installed |
| GRPO diverges | 4 | Lower learning rate 5e-6 → 1e-6 |
| Model won't load | 5 | Check file permissions, VRAM available |

---

## 🎓 Learning Outcomes

By completing all 5 phases, you'll understand:
- **RLHF & GRPO:** Modern RL techniques for LLMs
- **Imitation Learning:** Teacher-student training pipeline
- **Reward Engineering:** Designing rewards that drive desired behavior
- **VRAM Optimization:** 4-bit quantization, gradient checkpointing
- **Portfolio Development:** Documenting technical work professionally

---

## 📞 Project Support

- **Phase 0 Issues:** Check GPU drivers, CUDA version
- **Phase 1 Issues:** Verify API key, budget tracking
- **Phase 2 Issues:** Monitor loss curve, VRAM during training
- **Phase 3 Issues:** Verify TextWorld installation, game playability
- **Phase 4 Issues:** Check reward function speed, monitor W&B
- **Phase 5 Issues:** Ensure all models saved, files accessible

---

**Last Updated:** January 7, 2025  
**Status:** ✅ Ready for Implementation  
**Estimated Completion:** 7 days from start

