# Phase 4: GRPO Training

**Duration:** 2 days  
**Dependencies:** Phase 0 (Setup) ✓, Phase 2 (SFT Model) ✓, Phase 3 (Reward Function) ✓  
**Output:** GRPO-trained FunctionGemma model (60-70% success rate), training logs, reward curves

---

## Overview

This phase optimizes the SFT-warmed model using GRPO (Group Relative Policy Optimization) with execution-based rewards from TextWorld. GRPO generates multiple completions per prompt, computes rewards, and optimizes the policy to maximize game-winning trajectories.

**Key Design Decisions:**
- Episode-level generation: Model generates full trajectories (not single actions)
- Shaped rewards: Progress bonuses, efficiency rewards, action validity penalties
- Generations: 2 per prompt (VRAM-optimized from original 4)
- Gradient accumulation: 16 steps (effective batch size 16 with batch size 1)
- Conservative learning rate: 5e-6 (stability for small models)

---

## User Stories

### US-4.1: Create GRPO Training Dataset

**Description:**
As a trainer, I want to create diverse prompts for GRPO training so that the model sees varied game scenarios.

**Acceptance Criteria:**
- ✅ Generate 200 prompts (one per expected training batch)
- ✅ Distribute prompts across training games (cycle through all games)
- ✅ Each prompt includes:
  - Clear instruction to play text adventure
  - Format instruction (use `<think>` and `<action>` tags)
  - Game identifier (for reward function tracking)
  - Initial context
- ✅ Prompts are deterministic (same seed always generates same dataset)
- ✅ Convert to HuggingFace Dataset with game_indices column for reward tracking

**Definition of Done:**
- [ ] Function `create_grpo_dataset(game_files: list, num_prompts: int = 200)` in `training/train_grpo.py`
- [ ] Returns `Dataset` from datasets library
- [ ] Dataset columns: `prompt`, `game_indices`
- [ ] Prompt template:
  ```
  You are playing a text adventure game. Your goal is to complete the quest by taking a series of actions.

  For each step, think carefully about what to do, then take an action.
  Format: <think>reasoning</think><action>command</action>

  Continue until you win or determine the game is unwinnable.

  Game: {game_name}

  Begin:
  ```
- [ ] Test: load dataset, verify structure
- [ ] Log: dataset size, prompt distribution

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| Insufficient game files | Can't create diverse prompts | Check all games generated in Phase 3 |
| Prompt tokens exceed max | Truncation during training | Count tokens, ensure < 256 (buffer for completion) |
| game_indices out of sync with games | Reward function uses wrong game | Validate 1:1 mapping |

---

### US-4.2: Load SFT-Warmed Model for GRPO

**Description:**
As a trainer, I want to load the SFT-trained model so that GRPO training starts from a strong initialization.

**Acceptance Criteria:**
- ✅ Load model from `outputs/sft_model/final/`
- ✅ Verify model is SFT-trained (from Phase 2)
- ✅ Model loads with Unsloth optimizations
- ✅ LoRA adapters still active
- ✅ Tokenizer loaded
- [ ] Model device placement verified (on GPU)
- [ ] VRAM usage logged

**Definition of Done:**
- [ ] Function `load_sft_model_for_grpo()` in `training/train_grpo.py`
- [ ] Returns: `(model, tokenizer)`
- [ ] Load configuration:
  ```python
  model, tokenizer = FastLanguageModel.from_pretrained(
      model_name="./outputs/sft_model/final",
      max_seq_length=2048,  # Longer for full episodes
      dtype=torch.float16,
      load_in_4bit=True,
  )
  ```
- [ ] Verify: model parameters match SFT model
- [ ] Verify: model on GPU
- [ ] Log: model info and VRAM usage
- [ ] Test: can generate text with model

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| SFT model not found | Training can't start | Check Phase 2 completion, verify file exists |
| SFT model corrupted | Loading fails | Validate model integrity (file checksums) |
| VRAM insufficient at load time | OOM error | Check available VRAM before loading |
| LoRA adapters not loaded | Model resets to base | Verify LoRA files present in checkpoint |

---

### US-4.3: Configure GRPO Trainer

**Description:**
As a trainer, I want to configure GRPO with appropriate hyperparameters so that training is stable and efficient on 8GB VRAM.

**Acceptance Criteria:**
- ✅ GRPOConfig with:
  - per_device_train_batch_size: 1 (critical for VRAM)
  - gradient_accumulation_steps: 16 (effective batch: 16)
  - num_train_epochs: 3
  - num_generations: 2 (VRAM-optimized)
  - learning_rate: 5e-6 (conservative)
  - max_prompt_length: 256
  - max_completion_length: 512 (full episode)
  - warmup_steps: 10
  - logging_steps: 5
  - save_steps: 25
  - gradient_checkpointing: True
  - bf16: True (if supported) or fp16
- ✅ Output directory: `outputs/grpo_model`
- ✅ Reward function integrated
- ✅ Document each parameter choice

**Definition of Done:**
- [ ] Create `GRPOConfig` in `training/train_grpo.py`
- [ ] Configuration object:
  ```python
  grpo_config = GRPOConfig(
      output_dir="./outputs/grpo_model",
      per_device_train_batch_size=1,
      gradient_accumulation_steps=16,
      num_train_epochs=3,
      learning_rate=5e-6,
      num_generations=2,
      max_prompt_length=256,
      max_completion_length=512,
      logging_steps=5,
      save_steps=25,
      warmup_steps=10,
      gradient_checkpointing=True,
      bf16=True,  # or fp16 if bf16 unsupported
  )
  ```
- [ ] Document rationale for each parameter
- [ ] Validate: batch_size small enough, LR conservative
- [ ] Validate: VRAM budget (2GB for generations, etc.)

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| bf16 not supported on GPU | Training fails with dtype error | Fall back to fp16 with try-except |
| max_completion_length too large | OOM during generation | Test with batch size 1, reduce if needed |
| num_generations too high | OOM error | Stick with 2, verified in Phase 0 |
| Learning rate too high | Training diverges | Use conservative 5e-6, monitor reward curve |

---

### US-4.4: Set Up Training Monitoring with Weights & Biases

**Description:**
As a trainer, I want to track training metrics in real-time using Weights & Biases so that I can monitor convergence and catch issues early.

**Acceptance Criteria:**
- ✅ Initialize W&B project: "reasoning-npc"
- ✅ Log hyperparameters
- ✅ Log training metrics: loss, reward, learning_rate
- ✅ Log generation samples (prompts, completions, rewards)
- ✅ Create charts: training loss over time, reward over time
- ✅ Option to disable W&B if not logged in (not blocking)

**Definition of Done:**
- [ ] Initialize W&B in `train_with_grpo()`:
  ```python
  wandb.init(
      project="reasoning-npc",
      name="grpo-functiongemma-270m",
      config={
          "algorithm": "grpo",
          "base_model": "functiongemma-270m-it",
          "num_generations": 2,
          "learning_rate": 5e-6,
      }
  )
  ```
- [ ] GRPOConfig includes `report_to=["wandb"]`
- [ ] Test: training logs appear in W&B dashboard
- [ ] Create custom charts:
  - Reward curve (x: step, y: avg reward per batch)
  - Loss curve (x: step, y: training loss)
  - Success rate over time

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| W&B not installed or not logged in | Logging fails, blocks training | Catch error, warn user, continue without logging |
| Network issue uploading to W&B | Training slows down | Add timeout, make non-blocking |

---

### US-4.5: Implement Custom Generation & Reward Loop

**Description:**
As a trainer, I want a custom training loop that properly integrates generation, reward computation, and policy optimization so that GRPO training works correctly.

**Acceptance Criteria:**
- ✅ For each training batch:
  1. Get prompts from dataset
  2. Generate 2 completions per prompt (different random seeds)
  3. Extract game indices from dataset
  4. Compute rewards for each completion
  5. Pass rewards to GRPOTrainer
  6. Optimizer step
- ✅ Reward computation is batched (4 parallel episodes)
- ✅ Error handling: skip invalid completions gracefully
- ✅ Logging: track success rate in training

**Definition of Done:**
- [ ] GRPOTrainer initialization in `training/train_grpo.py`
- [ ] Trainer configuration:
  ```python
  trainer = GRPOTrainer(
      model=model,
      tokenizer=tokenizer,
      train_dataset=dataset,
      reward_funcs=[reward_fn],  # Single reward function
      args=grpo_config,
  )
  ```
- [ ] Trainer.train() executes full training loop
- [ ] Logging every 5 steps shows:
  - Step number
  - Avg reward per batch
  - Training loss
  - Learning rate
- [ ] Test on 1 epoch with small dataset first

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| Reward computation fails on step 100 | Training crashes | Add try-catch in reward function, log error |
| Generation produces invalid format | Parsing fails, no reward | Return -1.0 reward for malformed output |
| Training loss diverges | Model breaking, can't recover | Lower learning rate, reduce gradient accumulation |
| Out of memory mid-epoch | Training stops | Reduce batch accumulation, reduce max_completion_length |

---

### US-4.6: Monitor Training Dynamics & Reward Curve

**Description:**
As a trainer, I want to track training progress in real-time so that I can detect issues (divergence, overfitting, collapse) early.

**Acceptance Criteria:**
- ✅ Print progress every 5 steps showing:
  - Step number
  - Reward (avg of batch)
  - Training loss
  - Learning rate
  - Generation quality (% with valid actions)
- ✅ Create moving average of rewards (window: 20 steps)
- ✅ Warn if reward diverging (moving avg going down for 10+ steps)
- ✅ Save checkpoint every 25 steps
- ✅ Expected reward progression:
  - Step 0-50: High variance, initial improvement
  - Step 50-200: Steady improvement, variance decreasing
  - Step 200+: Convergence, rewards stabilize

**Definition of Done:**
- [ ] Custom training callback or hook in trainer
- [ ] Logging format:
  ```
  Step 5:   Reward: +6.2  Loss: 1.23  LR: 5e-6  Valid%: 92%
  Step 10:  Reward: +7.1  Loss: 1.18  LR: 5e-6  Valid%: 94%
  Step 15:  Reward: +8.3  Loss: 1.12  LR: 5e-6  Valid%: 95%
  ...
  Step 100: Reward: +9.8  Loss: 0.89  LR: 5e-6  Valid%: 96%
  ```
- [ ] Track moving average (20-step window)
- [ ] Alert if moving avg decreases for 10+ steps
- [ ] Save progress to `outputs/grpo_model/training_progress.json`

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| Rewards extremely noisy (vary 0 to 15) | Hard to interpret | Expected; use moving average for trend |
| Early warning triggers false positive | Unnecessary pause | Require 20 steps of decline, not just 10 |
| Loss increases while reward increases | Contradictory signals | Expected; reward is what matters for GRPO |

---

### US-4.7: Implement Gradient Clipping & Numerical Stability

**Description:**
As a trainer, I want gradient clipping and numerical stability checks so that training doesn't diverge due to gradient explosion.

**Acceptance Criteria:**
- ✅ Enable gradient clipping: max_grad_norm = 1.0
- ✅ Monitor gradient norms every 10 steps
- ✅ Warn if gradients exceed 0.5 (even if clipped)
- ✅ Check for NaN/Inf in loss or gradients
- ✅ Document why these thresholds chosen

**Definition of Done:**
- [ ] GRPOConfig includes: `max_grad_norm=1.0`
- [ ] Logging includes gradient norm stats
- [ ] Check each training step:
  ```python
  if torch.isnan(loss) or torch.isinf(loss):
      print("⚠️ NaN loss detected, investigate rewards")
  ```
- [ ] Log gradient norm every 10 steps:
  ```
  Step 50: Max Gradient Norm: 0.23 ✓
  Step 60: Max Gradient Norm: 0.82 ⚠️ (high but stable)
  ```

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| Gradient clipping too aggressive (max_grad_norm < 0.5) | Underfitting | Increase to 1.0 or 2.0 |
| Gradient explosion (norm > 5.0) | Training diverges | Lower learning rate, check reward computation |
| NaN loss | Training completely broken | Reset from checkpoint, debug reward function |

---

### US-4.8: Implement Checkpointing & Resume Capability

**Description:**
As a trainer, I want to save checkpoints regularly and resume from them so that long training can survive interruptions.

**Acceptance Criteria:**
- ✅ Save checkpoint every 25 steps
- ✅ Checkpoints saved to: `outputs/grpo_model/checkpoint-{step}/`
- ✅ Save full training state:
  - Model and LoRA weights
  - Optimizer state
  - Training arguments
  - Random seed for reproducibility
- ✅ Track latest checkpoint for resume
- ✅ Allow resume with: `--resume-from-checkpoint`
- ✅ Test: interrupt training, resume from checkpoint, verify convergence continues

**Definition of Done:**
- [ ] GRPOConfig includes: `save_steps=25`
- [ ] Checkpoints automatically saved by trainer
- [ ] Latest checkpoint tracked in `outputs/grpo_model/latest_checkpoint.txt`
- [ ] Resume capability in main function:
  ```python
  if resume_from_checkpoint:
      checkpoint_path = find_latest_checkpoint("./outputs/grpo_model")
      trainer.train(resume_from_checkpoint=checkpoint_path)
  ```
- [ ] Test: train for 100 steps, interrupt, resume, verify loss continues downward

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| Checkpoint corrupted | Resume fails | Keep 2 most recent checkpoints, use fallback |
| Disk space fills up | Can't save checkpoint | Monitor disk space, warn at 80% |
| Wrong checkpoint loaded | Training starts from wrong point | Verify checkpoint step number before loading |

---

### US-4.9: Save Final GRPO Model

**Description:**
As a trainer, I want to save the final trained model so that Phase 5 can evaluate it.

**Acceptance Criteria:**
- ✅ Save to: `outputs/grpo_model/final/`
- ✅ Save model, tokenizer, and training config
- ✅ Can be loaded with HuggingFace transformers
- ✅ Create marker file: `outputs/grpo_model/TRAINING_COMPLETE.txt`
- [ ] Log: final reward, final loss, training duration
- ✅ Verify model can generate text (quick sanity check)

**Definition of Done:**
- [ ] After training completes, save final model:
  ```python
  model.save_pretrained("./outputs/grpo_model/final")
  tokenizer.save_pretrained("./outputs/grpo_model/final")
  ```
- [ ] Save config:
  ```python
  {
      "base_model": "functiongemma-270m-it",
      "training_algorithm": "grpo",
      "final_reward": 9.8,
      "final_loss": 0.89,
      "epochs": 3,
      "total_steps": 300,
      "timestamp": "2025-01-09T15:30:00Z"
  }
  ```
- [ ] Test reload and generate

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| Insufficient disk space | Save fails | Check available space before saving |
| Model file corrupted | Can't load | Verify file integrity (file size, checksums) |
| LoRA weights not saved | Model inference uses base weights | Ensure merge or separate LoRA files saved |

---

### US-4.10: Generate Training Report & Visualizations

**Description:**
As a project manager, I want clear training report and charts so that we can document progress for portfolio.

**Acceptance Criteria:**
- ✅ Create training report: `outputs/grpo_model/training_report.md`
- ✅ Generate reward curve plot
- ✅ Generate loss curve plot
- ✅ Generate success rate over time
- ✅ Comparison table: base model vs SFT vs GRPO
- ✅ Key metrics summary

**Definition of Done:**
- [ ] Report file: `outputs/grpo_model/training_report.md`
- [ ] Report content:
  ```markdown
  # GRPO Training Report
  
  ## Model & Configuration
  - Base: FunctionGemma-270M (SFT-warmed)
  - Algorithm: GRPO (Group Relative Policy Optimization)
  - Training steps: 300 (3 epochs × 100 prompts)
  
  ## Training Results
  - Final reward: 9.8 (avg of last 20 steps)
  - Final loss: 0.89
  - Training time: 4 hours
  - Peak VRAM: 7.8GB
  - Convergence: Yes (reward stabilized at step 200+)
  
  ## Performance Metrics
  - Valid action format: 98%
  - Successful trajectories: 72%
  - Avg steps to win: 8.2
  
  ## Comparison
  | Model | Success Rate | Valid Actions | Avg Steps |
  |-------|--------------|---------------|-----------|
  | Base  | 15%          | 40%           | N/A       |
  | SFT   | 45%          | 95%           | 12.3      |
  | GRPO  | 72%          | 98%           | 8.2       |
  
  ## Conclusion
  GRPO successfully optimized the SFT model, achieving 72% success rate,
  a 1.6x improvement over SFT and 4.8x over base model.
  ```
- [ ] Generate plots:
  - Reward curve (line plot)
  - Loss curve (line plot)
  - Success rate over time (line plot)
  - 3-way comparison bars (base vs SFT vs GRPO)

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| Training logs incomplete | Missing metrics for report | Save all metrics to JSON during training |
| Plot generation fails | No visualizations | Catch matplotlib errors, provide text summary |

---

## Integration Checklist

### Pre-Implementation
- [ ] Verify Phase 3 outputs exist:
  - `tw_games/simple_0.ulx` through `complex_4.ulx`
  - `tw_games/test/` games for evaluation
  - Reward function working and tested
- [ ] Verify SFT model saved to `outputs/sft_model/final/`
- [ ] Set up W&B project (optional but recommended)

### Implementation Order
1. US-4.1: Create GRPO dataset
2. US-4.2: Load SFT model
3. US-4.3: Configure GRPO trainer
4. US-4.4: Set up W&B monitoring
5. US-4.5: Implement training loop
6. US-4.6: Monitor training dynamics
7. US-4.7: Implement gradient stability
8. US-4.8: Checkpointing & resume
9. US-4.9: Save final model
10. US-4.10: Generate report

### Testing
- [ ] Unit test: GRPO dataset creation
- [ ] Unit test: model loading
- [ ] Integration test: one training step (verify reward computed)
- [ ] Small training run: 1 epoch on 10 prompts (should not crash)
- [ ] Monitor: VRAM usage during training (should stay < 8GB)
- [ ] Checkpoint test: train 50 steps, interrupt, resume (verify loss continues)

### Training Run
- [ ] Full training: 3 epochs × 100 prompts = 300 steps
- [ ] Expected duration: 3-4 hours on single GPU
- [ ] Expected reward: improvement from SFT baseline
- [ ] Monitor W&B dashboard for anomalies

---

## Success Criteria for Phase 4

✅ **Training Execution:**
- Training completes 3 epochs without OOM errors
- No divergence or NaN loss
- Reward curve shows improvement trend
- Checkpoints saved successfully

✅ **Model Quality:**
- Final success rate: 60-70% on training games
- Valid action format: > 95%
- Action validity (in game commands): > 90%
- Improvement over SFT baseline: visible in metrics

✅ **Resource Usage:**
- VRAM stayed < 8GB throughout
- Training completed in expected time (~3-4 hours)
- No memory leaks

✅ **Model Saved:**
- Final model at `outputs/grpo_model/final/`
- Can be loaded and generates text
- Training config saved

✅ **Documentation:**
- Training report generated
- Loss and reward curves plotted
- Comparison with baseline clear

---

## Timeline & Resources

**Estimated Time:** 2 days
- Implementation: 4 hours
- Training execution: 3-4 hours (on GPU)
- Evaluation & documentation: 2 hours

**Owner:** ML Engineer  
**Reviewers:** Project Lead  
**Compute:** Single 8GB+ GPU, ~4 hours wall time

---

## Acceptance Criteria for Phase 4 Completion

- [ ] All 10 user stories implemented
- [ ] GRPO training completes successfully
- [ ] Final model saved to `outputs/grpo_model/final/`
- [ ] Reward curve shows improvement trend
- [ ] Success rate: 60-70% on training games
- [ ] VRAM usage: stayed < 8GB
- [ ] Training report generated with metrics
- [ ] Loss and reward curves plotted
- [ ] Checkpoint/resume tested
- [ ] Team lead approval of training results
- [ ] Ready to proceed to Phase 5 (Evaluation)

