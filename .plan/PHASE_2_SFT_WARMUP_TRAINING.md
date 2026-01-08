# Phase 2: SFT Warmup Training

**Duration:** 1 day  
**Dependencies:** Phase 0 (Setup) ✓, Phase 1 (Expert Data) ✓  
**Output:** SFT-trained FunctionGemma model (40-50% success rate), training logs, model checkpoints

---

## Overview

This phase performs supervised fine-tuning (SFT) on FunctionGemma-270M using expert trajectories collected in Phase 1. SFT is critical for:
1. Teaching model the XML format (`<think>` and `<action>` tags)
2. Providing strong initialization before GRPO (prevents catastrophic forgetting)
3. Establishing 40-50% baseline success rate
4. Reducing invalid format output during GRPO

**Why SFT is mandatory for 270M models:**
- Without SFT warmup, GRPO gets mostly negative rewards (invalid outputs)
- Small models (270M) easily catastrophically forget what they learned
- SFT provides format consistency that GRPO can then optimize

---

## User Stories

### US-2.1: Load and Prepare Expert Dataset from Phase 1

**Description:**
As a trainer, I want to load expert trajectories from Phase 1 and convert them into SFT training examples so that the model learns from expert demonstrations.

**Acceptance Criteria:**
- ✅ Function loads JSON from `expert_data/expert_trajectories.json`
- ✅ Validates dataset structure (no corrupted records)
- ✅ Filters to successful episodes only (where `won: true`)
- ✅ Creates training example for each step in each episode
- ✅ Format: `{"prompt": str, "completion": str}`
- ✅ Completion includes `<think>` and `<action>` tags exactly as teacher produced
- ✅ Dataset statistics: total examples, distribution by episode length

**Definition of Done:**
- [ ] Function `load_expert_dataset(dataset_path: str)` in `training/prepare_sft_dataset.py`
- [ ] Returns list of episodes with validation
- [ ] Function `episodes_to_sft_examples(episodes: list)` converts to SFT format
- [ ] Returns `Dataset` object from HuggingFace datasets library
- [ ] Each example structure:
  ```python
  {
    "prompt": "You are playing a text adventure...\n\nObservation: ...\nValid commands: ...\n\nChoose your action:",
    "completion": "<think>reasoning here</think>\n<action>command</action>"
  }
  ```
- [ ] Test: load official expert dataset
- [ ] Test: empty dataset handling
- [ ] Test: corrupted record detection

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| Expert dataset file missing | Training can't start | Check file path, provide helpful error with expected location |
| JSON corrupted (invalid syntax) | Loading fails | Wrap in try-except, report line number of error |
| Some episodes incomplete (missing steps) | Inconsistent training data | Validate step count, skip invalid episodes |
| No successful episodes (all failed) | No clean data to train on | Warn and continue (will train on failed episodes too) |
| Dataset too small (< 100 examples) | Insufficient training data | Warn user, suggest more collection |
| Thinking or action fields empty | Empty training data | Filter out, log as invalid |

---

### US-2.2: Create SFT Dataset Format with Prompts

**Description:**
As a trainer, I want well-formatted prompts that context the game state so that the model learns to generate actions in context.

**Acceptance Criteria:**
- ✅ Prompt includes game observation
- ✅ Prompt includes current inventory
- ✅ Prompt includes list of valid commands
- ✅ Prompt has clear instruction to use XML tags
- ✅ Prompt is deterministic (same episode always produces same prompt)
- ✅ Prompt length < 512 tokens (for reasonable sequence length)
- ✅ Completion is thinking + action tags only (no narrative)

**Definition of Done:**
- [ ] Function `create_sft_prompt(step: dict, game_context: dict)` 
- [ ] Template:
  ```
  You are playing a text adventure game. Analyze the situation and choose an action.
  
  Observation: {observation}
  
  Your Inventory: {inventory}
  
  Valid Commands: {comma_separated_commands}
  
  Think about what to do next, then output your thinking and action:
  ```
- [ ] Completion format:
  ```
  <think>{thinking_from_expert}</think>
  <action>{action_from_expert}</action>
  ```
- [ ] Test with various game states
- [ ] Verify prompts are deterministic
- [ ] Measure token length distribution

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| Observation extremely long (>1000 tokens) | Prompt exceeds limits | Truncate observation to 300 chars |
| Valid commands list huge (100+ items) | Prompt unwieldy | Show top 20, add "(and 80 more)" |
| Special characters in observation | Formatting broken | Escape newlines, quotes, etc. |
| Thinking trace extremely long (>200 tokens) | Training on truncated data | Truncate thinking to 150 chars with "..." |
| Action contains special characters | Format broken | Escape properly in JSON |

---

### US-2.3: Load FunctionGemma with Unsloth Optimizations

**Description:**
As a trainer, I want to load FunctionGemma with memory optimizations so that 4-bit quantization works and VRAM usage is minimal.

**Acceptance Criteria:**
- ✅ Load FunctionGemma-270M using Unsloth FastLanguageModel
- ✅ Apply 4-bit quantization
- ✅ Set max_seq_length=1024 (for SFT single-step training)
- ✅ Use dtype=torch.float16
- ✅ Load on device_map="auto"
- ✅ Model loads without OOM error
- ✅ Verify model is on GPU
- ✅ Log model size and VRAM usage

**Definition of Done:**
- [ ] Function `load_functiongemma_for_sft()` in `training/sft_warmup.py`
- [ ] Uses `FastLanguageModel.from_pretrained()`
- [ ] Configuration:
  ```python
  model, tokenizer = FastLanguageModel.from_pretrained(
      model_name="google/functiongemma-270m-it",
      max_seq_length=1024,
      dtype=torch.float16,
      load_in_4bit=True,
  )
  ```
- [ ] Verify GPU device: `assert model.device.type == "cuda"`
- [ ] Log model info:
  ```
  Model: functiongemma-270m-it
  Seq Length: 1024
  Quantization: 4-bit
  Device: cuda:0
  VRAM Usage: ~800MB
  ```

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| 4-bit quantization not supported on GPU | Training impossible | Check GPU compute capability >= 3.5 |
| VRAM insufficient for model | OOM error | Try smaller max_seq_length or different GPU |
| Model download fails (network) | Stuck waiting | Implement retry logic, timeout after 5 mins |
| HuggingFace auth required | Can't download model | Provide clear error with `huggingface-cli login` instruction |
| Incorrect model name | Downloads wrong model | Double-check model_name, verify 270M size |

---

### US-2.4: Add LoRA Adapters for Efficient Training

**Description:**
As a trainer, I want to use LoRA (Low-Rank Adaptation) so that I can train efficiently without updating all 270M parameters.

**Acceptance Criteria:**
- ✅ Add LoRA adapters to model using Unsloth
- ✅ Target modules: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
- ✅ LoRA rank: 16 (balanced between efficiency and expressiveness)
- ✅ LoRA alpha: 16
- ✅ Dropout: 0.0 (recommended for small models)
- ✅ Use Unsloth's gradient checkpointing: "unsloth"
- ✅ Trainable parameters should be < 10M (5% of model size)

**Definition of Done:**
- [ ] Function `add_lora_adapters(model)` or in same load function
- [ ] Uses `FastLanguageModel.get_peft_model()`
- [ ] Configuration:
  ```python
  model = FastLanguageModel.get_peft_model(
      model,
      r=16,
      lora_alpha=16,
      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                     "gate_proj", "up_proj", "down_proj"],
      lora_dropout=0.0,
      use_gradient_checkpointing="unsloth",
  )
  ```
- [ ] Log trainable parameters count
- [ ] Test that gradient flows through LoRA layers

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| Target modules not in model | LoRA setup fails | Print model.named_parameters(), adjust target modules |
| Gradient checkpointing incompatible | Training fails | Try use_gradient_checkpointing=True instead of "unsloth" |
| LoRA rank too small (< 8) | Underfitting, poor performance | Suggest minimum rank=16 |
| LoRA rank too large (> 64) | Overfitting, slow training | Warn if rank > 32 |

---

### US-2.5: Prepare Dataset for SFT Training

**Description:**
As a trainer, I want to format the SFT dataset for the SFTTrainer so that it's ready to use.

**Acceptance Criteria:**
- ✅ Convert SFT examples to "text" format (concatenated prompt + completion)
- ✅ Add pad tokens and attention masks
- ✅ Split into train/validation (80/20 split)
- ✅ Create DataLoader with proper batch size
- ✅ Handle sequence length overflow (truncate/pad to 1024)
- ✅ Verify dataset batches look correct

**Definition of Done:**
- [ ] Function `prepare_training_dataset(sft_examples, val_split=0.2)` in `training/prepare_sft_dataset.py`
- [ ] Format for SFTTrainer:
  ```python
  def format_for_training(examples):
      texts = []
      for prompt, completion in zip(examples['prompt'], examples['completion']):
          text = f"{prompt}\n{completion}"
          texts.append(text)
      return {"text": texts}
  ```
- [ ] Return: `(train_dataset, val_dataset)`
- [ ] Train/val split: 80/20
- [ ] Log: dataset sizes, example batch
- [ ] Test: verify no OOM on batch

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| Dataset too small for 80/20 split | Validation set too tiny | Use min of 100 examples for val set |
| Text concatenation exceeds max_seq_length | Truncation happens silently | Warn if >10% examples truncated |
| Empty examples in dataset | Training on garbage | Filter out empty prompts/completions |
| Batch contains mixed lengths | Padding needed | Let trainer handle padding automatically |

---

### US-2.6: Configure SFT Training Parameters

**Description:**
As a trainer, I want to set appropriate training hyperparameters for SFT so that the model learns format without overfitting.

**Acceptance Criteria:**
- ✅ Batch size: 4 (conservative for 8GB VRAM)
- ✅ Gradient accumulation steps: 4 (effective batch size: 16)
- ✅ Learning rate: 2e-4 (standard for LoRA fine-tuning)
- ✅ Epochs: 3 (avoid overfitting on small dataset)
- ✅ Warmup steps: 50
- ✅ Logging frequency: every 10 steps
- ✅ Checkpoint frequency: every 100 steps
- ✅ Use FP16 precision (not BF16 for older GPUs)

**Definition of Done:**
- [ ] SFTConfig in `training/sft_warmup.py`:
  ```python
  SFTConfig(
      output_dir="./outputs/sft_model",
      per_device_train_batch_size=4,
      gradient_accumulation_steps=4,
      num_train_epochs=3,
      learning_rate=2e-4,
      logging_steps=10,
      save_steps=100,
      warmup_steps=50,
      fp16=True,
      optim="adamw_8bit",  # Memory efficient
  )
  ```
- [ ] Document why each parameter chosen
- [ ] Add validation: assert batch_size <= 4, assert lr <= 1e-3

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| OOM during training | Training crashes | Reduce batch size to 2 or 1 |
| Learning rate too high | Training diverges | Monitor loss curve, restart with lower LR if diverging |
| Too few epochs | Model underfits | Increase to 5 if validation loss not improving |
| Too many epochs | Model overfits to limited data | Early stopping recommended |

---

### US-2.7: Execute SFT Training Loop

**Description:**
As a trainer, I want to run the SFT training loop so that the model learns to generate correct format.

**Acceptance Criteria:**
- ✅ Initialize SFTTrainer with model, tokenizer, dataset, config
- ✅ Start training with `trainer.train()`
- ✅ Log loss every 10 steps
- ✅ Save checkpoints every 100 steps to `outputs/sft_model/checkpoint-{step}`
- ✅ Monitor for divergence (loss increasing consistently)
- ✅ Training should complete without OOM errors
- ✅ Expected final loss: 0.5-0.8 (reasonable for format learning)

**Definition of Done:**
- [ ] Function `run_sft_training()` in `training/sft_warmup.py`
- [ ] Initialize SFTTrainer:
  ```python
  trainer = SFTTrainer(
      model=model,
      tokenizer=tokenizer,
      train_dataset=train_dataset,
      eval_dataset=val_dataset,
      dataset_text_field="text",
      max_seq_length=1024,
      args=SFTConfig(...),
  )
  ```
- [ ] Execute: `trainer.train()`
- [ ] Expected output:
  ```
  Step 10/900  Loss: 2.34
  Step 20/900  Loss: 1.89
  ...
  Step 100/900 Loss: 1.23  [Checkpoint saved]
  ...
  Step 900/900 Loss: 0.65  [Training finished]
  ```
- [ ] Duration: ~30-60 minutes on GPU

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| Loss diverges (increases over time) | Model breaking | Stop training, reduce learning rate, restart |
| Training hangs (no progress for 5 mins) | Need manual intervention | Add timeout, log stack trace |
| Checkpoints not saving | Can't resume if interrupted | Verify output_dir is writable |
| GPU memory leaks | OOM after many steps | Ensure tensors cleared, no accumulation bugs |

---

### US-2.8: Save Trained SFT Model and Tokenizer

**Description:**
As a trainer, I want to save the fine-tuned model and tokenizer so that Phase 3 can load it for reward function testing.

**Acceptance Criteria:**
- ✅ Save model to `outputs/sft_model/final/`
- ✅ Save tokenizer to `outputs/sft_model/final/`
- ✅ Save training config to `outputs/sft_model/final/training_config.json`
- ✅ Model can be loaded with `AutoModelForCausalLM.from_pretrained()`
- ✅ Create symlink/marker: `outputs/sft_model/READY_FOR_GRPO` (flags ready for Phase 4)
- ✅ Log: model size, parameter count, training duration

**Definition of Done:**
- [ ] Function `save_sft_model(model, tokenizer, output_dir)` 
- [ ] Save locations:
  - Model: `outputs/sft_model/final/pytorch_model.bin`
  - Config: `outputs/sft_model/final/config.json`
  - Tokenizer: `outputs/sft_model/final/tokenizer_config.json`
- [ ] Create marker file: `outputs/sft_model/TRAINING_COMPLETE.txt` with timestamp
- [ ] Verify model reloadable:
  ```python
  model_check = AutoModelForCausalLM.from_pretrained(
      "./outputs/sft_model/final"
  )
  ```
- [ ] Log output:
  ```
  ✓ SFT Model saved to outputs/sft_model/final
  - Parameters: 270M
  - Size on disk: 528MB (4-bit + LoRA)
  - Training time: 45 minutes
  - Final loss: 0.67
  ```

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| Save fails (disk full) | Model lost | Check disk space before saving |
| Saved model can't be loaded | Corruption | Verify pytorch_model.bin with file integrity check |
| Config.json missing | Model loading fails | Ensure trainer saves all files |
| LoRA weights not merged | Inference difficult | Keep LoRA separate or merge before saving |

---

### US-2.9: Evaluate SFT Model on Test Set

**Description:**
As a trainer, I want to evaluate the SFT model on the held-out validation set so that I can verify it achieved reasonable performance.

**Acceptance Criteria:**
- ✅ Load trained model
- ✅ Run inference on validation examples
- ✅ Measure format correctness: % outputs with valid `<think>` and `<action>` tags
- ✅ Measure action validity: % actions match admissible commands
- ✅ Expected metrics:
  - Format correctness: > 90%
  - Action validity: > 80%
  - Average generation length: 50-100 tokens
- ✅ Generate sample outputs for manual inspection

**Definition of Done:**
- [ ] Function `evaluate_sft_model(model, tokenizer, val_dataset)` in `training/sft_warmup.py`
- [ ] Returns dict:
  ```python
  {
    "format_correctness": 0.95,  # % with valid tags
    "action_validity": 0.87,     # % valid game commands
    "avg_gen_length": 72,
    "samples": [
      {
        "prompt": "...",
        "generation": "<think>...</think><action>...</action>",
        "format_valid": True,
        "action_valid": True
      },
      ...
    ]
  }
  ```
- [ ] Test on 100 validation examples
- [ ] Log evaluation metrics
- [ ] Save sample outputs: `outputs/sft_model/sample_outputs.json`

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| Model generates truncated outputs | Format test fails | Extend max_length in generate() call |
| Invalid format but semantically good | Metric misleading | Manual inspection helps judge real quality |
| Action is valid but doesn't make sense | Only checking format, not quality | Note this is expected for SFT (GRPO will optimize) |

---

### US-2.10: Document SFT Training & Create Comparison Baseline

**Description:**
As a project manager, I want clear documentation of SFT results so that I can compare with GRPO later.

**Acceptance Criteria:**
- ✅ Create training report: `outputs/sft_model/training_report.md`
- ✅ Report includes:
  - Model: FunctionGemma-270M
  - Training dataset: number of episodes, examples
  - Hyperparameters (batch size, LR, epochs)
  - Final training loss
  - Validation metrics (format %, action %)
  - Training time
  - VRAM usage peak
- ✅ Generate training loss curve plot: `outputs/sft_model/training_loss.png`
- ✅ Save baseline metrics for comparison with GRPO

**Definition of Done:**
- [ ] Markdown report: `outputs/sft_model/training_report.md`
- [ ] Report template:
  ```markdown
  # SFT Training Report
  
  ## Model
  - Base: FunctionGemma-270M
  - Training: SFT with LoRA
  - Final: outputs/sft_model/final
  
  ## Dataset
  - Episodes: 287 from expert trajectories
  - Training examples: 2,451
  - Validation examples: 612
  
  ## Training Configuration
  - Batch size: 4 (accumulated x4 = 16 effective)
  - Learning rate: 2e-4
  - Epochs: 3
  - Warmup: 50 steps
  
  ## Results
  - Final training loss: 0.67
  - Format correctness: 95%
  - Action validity: 87%
  - Training time: 45 minutes
  - Peak VRAM: 6.2GB
  
  ## Conclusion
  Model successfully learned XML format and basic gameplay.
  Ready for GRPO optimization in Phase 4.
  ```
- [ ] Create loss curve with matplotlib, save as PNG

**Edge Cases & Mitigations:**
| Edge Case | Impact | Mitigation |
|-----------|--------|-----------|
| Trainer doesn't save logs | Can't generate loss curve | Manually track loss during training |
| Report missing critical info | Incomplete documentation | Use template and checklist |

---

## Integration Checklist

### Pre-Implementation
- [ ] Verify Phase 1 output exists: `expert_data/expert_trajectories.json`
- [ ] Verify Phase 0 setup complete (GPU, libraries available)
- [ ] Choose VRAM monitoring tool (nvidia-smi)

### Implementation Order
1. US-2.1: Load expert dataset
2. US-2.2: Create SFT prompt format
3. US-2.3: Load FunctionGemma with Unsloth
4. US-2.4: Add LoRA adapters
5. US-2.5: Prepare training dataset
6. US-2.6: Configure training parameters
7. US-2.7: Run training loop
8. US-2.8: Save model
9. US-2.9: Evaluate results
10. US-2.10: Document and report

### Testing
- [ ] Unit tests for dataset loading and formatting
- [ ] Integration test with small dataset (10 examples, 1 epoch)
- [ ] Monitor VRAM during test training
- [ ] Verify trained model can generate text
- [ ] Verify loss decreases over training
- [ ] Test model saving and loading

### Monitoring During Training
- [ ] Watch VRAM usage (should stay < 8GB)
- [ ] Monitor loss (should decrease)
- [ ] Check generation quality samples every 100 steps
- [ ] Watch for divergence or OOM

---

## Success Criteria for Phase 2

✅ **Model Training:**
- SFT training completes without OOM errors
- Final training loss: 0.5-0.8
- Training takes 30-60 minutes on single GPU

✅ **Model Quality:**
- Format correctness: > 90% (valid `<think>` and `<action>` tags)
- Action validity: > 80% (actions match game commands)
- Model can be loaded and generates valid outputs

✅ **Model Saved:**
- Model saved to `outputs/sft_model/final/`
- Can be loaded with HuggingFace transformers
- All files present (pytorch_model.bin, config.json, tokenizer)

✅ **Documentation:**
- Training report generated
- Loss curve plotted
- Evaluation metrics logged
- Ready for Phase 3 and Phase 4

---

## Timeline & Resources

**Estimated Time:** 1 day
- Setup & testing: 2 hours
- Training execution: 1-2 hours (on GPU)
- Evaluation & documentation: 1 hour

**Owner:** ML Engineer  
**Reviewers:** Project Lead  
**Compute:** Single GPU (8GB+), ~1-2 hours wall time

---

## Acceptance Criteria for Phase 2 Completion

- [ ] All 10 user stories implemented
- [ ] Expert dataset loaded and validated
- [ ] Model training completes successfully
- [ ] Final loss: 0.5-0.8
- [ ] SFT model saved to `outputs/sft_model/final/`
- [ ] Evaluation metrics logged (format %, action %)
- [ ] Training report with loss curve generated
- [ ] Model can be loaded and generates valid outputs
- [ ] VRAM usage stayed under 8GB
- [ ] Team lead approval of model quality
- [ ] Ready to proceed to Phase 3 (Environment & Reward)

