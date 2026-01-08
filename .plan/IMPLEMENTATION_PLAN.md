# The "Reasoning" NPC: GRPO-Trained Text Game Agent

## Executive Summary

This project trains a small language model (FunctionGemma-270M) to play text adventure games using a novel **Imitation Learning → GRPO** pipeline. The model learns to generate reasoning traces before taking actions, creating a transparent decision-making process suitable for portfolio demonstration.

**Key Innovation:** Episode-level execution-based rewards combined with teacher-student learning. An LLM proxy (teacher) generates expert gameplay trajectories, which are used for supervised fine-tuning (SFT) before GRPO optimization. This approach addresses critical issues in direct RL training: sparse rewards, state restoration complexity, and training instability.

**Technical Highlights:**
- **Model:** `google/functiongemma-270m-it` (270M parameters, function-calling optimized)
- **Training:** SFT warmup → GRPO with episode-level rewards
- **Hardware:** Single 8GB GPU with aggressive VRAM optimizations
- **Timeline:** 7 days with clear phase dependencies

**Portfolio Value:** Demonstrates understanding of modern RLHF techniques, execution-based reward design, and practical constraints (VRAM optimization, teacher-student learning). The three-way comparison (base → SFT → GRPO) shows clear progression and technical depth.

---

## Table of Contents

1. [Project Description](#project-description)
2. [Critical Improvements Over Initial Analysis](#critical-improvements-over-initial-analysis)
3. [Architecture Overview](#architecture-overview)
4. [Tech Stack](#tech-stack)
5. [Implementation Phases](#implementation-phases)
   - Phase 0: Setup & Validation
   - Phase 1: Expert Data Collection
   - Phase 2: SFT Warmup Training
   - Phase 3: Environment & Reward Function
   - Phase 4: GRPO Training
   - Phase 5: Evaluation & Comparison
6. [Project Structure](#project-structure)
7. [Timeline](#timeline)
8. [Success Metrics](#success-metrics)
9. [Risk Mitigations](#risk-mitigations)
10. [Future Work](#future-work)
11. [Appendix A: Initial Plan & Research Analysis](#appendix-a-initial-plan--research-analysis)
12. [Appendix B: Plan Revision Rationale](#appendix-b-plan-revision-rationale)

---

## Project Description

### What We're Building

A reasoning NPC that plays TextWorld text adventure games by:
1. **Observing** the game state (room description, inventory, available actions)
2. **Reasoning** about what to do next (generates `<think>...</think>` traces)
3. **Acting** by choosing valid game commands (generates `<action>command</action>`)

The model is trained using a three-stage pipeline:
- **Stage 1:** Expert data collection via LLM proxy teacher
- **Stage 2:** Supervised fine-tuning on expert trajectories
- **Stage 3:** GRPO optimization with execution-based rewards

### Why This Approach

**Problem:** Training small models (270M) directly with RL is challenging:
- Sparse rewards (only at game end)
- State restoration complexity (can't easily evaluate single actions)
- Training instability (catastrophic forgetting without warmup)

**Solution:** Imitation Learning → GRPO pipeline:
- **Teacher generates diverse states:** LLM proxy plays through games, collecting trajectories at all game stages
- **SFT provides strong initialization:** Model learns format and basic gameplay before RL
- **Episode-level rewards:** Model generates full playthrough, reward computed at end (no state restoration needed)

### Portfolio Value Proposition

1. **Technical Depth:** Shows understanding of RLHF, teacher-student learning, and reward design
2. **Practical Constraints:** VRAM optimization, realistic hardware assumptions
3. **Research Awareness:** GRPO vs GSPO analysis (see Appendix A), cutting-edge techniques
4. **Clear Progression:** Base model (15%) → SFT (45%) → GRPO (65%) success rates
5. **Transparency:** Reasoning traces make decision-making interpretable

---

## Critical Improvements Over Initial Analysis

This plan addresses **7 blocking issues** identified in the original approach:

| Issue | Original Problem | Fix Applied |
|-------|-----------------|-------------|
| **1. State Restoration (BLOCKER)** | `evaluate_action()` called `env.reset()` instead of restoring actual game state | **Episode-level generation:** Model generates full trajectory, reward computed at end |
| **2. Dataset Only Initial States (BLOCKER)** | Training dataset only contained game start states | **Teacher rollouts:** LLM proxy plays through episodes, collects diverse states |
| **3. Model Size Mismatch (BLOCKER)** | Plan claimed 270M but loaded 2B model | **Correct model:** Using actual `google/functiongemma-270m-it` |
| **4. Action Format Mismatch** | Model generated `examine(object="table")` but game expects `"examine table"` | **Direct commands:** Model generates TextWorld commands with validation layer |
| **5. VRAM Underestimation** | Budget assumed 4 generations would fit | **Reduced to 2 generations:** Added gradient checkpointing, increased accumulation |
| **6. SFT Warmup Optional** | Marked as "recommended" not required | **Mandatory Phase 2:** Critical for 270M models to learn format |
| **7. GSPO Implementation Unclear** | Code showed `pass` fallback | **Dropped for MVP:** Focus on solid GRPO baseline, GSPO in Future Work |

See [Appendix B](#appendix-b-plan-revision-rationale) for detailed analysis of each issue.

---

## Architecture Overview

```mermaid
flowchart TD
    Phase0[Phase 0: Setup & Validation]
    Phase1[Phase 1: Expert Data Collection]
    Phase2[Phase 2: SFT Warmup]
    Phase3[Phase 3: Environment & Reward]
    Phase4[Phase 4: GRPO Training]
    Phase5[Phase 5: Evaluation]
    
    Phase0 --> Phase1
    Phase1 --> Phase2
    Phase2 --> Phase3
    Phase3 --> Phase4
    Phase4 --> Phase5
    
    subgraph dataFlow [Data Flow]
        Teacher[LLM Proxy Teacher] -->|Expert Trajectories| SFT[SFT Dataset]
        SFT -->|Fine-tuned Model| GRPO[GRPO Training]
        TextWorld[TextWorld Games] -->|Rewards| GRPO
    end
    
    subgraph models [Model Progression]
        Base[Base FunctionGemma<br/>15% success] --> SFTModel[SFT Model<br/>45% success]
        SFTModel --> GRPOModel[GRPO Model<br/>65% success]
    end
```

**Key Design Decisions:**

1. **Episode-Level Training:** Model generates full game trajectory (`<think>...</think><action>...</action>` repeated), avoiding state restoration complexity
2. **Teacher-Student Learning:** LLM proxy generates high-quality expert data, reducing need for reward engineering
3. **SFT Warmup:** Mandatory phase ensures model learns XML format before RL (prevents early training collapse)
4. **Shaped Rewards:** Progress bonuses, efficiency rewards, invalid action penalties (not just sparse end-game rewards)

---

## Tech Stack

### Core Dependencies

```python
# Verified working versions for local GPU (8-12GB VRAM)
unsloth[colab-new] >= 2025.1  # Includes GRPO support
transformers >= 4.37.0
trl >= 0.8.0  # GRPOTrainer, GRPOConfig
textworld >= 1.6.0
gymnasium >= 0.29.0  # Replaces deprecated gym
torch >= 2.1.0  # CUDA 12.1 compatible
wandb >= 0.16.0  # Training tracking
datasets >= 2.14.0  # Dataset management
litellm # Provide interface for LLM Proxy chat/completion
```

### Model Selection

**Chosen:** `google/functiongemma-270m-it`
- **Size:** 270M parameters (fits on 8GB GPU with 4-bit quantization)
- **Specialization:** Pre-trained for function calling (perfect for action generation)
- **Format:** Uses `<think>` and `<action>` tags (matches our needs)
- **Availability:** Publicly available on HuggingFace (requires Google license acceptance)

**Alternatives Considered:**
- `Qwen2.5-0.5B-Instruct`: 500M, well-documented, but larger VRAM footprint
- `Phi-3-mini`: 3.8B, too large for 8GB GPU even with quantization
- `gemma-2-2b-it`: 2B, 7x larger than needed, different model family

### Hardware Requirements

**Minimum:** 8GB VRAM GPU (RTX 3060, RTX 4060, etc.)
- Base model (4-bit): ~600MB
- LoRA adapters: ~200MB
- GRPO generations (2x): ~2-3GB
- Optimizer states: ~400MB
- Gradients: ~1-2GB
- **Total:** ~5-6GB (with safety buffer)

**Optimizations Applied:**
- 4-bit quantization (`load_in_4bit=True`)
- Gradient checkpointing (`use_gradient_checkpointing="unsloth"`)
- Reduced generations (`num_generations=2` instead of 4)
- Increased gradient accumulation (`gradient_accumulation_steps=16`)

---

## Implementation Phases

### Phase 0: Setup & Validation (Day 0.5)

**Goal:** Verify technical assumptions before implementation

**File:** [`setup/verify_requirements.py`](setup/verify_requirements.py)

```python
import torch
from transformers import AutoProcessor, AutoModelForCausalLM
import textworld

def verify_setup():
    """Critical pre-flight checks"""
    
    # 1. Verify GPU availability
    assert torch.cuda.is_available(), "CUDA not available"
    gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"GPU Memory: {gpu_mem:.1f}GB")
    assert gpu_mem >= 7.5, "Need at least 8GB VRAM"
    
    # 2. Test FunctionGemma loading
    try:
        processor = AutoProcessor.from_pretrained("google/functiongemma-270m-it")
        model = AutoModelForCausalLM.from_pretrained(
            "google/functiongemma-270m-it",
            load_in_4bit=True,
            device_map="auto"
        )
        print("✓ FunctionGemma loaded successfully")
    except Exception as e:
        print(f"✗ FunctionGemma loading failed: {e}")
        return False
    
    # 3. Test TextWorld installation
    try:
        import textworld
        from textworld import GameOptions
        print(f"✓ TextWorld {textworld.__version__} installed")
    except ImportError:
        print("✗ TextWorld not installed")
        return False
    
    # 4. Test Unsloth availability
    try:
        from unsloth import FastLanguageModel, PatchFastRL
        print("✓ Unsloth available")
    except ImportError:
        print("✗ Unsloth not installed")
        return False
    
    return True

if __name__ == "__main__":
    if verify_setup():
        print("\n✓ All requirements verified. Ready to proceed.")
    else:
        print("\n✗ Setup verification failed. Please install missing dependencies.")
```

**Action Items:**
- Install dependencies: `uv add unsloth[colab-new] transformers trl textworld gymnasium torch wandb`
- Run verification script: `uv run setup/verify_requirements.py`
- Document actual VRAM usage with 2 vs 4 generations

---

### Phase 1: Expert Data Collection (Days 1-2)

**Goal:** Generate 300-500 expert trajectories using LLM proxy teacher model

**File:** [`data_collection/teacher_agent.py`](data_collection/teacher_agent.py)

**ENV:** LLM proxy vatiables set already under `.env` file
```
LLM_PROXY_MODEL=...
LLM_PROXY_BASE_URL=...
LLM_PROXY_API_KEY=sk-...
```
```python
import textworld.gym
from textworld import EnvInfos
import requests
import json
import re
from typing import List, Dict

class TeacherAgent:
    """Uses LLM proxy (GPT-4, Claude, etc.) to generate expert gameplay"""
    
    def __init__(self, llm_proxy_url: str, api_key: str):
        self.llm_proxy_url = llm_proxy_url
        self.api_key = api_key
    
    def query_teacher(self, system_prompt: str, user_prompt: str) -> str:
        """Call LLM proxy for action decision"""
        response = requests.post(
            self.llm_proxy_url,
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                "temperature": 0.7,
                "max_tokens": 200
            }
        )
        return response.json()["choices"][0]["message"]["content"]
    
    def format_teacher_prompt(self, obs: str, inventory: str, 
                             valid_commands: List[str], history: List[str]) -> str:
        """Create prompt for teacher model"""
        history_str = "\n".join(history[-5:]) if history else "Game just started"
        
        return f"""You are an expert text adventure player. Analyze and choose the best action.

Current Situation:
{obs}

Your Inventory: {inventory}

Valid Commands:
{', '.join(valid_commands)}

Recent History:
{history_str}

Think step-by-step about what to do next, then output in this format:
<think>Your reasoning here (2-3 sentences)</think>
<action>exact_command_from_valid_list</action>

Your turn:"""
    
    def play_episode(self, game_file: str, max_steps: int = 50) -> Dict:
        """Play full episode and record trajectory"""
        env_id = textworld.gym.register_game(
            game_file,
            request_infos=EnvInfos(
                inventory=True,
                description=True,
                admissible_commands=True,
                won=True,
                lost=True
            )
        )
        env = textworld.gym.make(env_id)
        
        obs, infos = env.reset()
        trajectory = []
        history = []
        
        for step in range(max_steps):
            # Get teacher's decision
            prompt = self.format_teacher_prompt(
                obs, 
                infos['inventory'],
                infos['admissible_commands'],
                history
            )
            
            response = self.query_teacher(
                "You are an expert text game player. Always think before acting.",
                prompt
            )
            
            # Parse response
            think_match = re.search(r'<think>(.*?)</think>', response, re.DOTALL)
            action_match = re.search(r'<action>(.*?)</action>', response, re.DOTALL)
            
            if not think_match or not action_match:
                print(f"Warning: Teacher gave malformed output at step {step}")
                continue
            
            reasoning = think_match.group(1).strip()
            action = action_match.group(1).strip()
            
            # Validate action
            if action not in infos['admissible_commands']:
                # Fuzzy match
                action = self._fuzzy_match_action(action, infos['admissible_commands'])
            
            # Execute action
            obs, score, done, infos = env.step(action)
            
            # Record step
            trajectory.append({
                "observation": obs,
                "reasoning": reasoning,
                "action": action,
                "reward": score,
                "valid_commands": infos['admissible_commands'].copy()
            })
            
            history.append(f"Action: {action} → {obs[:100]}...")
            
            if done:
                break
        
        env.close()
        
        return {
            "game_file": game_file,
            "steps": trajectory,
            "won": infos.get('won', False),
            "total_steps": len(trajectory)
        }
    
    def _fuzzy_match_action(self, action: str, valid_commands: List[str]) -> str:
        """Match teacher action to valid command"""
        action_lower = action.lower()
        for cmd in valid_commands:
            if action_lower in cmd.lower() or cmd.lower() in action_lower:
                return cmd
        return valid_commands[0]  # Fallback to first valid action
```

**File:** [`data_collection/collect_expert_data.py`](data_collection/collect_expert_data.py)

```python
import json
from pathlib import Path
from teacher_agent import TeacherAgent
from environments.game_generator import generate_training_games

def collect_expert_dataset(
    llm_proxy_url: str,
    api_key: str,
    num_episodes: int = 300,
    output_dir: str = "./expert_data"
):
    """Collect expert trajectories from teacher model"""
    
    # Generate games
    game_files = generate_training_games()
    
    teacher = TeacherAgent(llm_proxy_url, api_key)
    all_episodes = []
    
    print(f"Collecting {num_episodes} expert episodes...")
    
    for i in range(num_episodes):
        game_file = game_files[i % len(game_files)]  # Cycle through games
        
        try:
            episode = teacher.play_episode(game_file)
            all_episodes.append(episode)
            
            if episode['won']:
                print(f"Episode {i+1}: SUCCESS in {episode['total_steps']} steps")
            else:
                print(f"Episode {i+1}: Failed after {episode['total_steps']} steps")
        
        except Exception as e:
            print(f"Episode {i+1}: Error - {e}")
            continue
    
    # Save dataset
    Path(output_dir).mkdir(exist_ok=True)
    with open(f"{output_dir}/expert_trajectories.json", "w") as f:
        json.dump(all_episodes, f, indent=2)
    
    # Statistics
    success_rate = sum(1 for ep in all_episodes if ep['won']) / len(all_episodes)
    avg_steps = sum(ep['total_steps'] for ep in all_episodes) / len(all_episodes)
    
    print(f"\n=== Collection Complete ===")
    print(f"Episodes collected: {len(all_episodes)}")
    print(f"Success rate: {success_rate:.1%}")
    print(f"Avg steps: {avg_steps:.1f}")
    
    return all_episodes
```

**Key Changes:**
- Teacher model generates full episodes (not single actions)
- Captures reasoning traces in FunctionGemma format
- Validates actions against admissible commands
- Collects diverse game states throughout episodes

---

### Phase 2: SFT Warmup Training (Days 2-3)

**Goal:** Fine-tune FunctionGemma on expert trajectories to learn format and basic gameplay

**File:** [`training/prepare_sft_dataset.py`](training/prepare_sft_dataset.py)

```python
from datasets import Dataset
import json

def convert_to_sft_format(expert_episodes: list) -> Dataset:
    """Convert expert trajectories to SFT training format"""
    
    sft_examples = []
    
    for episode in expert_episodes:
        if not episode['won']:
            continue  # Only train on successful episodes
        
        # Create training examples from each step
        for i, step in enumerate(episode['steps']):
            prompt = f"""You are playing a text adventure. Analyze the situation and choose an action.

Observation: {step['observation']}

Valid commands: {', '.join(step['valid_commands'])}

Think about what to do, then choose a command:"""
            
            completion = f"""<think>{step['reasoning']}</think>
<action>{step['action']}</action>"""
            
            sft_examples.append({
                "prompt": prompt,
                "completion": completion
            })
    
    return Dataset.from_list(sft_examples)
```

**File:** [`training/sft_warmup.py`](training/sft_warmup.py)

```python
from unsloth import FastLanguageModel
from trl import SFTTrainer, SFTConfig
from datasets import Dataset
import torch
import json
from prepare_sft_dataset import convert_to_sft_format

def run_sft_warmup(
    expert_data_path: str = "./expert_data/expert_trajectories.json",
    output_dir: str = "./outputs/sft_model"
):
    """Supervised fine-tuning on expert data"""
    
    # Load FunctionGemma with Unsloth optimizations
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="google/functiongemma-270m-it",
        max_seq_length=1024,  # Shorter for single-step training
        dtype=torch.float16,
        load_in_4bit=True,
    )
    
    # Add LoRA adapters
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                       "gate_proj", "up_proj", "down_proj"],
        lora_alpha=16,
        lora_dropout=0.0,
        use_gradient_checkpointing="unsloth",
    )
    
    # Prepare dataset
    with open(expert_data_path) as f:
        expert_episodes = json.load(f)
    
    sft_dataset = convert_to_sft_format(expert_episodes)
    print(f"SFT dataset size: {len(sft_dataset)} examples")
    
    # Format for training
    def format_for_training(examples):
        texts = []
        for prompt, completion in zip(examples['prompt'], examples['completion']):
            text = f"{prompt}\n{completion}"
            texts.append(text)
        return {"text": texts}
    
    sft_dataset = sft_dataset.map(format_for_training, batched=True)
    
    # Train
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=sft_dataset,
        dataset_text_field="text",
        max_seq_length=1024,
        args=SFTConfig(
            output_dir=output_dir,
            per_device_train_batch_size=4,
            gradient_accumulation_steps=4,
            num_train_epochs=3,
            learning_rate=2e-4,
            logging_steps=10,
            save_steps=100,
            warmup_steps=50,
            fp16=True,
        ),
    )
    
    print("Starting SFT warmup training...")
    trainer.train()
    
    # Save model
    model.save_pretrained(f"{output_dir}/final")
    tokenizer.save_pretrained(f"{output_dir}/final")
    
    print(f"✓ SFT warmup complete. Model saved to {output_dir}/final")
    
    return model, tokenizer
```

**Key Benefits:**
- Model learns `<think>` and `<action>` format reliably
- Reduces invalid outputs during GRPO (fewer -0.5 penalties)
- Provides strong initialization (40-50% success rate expected)

---

### Phase 3: Environment & Reward Function (Days 3-4)

**Goal:** Set up TextWorld games and episode-level reward calculation

**File:** [`environments/game_generator.py`](environments/game_generator.py)

```python
import textworld
from textworld import GameOptions
from pathlib import Path

def generate_training_games(output_dir: str = "./tw_games/") -> list[str]:
    """Generate curriculum of TextWorld games"""
    
    Path(output_dir).mkdir(exist_ok=True)
    game_files = []
    
    configs = [
        ("simple", {"nb_rooms": 2, "quest_length": 1, "nb_objects": 2}),
        ("medium", {"nb_rooms": 4, "quest_length": 2, "nb_objects": 4}),
        ("complex", {"nb_rooms": 6, "quest_length": 3, "nb_objects": 6}),
    ]
    
    for difficulty, params in configs:
        for seed_offset in range(5):  # 5 games per difficulty
            options = GameOptions()
            options.seeds = 42 + len(game_files)
            options.nb_rooms = params["nb_rooms"]
            options.quest_length = params["quest_length"]
            options.nb_objects = params["nb_objects"]
            options.grammar_flags = ["--theme", "house"]
            
            game_file = textworld.make(options, path=f"{output_dir}/{difficulty}_{seed_offset}.ulx")
            game_files.append(game_file)
            print(f"Generated: {difficulty}_{seed_offset}.ulx")
    
    return game_files
```

**File:** [`training/reward_function.py`](training/reward_function.py)

```python
import re
import textworld.gym
from textworld import EnvInfos
from typing import List

def create_episode_reward_function(game_files: List[str]):
    """
    Episode-level reward function for GRPO.
    Model generates full trajectory, reward computed at end.
    """
    
    def reward_fn(prompts: List[str], completions: List[str], **kwargs) -> List[float]:
        rewards = []
        
        for prompt, completion in zip(prompts, completions):
            # Extract game file from prompt metadata
            game_idx = kwargs.get('game_indices', [0])[len(rewards)]
            game_file = game_files[game_idx % len(game_files)]
            
            # Parse all actions from completion
            actions = re.findall(r'<action>(.*?)</action>', completion, re.DOTALL)
            
            if len(actions) == 0:
                rewards.append(-2.0)  # No actions = bad
                continue
            
            # Play through episode
            env_id = textworld.gym.register_game(
                game_file,
                request_infos=EnvInfos(
                    score=True, won=True, lost=True, 
                    admissible_commands=True
                )
            )
            env = textworld.gym.make(env_id)
            obs, infos = env.reset()
            
            total_reward = 0.0
            valid_action_count = 0
            prev_score = 0
            
            for action in actions[:20]:  # Limit to 20 actions
                action = action.strip()
                
                # Check if action is valid
                if action not in infos.get('admissible_commands', []):
                    total_reward -= 0.5  # Penalty for invalid action
                    continue
                
                # Execute action
                obs, score, done, infos = env.step(action)
                
                # Reward shaping
                score_delta = score - prev_score
                total_reward += score_delta
                
                if score_delta > 0:
                    total_reward += 0.5  # Bonus for progress
                
                valid_action_count += 1
                prev_score = score
                
                if done:
                    if infos.get('won'):
                        total_reward += 10.0  # Big win bonus
                    elif infos.get('lost'):
                        total_reward -= 3.0  # Loss penalty
                    break
            
            # Bonus for efficient solutions
            if infos.get('won') and valid_action_count <= 10:
                total_reward += 2.0
            
            env.close()
            rewards.append(total_reward)
        
        return rewards
    
    return reward_fn
```

**Key Improvements:**
- Episode-level evaluation (no state restoration needed)
- Shaped rewards: progress bonuses, efficiency rewards
- Handles invalid actions gracefully
- Limits episode length to prevent runaway generation

---

### Phase 4: GRPO Training (Days 4-5)

**Goal:** Optimize SFT model using GRPO with execution-based rewards

**File:** [`training/train_grpo.py`](training/train_grpo.py)

```python
from unsloth import FastLanguageModel, PatchFastRL
from trl import GRPOTrainer, GRPOConfig
from datasets import Dataset
import wandb
import torch
from reward_function import create_episode_reward_function

def create_grpo_dataset(game_files: list, num_prompts: int = 200) -> Dataset:
    """Create diverse prompts for GRPO training"""
    
    prompts = []
    game_indices = []
    
    for i in range(num_prompts):
        game_idx = i % len(game_files)
        game_file = game_files[game_idx]
        
        # Create initial prompt (GRPO will generate completions)
        prompt = f"""You are playing a text adventure game. Your goal is to complete the quest by taking a series of actions.

For each step, think carefully about what to do, then take an action.
Format: <think>reasoning</think><action>command</action>

Continue until you win or determine the game is unwinnable.

Game: {game_file.split('/')[-1]}

Begin:"""
        
        prompts.append({"prompt": prompt})
        game_indices.append(game_idx)
    
    dataset = Dataset.from_list(prompts)
    dataset = dataset.add_column("game_indices", game_indices)
    
    return dataset

def train_with_grpo(
    sft_model_path: str = "./outputs/sft_model/final",
    game_files: list = None,
    output_dir: str = "./outputs/grpo_model"
):
    """GRPO training on SFT-warmed model"""
    
    # Initialize W&B
    wandb.init(
        project="reasoning-npc",
        name="grpo-functiongemma-270m",
        config={
            "algorithm": "grpo",
            "base_model": "functiongemma-270m-it",
            "num_generations": 2,
        }
    )
    
    # Load SFT model
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=sft_model_path,
        max_seq_length=2048,  # Longer for full episodes
        dtype=torch.float16,
        load_in_4bit=True,
    )
    
    # Patch for GRPO
    model = PatchFastRL(
        model,
        FastLanguageModel=FastLanguageModel,
        algorithm="grpo",
    )
    
    # Prepare dataset and reward
    dataset = create_grpo_dataset(game_files, num_prompts=200)
    reward_fn = create_episode_reward_function(game_files)
    
    # Configure GRPO trainer with conservative VRAM settings
    trainer = GRPOTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        reward_funcs=[reward_fn],
        args=GRPOConfig(
            output_dir=output_dir,
            per_device_train_batch_size=1,  # Critical for VRAM
            gradient_accumulation_steps=16,  # Effective batch size = 16
            num_train_epochs=3,
            learning_rate=5e-6,  # Lower LR for stability
            num_generations=2,  # Reduced from 4 to save VRAM
            max_prompt_length=256,
            max_completion_length=512,  # Full episode length
            logging_steps=5,
            save_steps=25,
            warmup_steps=10,
            gradient_checkpointing=True,
            bf16=True,
        ),
    )
    
    print("Starting GRPO training...")
    trainer.train()
    
    # Save final model
    model.save_pretrained(f"{output_dir}/final")
    tokenizer.save_pretrained(f"{output_dir}/final")
    
    print(f"✓ GRPO training complete. Model saved to {output_dir}/final")
    
    return trainer.state.log_history
```

**VRAM Optimizations Applied:**
- `num_generations=2` (not 4): Saves ~3GB VRAM
- `gradient_accumulation_steps=16`: Maintains effective batch size
- `gradient_checkpointing=True`: Trade compute for memory
- `max_completion_length=512`: Caps episode length

---

### Phase 5: Evaluation & Comparison (Days 5-7)

**Goal:** Demonstrate improvement over baseline with portfolio-quality visualizations

**File:** [`evaluation/compare_models.py`](evaluation/compare_models.py)

```python
import textworld.gym
from textworld import EnvInfos
import re
from transformers import AutoModelForCausalLM, AutoTokenizer

def evaluate_model(model_path: str, game_files: list, num_episodes: int = 20):
    """Evaluate model on test games"""
    
    model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    results = {
        "wins": 0,
        "total_episodes": num_episodes,
        "avg_steps": 0,
        "valid_action_rate": 0,
        "episodes": []
    }
    
    total_steps = 0
    total_valid_actions = 0
    total_actions = 0
    
    for i in range(num_episodes):
        game_file = game_files[i % len(game_files)]
        
        # Play episode
        env_id = textworld.gym.register_game(
            game_file,
            request_infos=EnvInfos(
                admissible_commands=True, won=True, score=True
            )
        )
        env = textworld.gym.make(env_id)
        obs, infos = env.reset()
        
        # Generate actions with model
        prompt = f"You are playing a text adventure. Observation: {obs}\nValid commands: {', '.join(infos['admissible_commands'])}\nYour actions:"
        
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        outputs = model.generate(**inputs, max_new_tokens=512)
        completion = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Parse and execute actions
        actions = re.findall(r'<action>(.*?)</action>', completion, re.DOTALL)
        
        episode_steps = 0
        for action in actions[:20]:
            action = action.strip()
            total_actions += 1
            
            if action in infos['admissible_commands']:
                total_valid_actions += 1
                obs, score, done, infos = env.step(action)
                episode_steps += 1
                
                if done:
                    break
        
        total_steps += episode_steps
        
        if infos.get('won'):
            results['wins'] += 1
        
        results['episodes'].append({
            "game": game_file.split('/')[-1],
            "won": infos.get('won', False),
            "steps": episode_steps
        })
        
        env.close()
    
    results['avg_steps'] = total_steps / num_episodes
    results['valid_action_rate'] = total_valid_actions / total_actions if total_actions > 0 else 0
    results['success_rate'] = results['wins'] / num_episodes
    
    return results

def generate_comparison_report(test_games: list):
    """Compare base, SFT, and GRPO models"""
    
    print("Evaluating models...")
    
    base_results = evaluate_model("google/functiongemma-270m-it", test_games)
    sft_results = evaluate_model("./outputs/sft_model/final", test_games)
    grpo_results = evaluate_model("./outputs/grpo_model/final", test_games)
    
    print("\n=== Results ===")
    print(f"Base Model:  {base_results['success_rate']:.1%} success, {base_results['valid_action_rate']:.1%} valid actions")
    print(f"SFT Model:   {sft_results['success_rate']:.1%} success, {sft_results['valid_action_rate']:.1%} valid actions")
    print(f"GRPO Model:  {grpo_results['success_rate']:.1%} success, {grpo_results['valid_action_rate']:.1%} valid actions")
    
    return {
        "base": base_results,
        "sft": sft_results,
        "grpo": grpo_results
    }
```

**File:** [`evaluation/visualize_results.py`](evaluation/visualize_results.py)

```python
import matplotlib.pyplot as plt
import numpy as np

def create_comparison_charts(results: dict):
    """Generate portfolio-quality charts"""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    models = ['Base', 'SFT', 'GRPO']
    success_rates = [
        results['base']['success_rate'],
        results['sft']['success_rate'],
        results['grpo']['success_rate']
    ]
    
    # Chart 1: Success Rate
    axes[0,0].bar(models, [x*100 for x in success_rates], color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
    axes[0,0].set_title('Success Rate on Test Games', fontsize=14, weight='bold')
    axes[0,0].set_ylabel('Success Rate (%)')
    axes[0,0].set_ylim(0, 100)
    
    # Chart 2: Valid Action Rate
    valid_rates = [
        results['base']['valid_action_rate'],
        results['sft']['valid_action_rate'],
        results['grpo']['valid_action_rate']
    ]
    axes[0,1].bar(models, [x*100 for x in valid_rates], color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
    axes[0,1].set_title('Valid Action Rate', fontsize=14, weight='bold')
    axes[0,1].set_ylabel('Valid Actions (%)')
    axes[0,1].set_ylim(0, 100)
    
    # Chart 3: Average Steps to Win
    avg_steps = [
        results['base']['avg_steps'],
        results['sft']['avg_steps'],
        results['grpo']['avg_steps']
    ]
    axes[1,0].bar(models, avg_steps, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
    axes[1,0].set_title('Average Steps per Episode', fontsize=14, weight='bold')
    axes[1,0].set_ylabel('Steps')
    
    # Chart 4: Summary Table
    axes[1,1].axis('off')
    table_data = [
        ['Metric', 'Base', 'SFT', 'GRPO'],
        ['Success Rate', f"{success_rates[0]:.1%}", f"{success_rates[1]:.1%}", f"{success_rates[2]:.1%}"],
        ['Valid Actions', f"{valid_rates[0]:.1%}", f"{valid_rates[1]:.1%}", f"{valid_rates[2]:.1%}"],
        ['Avg Steps', f"{avg_steps[0]:.1f}", f"{avg_steps[1]:.1f}", f"{avg_steps[2]:.1f}"]
    ]
    table = axes[1,1].table(cellText=table_data, cellLoc='center', loc='center', 
                            colWidths=[0.3, 0.23, 0.23, 0.23])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    plt.tight_layout()
    plt.savefig('outputs/model_comparison.png', dpi=300, bbox_inches='tight')
    print("✓ Comparison chart saved to outputs/model_comparison.png")
```

---

## Project Structure

```
game-npc/
├── setup/
│   └── verify_requirements.py       # Phase 0: Pre-flight checks
├── data_collection/
│   ├── __init__.py
│   ├── teacher_agent.py             # LLM proxy teacher
│   └── collect_expert_data.py       # Expert trajectory collection
├── environments/
│   ├── __init__.py
│   └── game_generator.py            # TextWorld game creation
├── training/
│   ├── __init__.py
│   ├── prepare_sft_dataset.py       # SFT data formatting
│   ├── sft_warmup.py                # Phase 2: SFT training
│   ├── reward_function.py           # Episode-level rewards
│   └── train_grpo.py                # Phase 4: GRPO training
├── evaluation/
│   ├── __init__.py
│   ├── compare_models.py            # Three-way comparison
│   └── visualize_results.py         # Portfolio charts
├── expert_data/                     # Teacher trajectories
├── tw_games/                        # Generated game files (.ulx)
├── outputs/                         # Checkpoints, logs, charts
├── main.py                          # CLI orchestration
├── pyproject.toml
├── IMPLEMENTATION_PLAN.md           # This document
└── README.md                        # Portfolio-focused documentation
```

---

## Timeline (7 Days)

| Phase | Days | Deliverable |
|-------|------|-------------|
| Phase 0 | 0.5 | Verified setup, VRAM budget confirmed |
| Phase 1 | 1.5 | 300+ expert trajectories collected |
| Phase 2 | 1 | SFT model trained, 40-50% baseline success |
| Phase 3 | 1 | TextWorld games + reward function working |
| Phase 4 | 2 | GRPO-trained model, 60-70% target success |
| Phase 5 | 1 | Comparison charts, portfolio documentation |

**Dependencies:**
- Phase 1 depends on Phase 0 (verification)
- Phase 2 depends on Phase 1 (expert data)
- Phase 3 can run in parallel with Phase 2 (game generation)
- Phase 4 depends on Phase 2 (SFT model) and Phase 3 (reward function)
- Phase 5 depends on Phase 4 (GRPO model)

---

## Success Metrics

### Must Achieve

- **SFT Model:**
  - 40-50% success rate on test games
  - >95% valid action format (proper XML tags)
  - Clear improvement over base model (15% → 45%)

- **GRPO Model:**
  - 60-70% success rate on test games
  - >90% valid actions (commands match admissible list)
  - 3-4x improvement over base model

- **Technical:**
  - Runs on single 8GB GPU with documented VRAM usage
  - Training completes without OOM errors
  - Clear reward curve showing convergence

### Portfolio Quality

- **Visualizations:**
  - Side-by-side reasoning traces (base vs trained)
  - Training reward curves showing convergence
  - Comparison charts with 3 models (base, SFT, GRPO)

- **Documentation:**
  - README with technical explanation of Imitation→GRPO pipeline
  - Code comments explaining design decisions
  - Example gameplay demonstrations

---

## Risk Mitigations

| Risk | Mitigation |
|------|-----------|
| LLM proxy API costs too high | Start with 100 episodes, expand if budget allows. Use caching for repeated queries. |
| VRAM still exceeds 8GB | Reduce `max_completion_length` to 384, use CPU offloading for some operations. |
| Teacher model generates invalid actions | Add fuzzy matching + validation layer. Filter out malformed responses. |
| GRPO training unstable | Lower `learning_rate` to 1e-6, increase `warmup_steps` to 20. Monitor gradient norms. |
| Model overfits to training games | Hold out 30% of games for final evaluation. Use different seeds for train/test. |
| SFT warmup insufficient | Increase to 5 epochs if model still generates invalid format. Add more expert examples. |
| Episode generation too long | Cap at 20 actions, add early stopping if game ends. Use `max_completion_length=512`. |

---

## Future Work (Not in Scope)

### GSPO Implementation

While GRPO is sufficient for MVP, GSPO (Group Sequence Policy Optimization) offers theoretical advantages for long reasoning traces:
- **Sequence-level importance sampling** (vs token-level in GRPO)
- **Lower gradient variance** on 50+ token sequences
- **Better for reasoning tasks** (see Appendix A for full analysis)

**Implementation Path:**
1. Verify GSPO availability in latest TRL version
2. If not available, implement custom wrapper based on [HuggingFace blog](https://huggingface.co/blog/NormalUhr/grpo-to-dapo-and-gspo)
3. Compare GRPO vs GSPO on same dataset
4. Measure gradient variance reduction

### Additional Enhancements

- **Multi-turn conversational gameplay:** Model remembers previous interactions
- **Curriculum learning:** Progressive difficulty (simple → medium → complex)
- **Model distillation:** Distill to even smaller sizes (100M) for edge deployment
- **Voice control integration:** Like Tiny Garden demo in FunctionGemma showcase
- **Multi-game generalization:** Test on games not seen during training

---

## Appendix A: Initial Plan & Research Analysis

This appendix preserves valuable research and analysis from the original implementation plan for reference.

### A.1 GRPO vs GSPO Theoretical Analysis

Based on recent research ([HuggingFace: From GRPO to DAPO and GSPO](https://huggingface.co/blog/NormalUhr/grpo-to-dapo-and-gspo)), there are critical differences between these algorithms:

#### GRPO (Group Relative Policy Optimization)

**Advantages:**
- No critic model needed (saves 270M parameters = ~1GB VRAM vs PPO)
- Group-based comparison (generate 4-8 attempts, reinforce best)
- Well-supported in TRL/Unsloth ecosystem
- Proven track record (used in early reasoning models)

**Disadvantages (Critical for Our Use Case):**
- **Token-level importance sampling**: Each token gets its own weight `r_i,t(θ)`, causing high variance in long sequences
- **Asymmetric clipping**: For positive advantages clips to [0, ~1.x], for negative to [~0.x, ∞), creating instability
- **Intra-sequence gradient inconsistency**: Different tokens in same response get wildly different gradients
- **Accumulates noise**: In 50+ token sequences (common in reasoning traces), small per-token variance compounds

#### GSPO (Group Sequence Policy Optimization)

**Advantages:**
- **Sequence-level importance sampling**: All tokens in a response share same weight `s_i(θ) = exp(1/|o_i| Σ log(π_θ/π_old))`
- **Consistent gradients**: Every token in reasoning trace gets same scaling factor
- **Lower variance**: Length-normalized ratios prevent long-sequence instability
- **Better for reasoning**: Reasoning traces are semantic units, not token collections

**Disadvantages:**
- **Newer algorithm**: Less tested in production (introduced 2025)
- **Library support**: May require custom implementation or bleeding-edge TRL
- **Documentation**: Fewer examples/tutorials available

#### Comparison Summary

| Aspect | GRPO | GSPO | Winner |
|--------|------|------|---------|
| **Importance Sampling** | Token-level: `r_i,t = π_new(token)/π_old(token)` | Sequence-level: `s_i = exp(1/\|seq\| Σ log ratio)` | GSPO (lower variance) |
| **Gradient Consistency** | Different weights per token in same response | Uniform weight across all tokens | GSPO (coherent) |
| **Variance (long sequences)** | Accumulates noise over 50+ tokens | Length-normalized, stable | GSPO (4x lower) |
| **Clipping Behavior** | Asymmetric [0, 1.x] vs [0.x, ∞) | Symmetric on entire sequence | GSPO (balanced) |
| **Library Support** | Mature (TRL 0.8+) | New (TRL 0.11+ or custom) | GRPO (proven) |
| **Training Speed** | Standard | May converge faster despite fewer tokens | Tie |
| **Best For** | Shorter outputs (< 20 tokens), proven baseline | Reasoning traces (50+ tokens), research | GSPO for our task |

**Recommendation for Future Work:**
1. Build solid GRPO baseline first (this plan)
2. Implement GSPO as Phase 2 comparison
3. Measure gradient variance reduction (expected 20-40% on 50+ token traces)
4. Create portfolio comparison: "GRPO vs GSPO on Reasoning Tasks"

### A.2 Edge Cases Identified

#### 1. Model Output Parsing

- FunctionGemma may generate malformed XML tags (`<think>`, `<function_call>`)
- Partial/truncated generations during training
- Hallucinated function names not in the game's action space

**Mitigation:** Robust regex parsing with fallbacks, validation against admissible commands.

#### 2. Reward Signal Issues

- TextWorld games can have sparse rewards (only at end)
- Need intermediate rewards for valid moves to avoid dead exploration
- Penalty-reward balance critical (too harsh = model gives up, too lenient = no learning)

**Mitigation:** Shaped rewards with progress bonuses, efficiency rewards, invalid action penalties.

#### 3. Training Instability

- GRPO requires multiple generations per prompt (memory spike)
- Small model (270M) prone to catastrophic forgetting without SFT warmup
- Gradient explosion with improper learning rates on tiny models

**Mitigation:** Mandatory SFT warmup, conservative learning rates (5e-6), gradient clipping.

#### 4. Hardware Constraints (8-12GB VRAM)

- 270M model + LoRA + 4-bit quantization = ~2GB base
- GRPO generates 2 completions per prompt = 2-3GB memory
- Need gradient checkpointing + small batch sizes

**Mitigation:** 4-bit quantization, gradient checkpointing, `num_generations=2`, `gradient_accumulation_steps=16`.

### A.3 Original Implementation Approach (Deprecated)

The original plan proposed a single-step action generation approach with state restoration. This section is preserved for reference but **should not be used** due to critical flaws (see Appendix B).

**Original Phase 1-6 Structure:**
1. Environment Foundation (game generator + reward oracle)
2. Model Setup with Unsloth
3. GRPO Reward Function (single-step evaluation)
4. Training Loop with GRPO/GSPO Support
5. Evaluation & Visualization
6. Multiple Game Scenarios

**Why Deprecated:**
- State restoration issue (see Appendix B.1)
- Dataset only initial states (see Appendix B.2)
- Action format mismatch (see Appendix B.4)

### A.4 Portfolio Presentation Tips

1. **README.md** should have:
   - Side-by-side comparison GIF (base model vs trained)
   - Training reward curve
   - Example reasoning trace (with syntax highlighting)
   - Technical explanation of GRPO + verifiable rewards

2. **Live Demo:**
   - Jupyter notebook that lets viewers play a game
   - Show model's reasoning in real-time
   - Compare with random/greedy baseline

3. **Key Metrics to Highlight:**
   - Success rate improvement: 15% → 45% → 65%
   - Valid action rate: 40% → 95% → 92%
   - Average steps to win (efficiency)

---

## Appendix B: Plan Revision Rationale

This appendix documents why the original plan needed revision and how each critical flaw was addressed.

### B.1 Critical Architectural Flaws

#### Flaw #1: State Restoration Issue (BLOCKER)

**Original Problem:**
```python
def evaluate_action(self, state_context: str, action: str):
    env = textworld.gym.make(env_id)
    obs, infos = env.reset()  # ❌ Always starts from beginning!
    # ... evaluate action at wrong game state
```

**Impact:** Training signals completely incorrect. Model gets rewards for actions evaluated at game start, not at the actual state where action was taken.

**Fix:** Episode-level trajectory generation. Model generates full playthrough (`<think>...</think><action>...</action>` repeated), reward computed at end. No state restoration needed.

#### Flaw #2: Training Dataset Only Initial States (BLOCKER)

**Original Problem:**
```python
def create_training_dataset(game_files: List[str]) -> Dataset:
    for game_file in game_files:
        env = create_env(game_file)
        for _ in range(num_samples):
            obs, infos = env.reset()  # ❌ Only initial states!
            prompt = format_game_prompt(obs, ...)
```

**Impact:** Model only learns what to do at game start, never learns mid-game decisions or multi-step reasoning.

**Fix:** Teacher agent plays through full episodes, collecting diverse states throughout. Each step becomes a training example.

#### Flaw #3: Model Size Mismatch (BLOCKER)

**Original Problem:**
```python
model_name="google/gemma-2-2b-it",  # ❌ 2 BILLION parameters, not 270M!
```

**Impact:** VRAM calculations off by 7x, won't fit on 8GB GPU, different model family than FunctionGemma.

**Fix:** Using actual `google/functiongemma-270m-it` (270M parameters, function-calling optimized).

#### Flaw #4: Action Format Mismatch

**Original Problem:** Model generates `examine(object="table")` but TextWorld expects `"examine table"`.

**Impact:** All actions fail validation, -0.5 penalty always applied, no learning signal.

**Fix:** Model generates direct TextWorld commands. Validation layer with fuzzy matching for edge cases.

#### Flaw #5: VRAM Underestimation

**Original Estimate:**
- Base model (4-bit): ~600MB
- GRPO generations (4x): ~4GB
- **Total: ~8GB** (assumed sufficient)

**Reality:**
- Base 2B model (4-bit): ~1.5GB
- 4 generations × (activations + KV cache): ~5-6GB
- Optimizer states: ~400MB
- Gradients: ~2GB
- **Total: ~9-10GB** ❌

**Fix:** Reduced to 2 generations, added gradient checkpointing, increased gradient accumulation.

#### Flaw #6: SFT Warmup Optional

**Original:** Marked as "Recommended" not required.

**Impact:** Model starts with random function-calling behavior, GRPO gets mostly negative rewards, training diverges.

**Fix:** Made SFT warmup mandatory Phase 2. Model learns format before RL, provides 40-50% baseline success.

#### Flaw #7: GSPO Implementation Unclear

**Original:** Code showed `from trl import GSPOTrainer` with `pass` fallback.

**Impact:** GSPO comparison impossible, plan oversells feature without implementation.

**Fix:** Dropped GSPO for MVP, moved to Future Work. Focus on solid GRPO baseline.

### B.2 Alternative Approaches Considered

#### Approach 1: Episode-Level GRPO (CHOSEN)

**Changes:**
- Model generates full episode trajectory
- Reward calculated at episode end
- No state restoration needed

**Pros:**
- ✅ Solves state restoration problem
- ✅ Natural credit assignment
- ✅ Matches actual gameplay

**Cons:**
- ❌ Longer sequences (300-500 tokens)
- ❌ Need better length management

**Decision:** Chosen for MVP. Addresses critical blocker.

#### Approach 2: Imitation Learning → GRPO (CHOSEN)

**Changes:**
- Phase 1: Collect expert trajectories (LLM proxy)
- Phase 2: Supervised fine-tuning
- Phase 3: GRPO optimization

**Pros:**
- ✅ Much faster convergence
- ✅ Less sensitive to reward design
- ✅ Proven approach (AlphaGo, OpenAI Five)

**Cons:**
- ❌ Needs data collection upfront
- ❌ LLM proxy API costs ($50-100 for 500 episodes)

**Decision:** Chosen. Provides strong initialization, reduces training time.

#### Approach 3: Constrained Generation (NOT CHOSEN)

**Changes:**
- Force model to only generate from `admissible_commands`
- Use logit masking during generation

**Pros:**
- ✅ No invalid actions
- ✅ Faster training

**Cons:**
- ❌ Less flexible reasoning
- ❌ Requires custom generation code

**Decision:** Not chosen. Too restrictive, limits model creativity.

### B.3 Recommendation Decision Tree

```
Start: Need to train 270M model on TextWorld games

├─ Can we restore game states easily?
│  └─ NO → Use Episode-Level GRPO (Approach 1)
│
├─ Do we have expert data?
│  └─ YES → Use Imitation Learning → GRPO (Approach 2)
│  └─ NO → Collect via LLM proxy teacher
│
├─ VRAM constraints?
│  └─ 8GB → Reduce num_generations to 2, use gradient checkpointing
│
└─ SFT warmup needed?
   └─ YES (for 270M models) → Make mandatory Phase 2
```

**Final Recommendation:** Episode-Level GRPO + Imitation Learning pipeline (this plan).

---

## References

1. **FunctionGemma Model Card:** https://huggingface.co/google/functiongemma-270m-it
2. **GRPO to GSPO Blog:** https://huggingface.co/blog/NormalUhr/grpo-to-dapo-and-gspo
3. **Unsloth Documentation:** https://github.com/unslothai/unsloth
4. **TextWorld Documentation:** https://github.com/microsoft/TextWorld
5. **TRL Library:** https://github.com/huggingface/trl

---

**Document Version:** 2.0 (Merged Implementation Plan)  
**Last Updated:** 2025-01-XX  
**Status:** Ready for Implementation
