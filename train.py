"""
OSWorld Speedrun Agent - Training System
Повна система тренування з Imitation Learning + RL + Self-Improvement
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import autocast, GradScaler
import yaml
from pathlib import Path
from typing import Dict, Optional, List, Tuple
import logging
from tqdm import tqdm
import wandb
from dataclasses import dataclass
import time
import numpy as np

from speedrun_agent import SpeedrunAgent, create_speedrun_agent
from data_loader import create_dataloaders, OSWorldDataDownloader, OSWorldDataProcessor

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Конфігурація тренування"""
    
    # Model
    model_name: str = "SpeedrunVLM100M"
    vision_model: str = "openai/clip-vit-base-patch32"
    num_tasks: int = 369
    
    # Training - Phase 1: Imitation Learning
    imitation_epochs: int = 20
    batch_size: int = 32
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_steps: int = 1000
    
    # Training - Phase 2: RL
    rl_episodes: int = 10000
    max_steps_per_episode: int = 50
    gamma: float = 0.99
    
    # Rewards (СТИМУЛ для максимізації балів)
    reward_success: float = 100.0
    reward_step_efficiency: float = 10.0
    reward_speed_bonus: float = 50.0
    reward_failure: float = -50.0
    reward_extra_step: float = -5.0
    
    # Optimization
    use_amp: bool = True  # Mixed precision
    gradient_clip: float = 1.0
    
    # Checkpointing
    checkpoint_dir: str = "./checkpoints"
    save_every: int = 1000
    keep_last: int = 5
    
    # Logging
    use_wandb: bool = True
    wandb_project: str = "osworld-speedrun"
    log_every: int = 100
    
    # Data
    data_cache_dir: str = "./data/cache"
    num_workers: int = 4
    
    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    
    @classmethod
    def from_yaml(cls, path: str) -> 'TrainingConfig':
        """Завантажити з YAML файлу"""
        with open(path) as f:
            config_dict = yaml.safe_load(f)
        return cls(**config_dict.get('training', {}))


class ImitationLearningTrainer:
    """
    Phase 1: Supervised Learning на людських траєкторіях
    """
    
    def __init__(
        self,
        model: SpeedrunAgent,
        config: TrainingConfig,
        train_loader,
        val_loader
    ):
        self.model = model
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        
        # Optimizer
        self.optimizer = AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
        
        # Scheduler
        total_steps = len(train_loader) * config.imitation_epochs
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=total_steps,
            eta_min=1e-6
        )
        
        # Mixed precision
        self.scaler = GradScaler() if config.use_amp else None
        
        # Loss weights
        self.loss_weights = {
            'action': 1.0,
            'coordinates': 1.0,
            'success_prediction': 0.5  # Додатковий loss для передбачення успіху
        }
        
        # Metrics
        self.global_step = 0
        self.best_val_loss = float('inf')
        
        logger.info("=" * 60)
        logger.info("ImitationLearningTrainer ініціалізовано")
        logger.info(f"Training steps: {total_steps}")
        logger.info(f"Device: {config.device}")
        logger.info(f"Mixed Precision: {config.use_amp}")
        logger.info("=" * 60)
    
    def compute_loss(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Обчислити loss"""
        
        # Action classification loss
        action_loss = F.cross_entropy(
            predictions['action_logits'],
            targets['action_type']
        )
        
        # Coordinate regression loss (MSE)
        coord_loss = F.mse_loss(
            predictions['coordinates'],
            targets['coordinates']
        )
        
        # Total loss
        total_loss = (
            self.loss_weights['action'] * action_loss +
            self.loss_weights['coordinates'] * coord_loss
        )
        
        # Metrics для логування
        metrics = {
            'action_loss': action_loss.item(),
            'coord_loss': coord_loss.item(),
            'total_loss': total_loss.item()
        }
        
        # Action accuracy
        action_pred = predictions['action_logits'].argmax(dim=1)
        action_acc = (action_pred == targets['action_type']).float().mean()
        metrics['action_accuracy'] = action_acc.item()
        
        return total_loss, metrics
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Одна епоха тренування"""
        self.model.train()
        
        total_metrics = {
            'action_loss': 0.0,
            'coord_loss': 0.0,
            'total_loss': 0.0,
            'action_accuracy': 0.0
        }
        
        pbar = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch}/{self.config.imitation_epochs}"
        )
        
        for batch_idx, batch in enumerate(pbar):
            # Move to device
            images = batch['image'].to(self.config.device)
            task_ids = batch['task_id'].to(self.config.device)
            action_types = batch['action_type'].to(self.config.device)
            coordinates = batch['coordinates'].to(self.config.device)
            
            # Forward pass
            if self.config.use_amp:
                with autocast():
                    predictions = self.model(images, task_ids)
                    loss, metrics = self.compute_loss(
                        predictions,
                        {
                            'action_type': action_types,
                            'coordinates': coordinates
                        }
                    )
            else:
                predictions = self.model(images, task_ids)
                loss, metrics = self.compute_loss(
                    predictions,
                    {
                        'action_type': action_types,
                        'coordinates': coordinates
                    }
                )
            
            # Backward pass
            self.optimizer.zero_grad()
            
            if self.config.use_amp:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.gradient_clip
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.gradient_clip
                )
                self.optimizer.step()
            
            self.scheduler.step()
            
            # Accumulate metrics
            for key in total_metrics:
                total_metrics[key] += metrics.get(key, 0.0)
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f"{metrics['total_loss']:.4f}",
                'acc': f"{metrics['action_accuracy']:.3f}",
                'lr': f"{self.scheduler.get_last_lr()[0]:.2e}"
            })
            
            # Logging
            self.global_step += 1
            if self.global_step % self.config.log_every == 0:
                if self.config.use_wandb:
                    wandb.log({
                        'train/loss': metrics['total_loss'],
                        'train/action_loss': metrics['action_loss'],
                        'train/coord_loss': metrics['coord_loss'],
                        'train/action_accuracy': metrics['action_accuracy'],
                        'train/learning_rate': self.scheduler.get_last_lr()[0],
                        'global_step': self.global_step
                    })
        
        # Average metrics
        num_batches = len(self.train_loader)
        for key in total_metrics:
            total_metrics[key] /= num_batches
        
        return total_metrics
    
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Валідація"""
        self.model.eval()
        
        total_metrics = {
            'action_loss': 0.0,
            'coord_loss': 0.0,
            'total_loss': 0.0,
            'action_accuracy': 0.0
        }
        
        for batch in tqdm(self.val_loader, desc="Validation"):
            images = batch['image'].to(self.config.device)
            task_ids = batch['task_id'].to(self.config.device)
            action_types = batch['action_type'].to(self.config.device)
            coordinates = batch['coordinates'].to(self.config.device)
            
            predictions = self.model(images, task_ids)
            _, metrics = self.compute_loss(
                predictions,
                {
                    'action_type': action_types,
                    'coordinates': coordinates
                }
            )
            
            for key in total_metrics:
                total_metrics[key] += metrics.get(key, 0.0)
        
        # Average
        num_batches = len(self.val_loader)
        for key in total_metrics:
            total_metrics[key] /= num_batches
        
        return total_metrics
    
    def save_checkpoint(self, epoch: int, metrics: Dict[str, float]):
        """Зберегти checkpoint"""
        checkpoint_dir = Path(self.config.checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        checkpoint_path = checkpoint_dir / f"checkpoint_epoch_{epoch}.pt"
        
        torch.save({
            'epoch': epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'metrics': metrics,
            'config': self.config
        }, checkpoint_path)
        
        logger.info(f"✅ Checkpoint збережено: {checkpoint_path}")
        
        # Видалити старі checkpoints
        checkpoints = sorted(checkpoint_dir.glob("checkpoint_epoch_*.pt"))
        if len(checkpoints) > self.config.keep_last:
            for old_checkpoint in checkpoints[:-self.config.keep_last]:
                old_checkpoint.unlink()
    
    def train(self):
        """Головний цикл тренування"""
        logger.info("🚀 Початок Phase 1: Imitation Learning")
        logger.info("=" * 60)
        
        for epoch in range(1, self.config.imitation_epochs + 1):
            # Train
            train_metrics = self.train_epoch(epoch)
            
            # Validate
            val_metrics = self.validate()
            
            # Log epoch results
            logger.info(f"\nEpoch {epoch} Results:")
            logger.info(f"  Train Loss: {train_metrics['total_loss']:.4f}")
            logger.info(f"  Train Acc:  {train_metrics['action_accuracy']:.3f}")
            logger.info(f"  Val Loss:   {val_metrics['total_loss']:.4f}")
            logger.info(f"  Val Acc:    {val_metrics['action_accuracy']:.3f}")
            
            if self.config.use_wandb:
                wandb.log({
                    'epoch': epoch,
                    'val/loss': val_metrics['total_loss'],
                    'val/action_loss': val_metrics['action_loss'],
                    'val/coord_loss': val_metrics['coord_loss'],
                    'val/action_accuracy': val_metrics['action_accuracy']
                })
            
            # Save checkpoint
            if epoch % 5 == 0 or val_metrics['total_loss'] < self.best_val_loss:
                self.save_checkpoint(epoch, val_metrics)
                if val_metrics['total_loss'] < self.best_val_loss:
                    self.best_val_loss = val_metrics['total_loss']
                    logger.info("🏆 Новий найкращий результат!")
        
        logger.info("=" * 60)
        logger.info("✅ Phase 1 (Imitation Learning) завершено!")
        logger.info("=" * 60)


class ReinforcementLearningTrainer:
    """
    Phase 2: RL для оптимізації з СТИМУЛОМ набрати максимум балів
    """
    
    def __init__(
        self,
        model: SpeedrunAgent,
        config: TrainingConfig,
        baseline_trajectories: Dict[int, List]
    ):
        self.model = model
        self.config = config
        self.baseline_trajectories = baseline_trajectories
        
        # Optimizer для RL
        self.optimizer = AdamW(
            model.parameters(),
            lr=config.learning_rate * 0.1  # Lower LR для RL
        )
        
        # Reward tracker
        self.episode_rewards = []
        self.best_trajectories = {}  # Зберігаємо найкращі знайдені траєкторії
        
        logger.info("=" * 60)
        logger.info("ReinforcementLearningTrainer ініціалізовано")
        logger.info(f"Baseline траєкторій: {len(baseline_trajectories)}")
        logger.info("=" * 60)
    
    def compute_reward(
        self,
        task_id: int,
        trajectory: List[Dict],
        success: bool
    ) -> float:
        """
        Обчислити REWARD на основі:
        1. Успішність (+100 або -50)
        2. Ефективність кроків (менше = краще)
        3. Швидкість
        """
        reward = 0.0
        
        # 1. Успіх - головна мета
        if success:
            reward += self.config.reward_success
        else:
            reward += self.config.reward_failure
            return reward  # Якщо провал, решта не важливо
        
        # 2. Порівняння з baseline
        if task_id in self.baseline_trajectories:
            baseline = min(
                self.baseline_trajectories[task_id],
                key=lambda t: len(t)
            )
            optimal_steps = len(baseline)
            actual_steps = len(trajectory)
            
            if actual_steps <= optimal_steps:
                # БОНУС за менше кроків!
                saved_steps = optimal_steps - actual_steps
                reward += saved_steps * self.config.reward_step_efficiency
                
                # ПОДВІЙНИЙ БОНУС за новий рекорд!
                if actual_steps < optimal_steps:
                    reward += self.config.reward_speed_bonus
                    logger.info(f"🏆 НОВИЙ РЕКОРД для task {task_id}: {actual_steps} кроків!")
            else:
                # Штраф за зайві кроки
                extra = actual_steps - optimal_steps
                reward += extra * self.config.reward_extra_step
        
        return reward
    
    def rollout_episode(self, task_id: int) -> Tuple[List[Dict], float, bool]:
        """
        Виконати епізод (спробувати виконати завдання)
        
        Returns:
            trajectory: список дій
            total_reward: загальний reward
            success: чи успішно виконано
        """
        # TODO: Integration з OSWorld environment
        # Поки що mock implementation
        
        trajectory = []
        total_reward = 0.0
        success = False
        
        # Симуляція виконання завдання
        # В реальності тут буде взаємодія з OSWorld
        for step in range(self.config.max_steps_per_episode):
            # Mock action
            action = {
                'step': step,
                'action_type': 'click',
                'coordinates': (100, 100)
            }
            trajectory.append(action)
            
            # Mock success після певної кількості кроків
            if step > 10 and np.random.random() > 0.5:
                success = True
                break
        
        # Обчислити reward
        total_reward = self.compute_reward(task_id, trajectory, success)
        
        return trajectory, total_reward, success
    
    def policy_gradient_update(
        self,
        trajectories: List[Tuple[List[Dict], float]],
        advantages: torch.Tensor
    ):
        """Policy Gradient update (REINFORCE)"""
        
        total_loss = 0.0
        
        for (trajectory, reward), advantage in zip(trajectories, advantages):
            # Convert trajectory to tensors
            # TODO: Proper implementation
            
            # Policy gradient loss
            loss = -advantage * reward  # Simplified
            
            total_loss += loss
        
        # Backward
        self.optimizer.zero_grad()
        (total_loss / len(trajectories)).backward()
        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            self.config.gradient_clip
        )
        self.optimizer.step()
        
        return total_loss.item()
    
    def train(self, num_episodes: Optional[int] = None):
        """Головний RL цикл"""
        if num_episodes is None:
            num_episodes = self.config.rl_episodes
        
        logger.info("🚀 Початок Phase 2: Reinforcement Learning")
        logger.info(f"Епізодів: {num_episodes}")
        logger.info("СТИМУЛ: Максимізувати швидкість і точність!")
        logger.info("=" * 60)
        
        for episode in tqdm(range(num_episodes), desc="RL Training"):
            # Вибрати випадкове завдання
            task_id = episode % self.config.num_tasks
            
            # Виконати епізод
            trajectory, reward, success = self.rollout_episode(task_id)
            
            self.episode_rewards.append(reward)
            
            # Зберегти найкращу траєкторію
            if success:
                if task_id not in self.best_trajectories:
                    self.best_trajectories[task_id] = trajectory
                elif len(trajectory) < len(self.best_trajectories[task_id]):
                    self.best_trajectories[task_id] = trajectory
            
            # Policy gradient update кожні N епізодів
            if (episode + 1) % 10 == 0:
                # TODO: Accumulate trajectories and update
                pass
            
            # Logging
            if (episode + 1) % self.config.log_every == 0:
                avg_reward = np.mean(self.episode_rewards[-100:])
                success_rate = sum(
                    1 for _, r, s in [self.rollout_episode(i % 369) for i in range(100)] if s
                ) / 100.0
                
                logger.info(f"\nEpisode {episode + 1}:")
                logger.info(f"  Avg Reward: {avg_reward:.2f}")
                logger.info(f"  Success Rate: {success_rate:.2%}")
                logger.info(f"  Best траєкторій знайдено: {len(self.best_trajectories)}")
                
                if self.config.use_wandb:
                    wandb.log({
                        'rl/episode': episode,
                        'rl/avg_reward': avg_reward,
                        'rl/success_rate': success_rate,
                        'rl/num_best_trajectories': len(self.best_trajectories)
                    })
        
        logger.info("=" * 60)
        logger.info("✅ Phase 2 (RL) завершено!")
        logger.info(f"Знайдено оптимальних траєкторій: {len(self.best_trajectories)}")
        logger.info("=" * 60)


class SelfImprovementTrainer:
    """
    Phase 3: Self-Improvement через exploration
    Модель САМА знаходить кращі шляхи
    """
    
    def __init__(
        self,
        model: SpeedrunAgent,
        config: TrainingConfig
    ):
        self.model = model
        self.config = config
        self.discovered_shortcuts = {}
        
        logger.info("=" * 60)
        logger.info("SelfImprovementTrainer ініціалізовано")
        logger.info("=" * 60)
    
    def explore_task(
        self,
        task_id: int,
        num_attempts: int = 100
    ) -> Optional[List[Dict]]:
        """
        Пробує розв'язати завдання багато разів
        Знаходить НАЙКОРОТШИЙ шлях
        """
        attempts = []
        
        for attempt in range(num_attempts):
            # TODO: Execute task with exploration
            trajectory = []
            success = np.random.random() > 0.3  # Mock
            
            if success:
                attempts.append({
                    'trajectory': trajectory,
                    'steps': len(trajectory),
                    'success': True
                })
        
        if not attempts:
            return None
        
        # Знайти найкращу
        best = min(attempts, key=lambda x: x['steps'])
        
        return best['trajectory']
    
    def continuous_improvement(self, num_iterations: int = 10):
        """Цикл безперервного покращення"""
        logger.info("🚀 Початок Phase 3: Self-Improvement")
        logger.info(f"Ітерацій: {num_iterations}")
        logger.info("=" * 60)
        
        for iteration in range(num_iterations):
            logger.info(f"\n🔄 Iteration {iteration + 1}/{num_iterations}")
            
            new_discoveries = 0
            
            for task_id in tqdm(range(self.config.num_tasks), desc="Exploring tasks"):
                best_trajectory = self.explore_task(
                    task_id,
                    num_attempts=self.config.rl_episodes // 100
                )
                
                if best_trajectory:
                    if task_id not in self.discovered_shortcuts:
                        self.discovered_shortcuts[task_id] = best_trajectory
                        new_discoveries += 1
                    elif len(best_trajectory) < len(self.discovered_shortcuts[task_id]):
                        self.discovered_shortcuts[task_id] = best_trajectory
                        new_discoveries += 1
                        logger.info(f"🏆 Покращено task {task_id}!")
            
            logger.info(f"✨ Нових/покращених траєкторій: {new_discoveries}")
            
            # Fine-tune на нових знайдених траєкторіях
            # TODO: Implement fine-tuning
        
        logger.info("=" * 60)
        logger.info("✅ Phase 3 (Self-Improvement) завершено!")
        logger.info(f"Знайдено shortcuts: {len(self.discovered_shortcuts)}")
        logger.info("=" * 60)


def main():
    """Головна функція тренування"""
    
    # 1. Завантажити конфіг
    config = TrainingConfig()
    
    # 2. Ініціалізувати W&B
    if config.use_wandb:
        wandb.init(
            project=config.wandb_project,
            name=f"speedrun_{time.strftime('%Y%m%d_%H%M%S')}",
            config=vars(config)
        )
    
    # 3. Завантажити/підготувати дані
    logger.info("📥 Підготовка даних...")
    
    downloader = OSWorldDataDownloader(cache_dir=config.data_cache_dir)
    data_paths = downloader.download_all()
    
    processor = OSWorldDataProcessor(data_paths)
    trajectories = processor.load_trajectories()
    
    cache_path = Path(config.data_cache_dir) / "training_cache.pkl"
    processor.create_training_cache(trajectories, cache_path)
    
    # 4. Створити dataloaders
    train_loader, val_loader = create_dataloaders(
        cache_path=cache_path,
        batch_size=config.batch_size,
        num_workers=config.num_workers
    )
    
    # 5. Створити модель
    logger.info("🏗️ Створення моделі...")
    model = create_speedrun_agent({
        'vision_model': config.vision_model,
        'num_tasks': config.num_tasks
    })
    model = model.to(config.device)
    
    logger.info(f"Модель переміщено на: {config.device}")
    
    # ================================================
    # PHASE 1: IMITATION LEARNING
    # ================================================
    logger.info("\n" + "=" * 60)
    logger.info("PHASE 1: IMITATION LEARNING")
    logger.info("Навчання на людських демонстраціях")
    logger.info("=" * 60 + "\n")
    
    imitation_trainer = ImitationLearningTrainer(
        model=model,
        config=config,
        train_loader=train_loader,
        val_loader=val_loader
    )
    
    imitation_trainer.train()
    
    # ================================================
    # PHASE 2: REINFORCEMENT LEARNING
    # ================================================
    logger.info("\n" + "=" * 60)
    logger.info("PHASE 2: REINFORCEMENT LEARNING")
    logger.info("Оптимізація через взаємодію з середовищем")
    logger.info("СТИМУЛ: НАБРАТИ МАКСИМУМ БАЛІВ!")
    logger.info("=" * 60 + "\n")
    
    # Baseline траєкторії для порівняння
    baseline_trajectories = {}
    for traj in trajectories:
        if traj.task_id not in baseline_trajectories:
            baseline_trajectories[traj.task_id] = []
        baseline_trajectories[traj.task_id].append(traj.steps)
    
    rl_trainer = ReinforcementLearningTrainer(
        model=model,
        config=config,
        baseline_trajectories=baseline_trajectories
    )
    
    rl_trainer.train()
    
    # ================================================
    # PHASE 3: SELF-IMPROVEMENT
    # ================================================
    logger.info("\n" + "=" * 60)
    logger.info("PHASE 3: SELF-IMPROVEMENT")
    logger.info("Модель покращує САМА СЕБЕ")
    logger.info("=" * 60 + "\n")
    
    self_improvement_trainer = SelfImprovementTrainer(
        model=model,
        config=config
    )
    
    self_improvement_trainer.continuous_improvement(num_iterations=10)
    
    # ================================================
    # ФІНАЛ: ЗБЕРЕЖЕННЯ МОДЕЛІ
    # ================================================
    logger.info("\n" + "=" * 60)
    logger.info("💾 ЗБЕРЕЖЕННЯ ФІНАЛЬНОЇ МОДЕЛІ")
    logger.info("=" * 60)
    
    final_checkpoint_path = Path(config.checkpoint_dir) / "final_model.pt"
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': config,
        'training_completed': True,
        'best_trajectories': rl_trainer.best_trajectories,
        'discovered_shortcuts': self_improvement_trainer.discovered_shortcuts
    }, final_checkpoint_path)
    
    logger.info(f"✅ Фінальна модель збережена: {final_checkpoint_path}")
    
    # Статистика
    logger.info("\n" + "=" * 60)
    logger.info("📊 ФІНАЛЬНА СТАТИСТИКА")
    logger.info("=" * 60)
    logger.info(f"Оптимальних траєкторій знайдено: {len(rl_trainer.best_trajectories)}")
    logger.info(f"Shortcuts відкрито: {len(self_improvement_trainer.discovered_shortcuts)}")
    
    model_size = model.get_model_size()
    logger.info(f"\nРозмір компонентів моделі:")
    logger.info(f"  Vision Encoder: {model_size['vision_encoder']:,} параметрів")
    logger.info(f"  Trajectory Memory: {model_size['trajectory_memory']:,} параметрів")
    logger.info(f"  Action Predictor: {model_size['action_predictor']:,} параметрів")
    logger.info(f"  ЗАГАЛОМ: {model_size['total']:,} параметрів")
    logger.info(f"  Розмір: ~{model_size['total'] * 4 / 1e9:.2f} GB")
    
    logger.info("\n" + "=" * 60)
    logger.info("🎉 ТРЕНУВАННЯ ЗАВЕРШЕНО УСПІШНО!")
    logger.info("=" * 60)
    
    if config.use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()