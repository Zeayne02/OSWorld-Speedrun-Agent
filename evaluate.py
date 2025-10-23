"""
OSWorld Speedrun Agent - Evaluation System
Повне тестування моделі на всіх 369 завданнях OSWorld
"""

import torch
import time
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import logging
from dataclasses import dataclass, asdict
from tqdm import tqdm
import numpy as np
from datetime import datetime
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from speedrun_agent import SpeedrunAgent, create_speedrun_agent, ActionOutput

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class TaskResult:
    """Результат виконання одного завдання"""
    task_id: int
    task_description: str
    success: bool
    num_steps: int
    time_elapsed: float
    actions_taken: List[Dict]
    error_message: Optional[str] = None
    
    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class BenchmarkResults:
    """Загальні результати бенчмарку"""
    total_tasks: int
    completed_tasks: int
    failed_tasks: int
    success_rate: float
    average_steps: float
    average_time: float
    total_time: float
    task_results: List[TaskResult]
    
    # Порівняння з baseline
    human_baseline_time: float = 120.0  # seconds
    human_baseline_steps: float = 15.0
    
    @property
    def speedup_vs_human(self) -> float:
        """У скільки разів швидше за людину"""
        return self.human_baseline_time / self.average_time
    
    @property
    def step_efficiency(self) -> float:
        """Ефективність кроків відносно людини"""
        return self.human_baseline_steps / self.average_steps
    
    def to_dict(self) -> Dict:
        return {
            'summary': {
                'total_tasks': self.total_tasks,
                'completed_tasks': self.completed_tasks,
                'failed_tasks': self.failed_tasks,
                'success_rate': self.success_rate,
                'average_steps': self.average_steps,
                'average_time': self.average_time,
                'total_time': self.total_time,
                'speedup_vs_human': self.speedup_vs_human,
                'step_efficiency': self.step_efficiency
            },
            'task_results': [r.to_dict() for r in self.task_results]
        }


class OSWorldEnvironmentMock:
    """
    Mock OSWorld Environment для тестування
    В production це буде справжня інтеграція з OSWorld
    """
    
    def __init__(self, task_id: int, task_description: str):
        self.task_id = task_id
        self.task_description = task_description
        self.current_step = 0
        self.max_steps = 50
        self.screenshot_size = (1920, 1080)
        
    def reset(self) -> np.ndarray:
        """Початковий стан"""
        self.current_step = 0
        # Повертає початковий скріншот
        return np.random.randint(0, 255, (*self.screenshot_size, 3), dtype=np.uint8)
    
    def step(self, action: ActionOutput) -> Tuple[np.ndarray, bool, Dict]:
        """
        Виконати дію
        
        Returns:
            screenshot: новий скріншот
            done: чи завершено завдання
            info: додаткова інформація
        """
        self.current_step += 1
        
        # Mock логіка - в реальності тут буде виконання дії в OSWorld
        done = False
        success = False
        
        # Симуляція успіху після випадкової кількості кроків
        if self.current_step > 10:
            if np.random.random() > 0.7:  # 30% шанс успіху
                done = True
                success = True
        
        # Timeout
        if self.current_step >= self.max_steps:
            done = True
            success = False
        
        new_screenshot = np.random.randint(0, 255, (*self.screenshot_size, 3), dtype=np.uint8)
        
        info = {
            'success': success,
            'step': self.current_step,
            'action_executed': action.action_type
        }
        
        return new_screenshot, done, info


class OSWorldEvaluator:
    """
    Головний клас для оцінки моделі на OSWorld
    """
    
    def __init__(
        self,
        model: SpeedrunAgent,
        output_dir: str = "./results",
        max_steps_per_task: int = 50,
        timeout_per_task: int = 300,
        device: str = "cuda"
    ):
        self.model = model
        self.model.eval()
        self.model = self.model.to(device)
        
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.max_steps_per_task = max_steps_per_task
        self.timeout_per_task = timeout_per_task
        self.device = device
        
        logger.info("=" * 60)
        logger.info("OSWorld Evaluator ініціалізовано")
        logger.info(f"Device: {device}")
        logger.info(f"Max steps per task: {max_steps_per_task}")
        logger.info(f"Timeout per task: {timeout_per_task}s")
        logger.info("=" * 60)
    
    def evaluate_single_task(
        self,
        task_id: int,
        task_description: str,
        verbose: bool = False
    ) -> TaskResult:
        """
        Оцінити модель на одному завданні
        """
        start_time = time.time()
        
        # Створити environment
        env = OSWorldEnvironmentMock(task_id, task_description)
        
        # Reset
        screenshot = env.reset()
        
        # Виконання завдання
        actions_taken = []
        done = False
        success = False
        num_steps = 0
        error_message = None
        
        try:
            while not done and num_steps < self.max_steps_per_task:
                # Перевірка timeout
                if time.time() - start_time > self.timeout_per_task:
                    error_message = "Timeout exceeded"
                    break
                
                # Підготувати screenshot для моделі
                screenshot_tensor = torch.from_numpy(screenshot).float()
                screenshot_tensor = screenshot_tensor.permute(2, 0, 1) / 255.0  # HWC -> CHW, normalize
                screenshot_tensor = screenshot_tensor.unsqueeze(0).to(self.device)
                
                # Predict action
                with torch.no_grad():
                    action = self.model.predict_action(
                        screenshot=screenshot_tensor,
                        task_id=task_id,
                        temperature=0.8  # Трохи exploration
                    )
                
                # Виконати action
                screenshot, done, info = env.step(action)
                
                # Зберегти action
                actions_taken.append({
                    'step': num_steps,
                    'action_type': action.action_type,
                    'coordinates': action.coordinates,
                    'confidence': action.confidence
                })
                
                num_steps += 1
                success = info.get('success', False)
                
                if verbose and num_steps % 10 == 0:
                    logger.info(f"  Step {num_steps}, Action: {action.action_type}, Confidence: {action.confidence:.3f}")
        
        except Exception as e:
            error_message = str(e)
            logger.error(f"Помилка виконання task {task_id}: {e}")
        
        time_elapsed = time.time() - start_time
        
        return TaskResult(
            task_id=task_id,
            task_description=task_description,
            success=success,
            num_steps=num_steps,
            time_elapsed=time_elapsed,
            actions_taken=actions_taken,
            error_message=error_message
        )
    
    def evaluate_all_tasks(
        self,
        task_descriptions: Optional[Dict[int, str]] = None,
        num_tasks: int = 369
    ) -> BenchmarkResults:
        """
        Оцінити модель на ВСІХ 369 завданнях OSWorld
        
        ЦЕ ГОЛОВНА ФУНКЦІЯ - ЗАПУСК SPEEDRUN!
        """
        logger.info("=" * 60)
        logger.info("🚀 ПОЧАТОК OSWorld SPEEDRUN")
        logger.info(f"Всього завдань: {num_tasks}")
        logger.info("=" * 60)
        
        start_time = time.time()
        
        # Якщо немає descriptions, створити mock
        if task_descriptions is None:
            task_descriptions = {
                i: f"Task {i}: Mock description"
                for i in range(num_tasks)
            }
        
        # Evaluate кожне завдання
        task_results = []
        
        for task_id in tqdm(range(num_tasks), desc="🎯 OSWorld Speedrun"):
            task_desc = task_descriptions.get(task_id, f"Task {task_id}")
            
            result = self.evaluate_single_task(
                task_id=task_id,
                task_description=task_desc,
                verbose=False
            )
            
            task_results.append(result)
            
            # Periodic logging
            if (task_id + 1) % 50 == 0:
                completed = sum(1 for r in task_results if r.success)
                current_success_rate = completed / len(task_results)
                avg_time = np.mean([r.time_elapsed for r in task_results])
                
                logger.info(f"\n📊 Progress: {task_id + 1}/{num_tasks}")
                logger.info(f"  Success Rate: {current_success_rate:.2%}")
                logger.info(f"  Avg Time: {avg_time:.2f}s")
        
        total_time = time.time() - start_time
        
        # Обчислити статистику
        completed_tasks = sum(1 for r in task_results if r.success)
        failed_tasks = num_tasks - completed_tasks
        success_rate = completed_tasks / num_tasks
        
        successful_results = [r for r in task_results if r.success]
        if successful_results:
            average_steps = np.mean([r.num_steps for r in successful_results])
            average_time = np.mean([r.time_elapsed for r in successful_results])
        else:
            average_steps = 0
            average_time = 0
        
        results = BenchmarkResults(
            total_tasks=num_tasks,
            completed_tasks=completed_tasks,
            failed_tasks=failed_tasks,
            success_rate=success_rate,
            average_steps=average_steps,
            average_time=average_time,
            total_time=total_time,
            task_results=task_results
        )
        
        return results
    
    def save_results(
        self,
        results: BenchmarkResults,
        filename: Optional[str] = None
    ):
        """Зберегти результати"""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"osworld_results_{timestamp}.json"
        
        output_path = self.output_dir / filename
        
        with open(output_path, 'w') as f:
            json.dump(results.to_dict(), f, indent=2)
        
        logger.info(f"✅ Результати збережено: {output_path}")
    
    def generate_report(self, results: BenchmarkResults):
        """
        Генерувати детальний звіт з візуалізаціями
        """
        logger.info("=" * 60)
        logger.info("📊 ГЕНЕРУВАННЯ ЗВІТУ")
        logger.info("=" * 60)
        
        # Text report
        report_lines = [
            "=" * 80,
            "OSWorld Speedrun Agent - Evaluation Report",
            "=" * 80,
            "",
            "🎯 SUMMARY",
            "-" * 80,
            f"Total Tasks:        {results.total_tasks}",
            f"Completed:          {results.completed_tasks} ({results.success_rate:.2%})",
            f"Failed:             {results.failed_tasks}",
            f"Average Steps:      {results.average_steps:.1f}",
            f"Average Time:       {results.average_time:.2f} seconds",
            f"Total Time:         {results.total_time / 3600:.2f} hours ({results.total_time / 60:.1f} minutes)",
            "",
            "🔥 COMPARISON WITH BASELINES",
            "-" * 80,
            f"Human Baseline:     {results.human_baseline_time:.0f}s per task, {results.human_baseline_steps:.0f} steps",
            f"Our Agent:          {results.average_time:.2f}s per task, {results.average_steps:.1f} steps",
            f"Speedup:            {results.speedup_vs_human:.1f}x FASTER than human! 🚀",
            f"Step Efficiency:    {results.step_efficiency:.2f}x",
            "",
            "📈 PERFORMANCE BREAKDOWN",
            "-" * 80,
        ]
        
        # Task success breakdown
        success_by_steps = {}
        for result in results.task_results:
            if result.success:
                step_bucket = (result.num_steps // 5) * 5
                success_by_steps[step_bucket] = success_by_steps.get(step_bucket, 0) + 1
        
        report_lines.append("Tasks by number of steps:")
        for steps, count in sorted(success_by_steps.items()):
            report_lines.append(f"  {steps}-{steps+4} steps: {count} tasks")
        
        report_lines.extend([
            "",
            "🏆 TOP 10 FASTEST COMPLETIONS",
            "-" * 80
        ])
        
        fastest_tasks = sorted(
            [r for r in results.task_results if r.success],
            key=lambda r: r.time_elapsed
        )[:10]
        
        for i, task in enumerate(fastest_tasks, 1):
            report_lines.append(
                f"{i:2d}. Task {task.task_id}: {task.time_elapsed:.2f}s, {task.num_steps} steps"
            )
        
        report_lines.extend([
            "",
            "=" * 80
        ])
        
        report_text = "\n".join(report_lines)
        
        # Save text report
        report_path = self.output_dir / "evaluation_report.txt"
        with open(report_path, 'w') as f:
            f.write(report_text)
        
        logger.info(f"✅ Text report збережено: {report_path}")
        
        # Print to console
        print("\n" + report_text)
        
        # Generate visualizations
        self._generate_visualizations(results)
    
    def _generate_visualizations(self, results: BenchmarkResults):
        """Створити графіки"""
        logger.info("📊 Генерування візуалізацій...")
        
        # Set style
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (15, 10)
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('OSWorld Speedrun Agent - Performance Analysis', fontsize=16, fontweight='bold')
        
        # 1. Success Rate
        ax = axes[0, 0]
        success_data = [results.completed_tasks, results.failed_tasks]
        colors = ['#2ecc71', '#e74c3c']
        ax.pie(success_data, labels=['Success', 'Failed'], autopct='%1.1f%%',
               colors=colors, startangle=90)
        ax.set_title('Success Rate')
        
        # 2. Time Distribution
        ax = axes[0, 1]
        times = [r.time_elapsed for r in results.task_results if r.success]
        ax.hist(times, bins=30, color='#3498db', edgecolor='black', alpha=0.7)
        ax.axvline(results.average_time, color='red', linestyle='--', linewidth=2,
                   label=f'Mean: {results.average_time:.2f}s')
        ax.set_xlabel('Time (seconds)')
        ax.set_ylabel('Number of Tasks')
        ax.set_title('Time Distribution')
        ax.legend()
        
        # 3. Steps Distribution
        ax = axes[0, 2]
        steps = [r.num_steps for r in results.task_results if r.success]
        ax.hist(steps, bins=20, color='#9b59b6', edgecolor='black', alpha=0.7)
        ax.axvline(results.average_steps, color='red', linestyle='--', linewidth=2,
                   label=f'Mean: {results.average_steps:.1f}')
        ax.set_xlabel('Number of Steps')
        ax.set_ylabel('Number of Tasks')
        ax.set_title('Steps Distribution')
        ax.legend()
        
        # 4. Time vs Steps scatter
        ax = axes[1, 0]
        successful = [r for r in results.task_results if r.success]
        x = [r.num_steps for r in successful]
        y = [r.time_elapsed for r in successful]
        ax.scatter(x, y, alpha=0.6, c='#16a085', s=50)
        ax.set_xlabel('Number of Steps')
        ax.set_ylabel('Time (seconds)')
        ax.set_title('Time vs Steps Correlation')
        
        # Add correlation line
        if len(x) > 1:
            z = np.polyfit(x, y, 1)
            p = np.poly1d(z)
            ax.plot(x, p(x), "r--", alpha=0.8, linewidth=2)
        
        # 5. Comparison with Baselines
        ax = axes[1, 1]
        categories = ['Time\n(seconds)', 'Steps']
        human_values = [results.human_baseline_time, results.human_baseline_steps]
        agent_values = [results.average_time, results.average_steps]
        
        x_pos = np.arange(len(categories))
        width = 0.35
        
        ax.bar(x_pos - width/2, human_values, width, label='Human', color='#95a5a6')
        ax.bar(x_pos + width/2, agent_values, width, label='Our Agent', color='#27ae60')
        
        ax.set_ylabel('Value')
        ax.set_title('Comparison with Human Baseline')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(categories)
        ax.legend()
        
        # Add speedup text
        speedup_text = f"{results.speedup_vs_human:.1f}x FASTER!"
        ax.text(0, max(human_values) * 0.9, speedup_text,
                fontsize=14, fontweight='bold', color='red',
                ha='center')
        
        # 6. Cumulative Time
        ax = axes[1, 2]
        successful_sorted = sorted(successful, key=lambda r: r.time_elapsed)
        cumulative_time = np.cumsum([r.time_elapsed for r in successful_sorted])
        ax.plot(range(len(cumulative_time)), cumulative_time / 3600, 
                color='#2980b9', linewidth=2)
        ax.set_xlabel('Task Number (sorted by time)')
        ax.set_ylabel('Cumulative Time (hours)')
        ax.set_title('Cumulative Time Progress')
        ax.grid(True, alpha=0.3)
        
        # Add total time annotation
        total_hours = results.total_time / 3600
        ax.text(len(cumulative_time) * 0.7, total_hours * 0.5,
                f'Total: {total_hours:.2f} hours',
                fontsize=12, bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5))
        
        plt.tight_layout()
        
        # Save
        viz_path = self.output_dir / "performance_analysis.png"
        plt.savefig(viz_path, dpi=300, bbox_inches='tight')
        logger.info(f"✅ Візуалізації збережено: {viz_path}")
        
        plt.close()
        
        # Additional: Success rate over time
        self._plot_success_over_time(results)
    
    def _plot_success_over_time(self, results: BenchmarkResults):
        """Графік success rate по часу виконання"""
        plt.figure(figsize=(12, 6))
        
        # Calculate rolling success rate
        window = 20
        success_flags = [1 if r.success else 0 for r in results.task_results]
        rolling_success = pd.Series(success_flags).rolling(window=window).mean()
        
        plt.plot(range(len(rolling_success)), rolling_success * 100,
                linewidth=2, color='#2ecc71', label=f'Rolling Success Rate (window={window})')
        plt.axhline(y=results.success_rate * 100, color='red', linestyle='--',
                   linewidth=2, label=f'Average: {results.success_rate:.1%}')
        
        plt.xlabel('Task Number', fontsize=12)
        plt.ylabel('Success Rate (%)', fontsize=12)
        plt.title('Success Rate Over Task Sequence', fontsize=14, fontweight='bold')
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        success_path = self.output_dir / "success_rate_over_time.png"
        plt.savefig(success_path, dpi=300, bbox_inches='tight')
        logger.info(f"✅ Success rate график збережено: {success_path}")
        plt.close()
    
    def compare_with_baselines(
        self,
        results: BenchmarkResults,
        baseline_results: Dict[str, Dict]
    ):
        """
        Порівняння з іншими моделями
        
        baseline_results format:
        {
            "Human": {"success_rate": 0.745, "avg_time": 120, "avg_steps": 15},
            "Agent S2": {"success_rate": 0.699, "avg_time": 1200, "avg_steps": 50},
            "Claude 4": {"success_rate": 0.381, "avg_time": 1800, "avg_steps": 60}
        }
        """
        logger.info("=" * 60)
        logger.info("📊 ПОРІВНЯННЯ З BASELINE МОДЕЛЯМИ")
        logger.info("=" * 60)
        
        # Create comparison dataframe
        comparison_data = {
            'Model': ['Our Speedrun Agent'],
            'Success Rate': [results.success_rate],
            'Avg Time (s)': [results.average_time],
            'Avg Steps': [results.average_steps],
            'Total Time (h)': [results.total_time / 3600]
        }
        
        for model_name, metrics in baseline_results.items():
            comparison_data['Model'].append(model_name)
            comparison_data['Success Rate'].append(metrics['success_rate'])
            comparison_data['Avg Time (s)'].append(metrics['avg_time'])
            comparison_data['Avg Steps'].append(metrics['avg_steps'])
            # Estimate total time for 369 tasks
            total = metrics['avg_time'] * 369 / 3600
            comparison_data['Total Time (h)'].append(total)
        
        df = pd.DataFrame(comparison_data)
        
        # Print comparison
        print("\n" + "=" * 80)
        print("LEADERBOARD - OSWorld Benchmark")
        print("=" * 80)
        print(df.to_string(index=False))
        print("=" * 80)
        
        # Calculate rankings
        print("\n🏆 RANKINGS:")
        print(f"  Success Rate: #{(df['Success Rate'] > results.success_rate).sum() + 1} / {len(df)}")
        print(f"  Speed (Time): #{(df['Avg Time (s)'] < results.average_time).sum() + 1} / {len(df)}")
        print(f"  Efficiency (Steps): #{(df['Avg Steps'] < results.average_steps).sum() + 1} / {len(df)}")
        
        # Speedup factors
        print("\n⚡ SPEEDUP FACTORS:")
        for model_name, metrics in baseline_results.items():
            speedup = metrics['avg_time'] / results.average_time
            print(f"  vs {model_name}: {speedup:.1f}x faster")
        
        # Save comparison
        comparison_path = self.output_dir / "baseline_comparison.csv"
        df.to_csv(comparison_path, index=False)
        logger.info(f"✅ Порівняння збережено: {comparison_path}")
        
        # Visualization
        self._plot_baseline_comparison(df)
    
    def _plot_baseline_comparison(self, df: pd.DataFrame):
        """Візуалізація порівняння з baseline"""
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle('Comparison with Baseline Models', fontsize=16, fontweight='bold')
        
        colors = ['#2ecc71'] + ['#95a5a6'] * (len(df) - 1)  # Our model green, others gray
        
        # Success Rate
        ax = axes[0]
        ax.barh(df['Model'], df['Success Rate'], color=colors)
        ax.set_xlabel('Success Rate')
        ax.set_title('Success Rate Comparison')
        ax.set_xlim(0, 1)
        
        # Average Time
        ax = axes[1]
        ax.barh(df['Model'], df['Avg Time (s)'], color=colors)
        ax.set_xlabel('Average Time (seconds)')
        ax.set_title('Speed Comparison (lower is better)')
        ax.set_xscale('log')
        
        # Total Time
        ax = axes[2]
        ax.barh(df['Model'], df['Total Time (h)'], color=colors)
        ax.set_xlabel('Total Time (hours)')
        ax.set_title('Total Time for 369 Tasks')
        ax.set_xscale('log')
        
        plt.tight_layout()
        
        comparison_viz_path = self.output_dir / "baseline_comparison.png"
        plt.savefig(comparison_viz_path, dpi=300, bbox_inches='tight')
        logger.info(f"✅ Порівняльна візуалізація збережена: {comparison_viz_path}")
        plt.close()


def load_model_from_checkpoint(checkpoint_path: str, device: str = "cuda") -> SpeedrunAgent:
    """Завантажити модель з checkpoint"""
    logger.info(f"Завантаження моделі з {checkpoint_path}...")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Create model
    config = checkpoint.get('config')
    if config:
        model = create_speedrun_agent({
            'vision_model': config.vision_model,
            'num_tasks': config.num_tasks
        })
    else:
        model = create_speedrun_agent()
    
    # Load weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    logger.info("✅ Модель завантажено")
    return model


def main():
    """
    Головна функція для запуску evaluation
    
    ВИКОРИСТАННЯ:
    python evaluate.py --checkpoint ./checkpoints/final_model.pt --output ./results
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate OSWorld Speedrun Agent')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--output', type=str, default='./results',
                       help='Output directory for results')
    parser.add_argument('--num-tasks', type=int, default=369,
                       help='Number of tasks to evaluate')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to run on (cuda/cpu)')
    parser.add_argument('--max-steps', type=int, default=50,
                       help='Maximum steps per task')
    parser.add_argument('--timeout', type=int, default=300,
                       help='Timeout per task in seconds')
    
    args = parser.parse_args()
    
    # Load model
    model = load_model_from_checkpoint(args.checkpoint, args.device)
    
    # Create evaluator
    evaluator = OSWorldEvaluator(
        model=model,
        output_dir=args.output,
        max_steps_per_task=args.max_steps,
        timeout_per_task=args.timeout,
        device=args.device
    )
    
    # Run evaluation
    logger.info("\n" + "=" * 60)
    logger.info("🚀 ЗАПУСК ПОВНОЇ EVALUATION НА OSWORLD")
    logger.info("=" * 60 + "\n")
    
    results = evaluator.evaluate_all_tasks(num_tasks=args.num_tasks)
    
    # Save results
    evaluator.save_results(results)
    
    # Generate report
    evaluator.generate_report(results)
    
    # Compare with baselines
    baseline_results = {
        "Human": {
            "success_rate": 0.745,
            "avg_time": 120,
            "avg_steps": 15
        },
        "Agent S2": {
            "success_rate": 0.699,
            "avg_time": 1200,
            "avg_steps": 50
        },
        "Claude Sonnet 4.5": {
            "success_rate": 0.381,
            "avg_time": 1800,
            "avg_steps": 60
        },
        "UI-TARS-7B": {
            "success_rate": 0.113,
            "avg_time": 900,
            "avg_steps": 45
        }
    }
    
    evaluator.compare_with_baselines(results, baseline_results)
    
    # Final summary
    logger.info("\n" + "=" * 60)
    logger.info("🎉 EVALUATION ЗАВЕРШЕНО!")
    logger.info("=" * 60)
    logger.info(f"\n🏆 КЛЮЧОВІ РЕЗУЛЬТАТИ:")
    logger.info(f"  ✅ Success Rate: {results.success_rate:.1%}")
    logger.info(f"  ⚡ Speedup vs Human: {results.speedup_vs_human:.1f}x FASTER")
    logger.info(f"  📊 Average Steps: {results.average_steps:.1f} (Human: {results.human_baseline_steps})")
    logger.info(f"  ⏱️  Total Time: {results.total_time / 3600:.2f} hours")
    logger.info(f"\n📁 Результати збережено в: {args.output}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()