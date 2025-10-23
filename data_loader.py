"""
OSWorld Data Loader
Завантажує та обробляє траєкторії з OSWorld-Human та Jedi datasets
"""

import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging
from dataclasses import dataclass
from transformers import CLIPImageProcessor
from huggingface_hub import hf_hub_download
from datasets import load_dataset
import pickle
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class TrajectoryStep:
    """Один крок траєкторії"""
    screenshot: np.ndarray
    action_type: str
    coordinates: Tuple[int, int]
    text_input: Optional[str] = None
    key: Optional[str] = None
    success: bool = True
    step_number: int = 0


@dataclass
class Trajectory:
    """Повна траєкторія виконання завдання"""
    task_id: int
    task_description: str
    steps: List[TrajectoryStep]
    total_time: float
    success: bool
    metadata: Dict


class OSWorldDataDownloader:
    """
    Завантажує всі необхідні дані для тренування
    """
    
    def __init__(self, cache_dir: str = "./data/cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
    def download_verified_trajectories(self) -> Path:
        """Завантажити verified траєкторії з Hugging Face"""
        logger.info("📥 Завантаження OSWorld verified trajectories...")
        
        try:
            trajectory_file = hf_hub_download(
                repo_id="xlangai/osworld-trajectories",
                filename="verified_trajectories.json",
                cache_dir=self.cache_dir,
                repo_type="dataset"
            )
            logger.info(f"✅ Траєкторії завантажено: {trajectory_file}")
            return Path(trajectory_file)
        except Exception as e:
            logger.error(f"❌ Помилка завантаження: {e}")
            raise
    
    def download_jedi_dataset(self) -> None:
        """Завантажити Jedi dataset для UI grounding"""
        logger.info("📥 Завантаження Jedi dataset (4M прикладів)...")
        
        try:
            # Streaming для економії пам'яті
            jedi = load_dataset(
                "xlangai/Jedi",
                split="train",
                streaming=True,
                cache_dir=self.cache_dir
            )
            
            # Зберегти перші N прикладів для швидкого доступу
            logger.info("💾 Кешування перших 10K прикладів...")
            cache_file = self.cache_dir / "jedi_cache_10k.pkl"
            
            if not cache_file.exists():
                samples = []
                for i, sample in enumerate(tqdm(jedi, total=10000)):
                    if i >= 10000:
                        break
                    samples.append(sample)
                
                with open(cache_file, 'wb') as f:
                    pickle.dump(samples, f)
                
                logger.info(f"✅ Кеш збережено: {cache_file}")
            else:
                logger.info("✅ Кеш вже існує")
                
        except Exception as e:
            logger.error(f"❌ Помилка завантаження Jedi: {e}")
            raise
    
    def clone_osworld_human(self) -> Path:
        """Клонувати OSWorld-Human репозиторій"""
        logger.info("📥 Клонування OSWorld-Human...")
        
        repo_path = self.cache_dir / "osworld-human"
        
        if not repo_path.exists():
            import subprocess
            subprocess.run([
                "git", "clone",
                "https://github.com/WukLab/osworld-human.git",
                str(repo_path)
            ], check=True)
            logger.info(f"✅ Репозиторій клоновано: {repo_path}")
        else:
            logger.info("✅ Репозиторій вже існує")
        
        return repo_path
    
    def download_all(self) -> Dict[str, Path]:
        """Завантажити всі дані"""
        logger.info("=" * 60)
        logger.info("Початок завантаження всіх даних OSWorld")
        logger.info("=" * 60)
        
        paths = {}
        
        # 1. Verified trajectories
        paths['verified_trajectories'] = self.download_verified_trajectories()
        
        # 2. OSWorld-Human
        paths['osworld_human'] = self.clone_osworld_human()
        
        # 3. Jedi dataset
        self.download_jedi_dataset()
        paths['jedi_cache'] = self.cache_dir / "jedi_cache_10k.pkl"
        
        logger.info("=" * 60)
        logger.info("✅ Всі дані завантажено!")
        logger.info("=" * 60)
        
        return paths


class OSWorldDataProcessor:
    """
    Обробляє сирі дані в формат для тренування
    """
    
    def __init__(self, data_paths: Dict[str, Path]):
        self.data_paths = data_paths
        self.action_type_to_id = {
            'click': 0,
            'double_click': 1,
            'type': 2,
            'key_press': 3,
            'scroll': 4,
            'drag': 5,
            'wait': 6
        }
        
    def load_trajectories(self) -> List[Trajectory]:
        """Завантажити всі траєкторії"""
        logger.info("📂 Завантаження траєкторій...")
        
        trajectories = []
        
        # Load verified trajectories
        with open(self.data_paths['verified_trajectories']) as f:
            data = json.load(f)
        
        logger.info(f"Знайдено {len(data)} траєкторій")
        
        for traj_data in tqdm(data, desc="Обробка траєкторій"):
            try:
                trajectory = self._parse_trajectory(traj_data)
                if trajectory:
                    trajectories.append(trajectory)
            except Exception as e:
                logger.warning(f"Помилка обробки траєкторії: {e}")
                continue
        
        logger.info(f"✅ Успішно оброблено {len(trajectories)} траєкторій")
        return trajectories
    
    def _parse_trajectory(self, traj_data: Dict) -> Optional[Trajectory]:
        """Парсити одну траєкторію"""
        
        task_id = traj_data.get('task_id', 0)
        task_description = traj_data.get('instruction', '')
        
        steps = []
        for i, step_data in enumerate(traj_data.get('trajectory', [])):
            try:
                step = TrajectoryStep(
                    screenshot=self._load_screenshot(step_data.get('screenshot')),
                    action_type=step_data.get('action', 'click'),
                    coordinates=tuple(step_data.get('pos', [0, 0])),
                    text_input=step_data.get('text'),
                    key=step_data.get('key'),
                    success=step_data.get('success', True),
                    step_number=i
                )
                steps.append(step)
            except Exception as e:
                logger.warning(f"Помилка парсингу кроку {i}: {e}")
                continue
        
        if not steps:
            return None
        
        return Trajectory(
            task_id=task_id,
            task_description=task_description,
            steps=steps,
            total_time=traj_data.get('time', 0.0),
            success=traj_data.get('success', False),
            metadata=traj_data.get('metadata', {})
        )
    
    def _load_screenshot(self, screenshot_path: Optional[str]) -> np.ndarray:
        """Завантажити скріншот"""
        if screenshot_path and os.path.exists(screenshot_path):
            try:
                img = Image.open(screenshot_path).convert('RGB')
                return np.array(img)
            except:
                pass
        
        # Fallback: створити dummy image
        return np.zeros((224, 224, 3), dtype=np.uint8)
    
    def create_training_cache(
        self,
        trajectories: List[Trajectory],
        output_path: Path
    ) -> None:
        """
        Створити оптимізований кеш для швидкого тренування
        """
        logger.info("💾 Створення training cache...")
        
        cache = {
            'trajectories': trajectories,
            'num_tasks': max(t.task_id for t in trajectories) + 1,
            'action_type_to_id': self.action_type_to_id,
            'stats': {
                'total_trajectories': len(trajectories),
                'total_steps': sum(len(t.steps) for t in trajectories),
                'successful_trajectories': sum(1 for t in trajectories if t.success)
            }
        }
        
        with open(output_path, 'wb') as f:
            pickle.dump(cache, f)
        
        logger.info(f"✅ Cache збережено: {output_path}")
        logger.info(f"📊 Статистика:")
        for key, value in cache['stats'].items():
            logger.info(f"   {key}: {value}")


class OSWorldDataset(Dataset):
    """
    PyTorch Dataset для OSWorld траєкторій
    """
    
    def __init__(
        self,
        cache_path: Path,
        image_processor: CLIPImageProcessor,
        augment: bool = False
    ):
        logger.info(f"Завантаження dataset з {cache_path}...")
        
        with open(cache_path, 'rb') as f:
            cache = pickle.load(f)
        
        self.trajectories = cache['trajectories']
        self.action_type_to_id = cache['action_type_to_id']
        self.image_processor = image_processor
        self.augment = augment
        
        # Flatten trajectories into individual steps
        self.samples = []
        for traj in self.trajectories:
            for step in traj.steps:
                self.samples.append({
                    'task_id': traj.task_id,
                    'task_description': traj.task_description,
                    'step': step,
                    'trajectory_success': traj.success
                })
        
        logger.info(f"✅ Dataset готовий: {len(self.samples)} samples")
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        step = sample['step']
        
        # Process screenshot
        screenshot = Image.fromarray(step.screenshot)
        
        # Apply augmentation if enabled
        if self.augment:
            screenshot = self._augment_image(screenshot)
        
        # Process with CLIP processor
        processed = self.image_processor(
            images=screenshot,
            return_tensors="pt"
        )
        image_tensor = processed['pixel_values'].squeeze(0)
        
        # Action type
        action_id = self.action_type_to_id.get(step.action_type, 0)
        
        # Coordinates (normalized to [0, 1])
        coords = torch.tensor([
            step.coordinates[0] / 1920.0,  # Assume 1920x1080
            step.coordinates[1] / 1080.0
        ], dtype=torch.float32)
        
        return {
            'image': image_tensor,
            'task_id': torch.tensor(sample['task_id'], dtype=torch.long),
            'action_type': torch.tensor(action_id, dtype=torch.long),
            'coordinates': coords,
            'success': torch.tensor(sample['trajectory_success'], dtype=torch.bool)
        }
    
    def _augment_image(self, image: Image.Image) -> Image.Image:
        """Простий augmentation"""
        import random
        from torchvision import transforms
        
        aug = transforms.Compose([
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.RandomAffine(degrees=0, translate=(0.05, 0.05))
        ])
        
        return aug(image)


def create_dataloaders(
    cache_path: Path,
    batch_size: int = 32,
    num_workers: int = 4,
    train_split: float = 0.9
) -> Tuple[DataLoader, DataLoader]:
    """
    Створити train та validation dataloaders
    """
    logger.info("Створення DataLoaders...")
    
    # Image processor
    image_processor = CLIPImageProcessor.from_pretrained(
        "openai/clip-vit-base-patch32"
    )
    
    # Load full dataset
    full_dataset = OSWorldDataset(
        cache_path=cache_path,
        image_processor=image_processor,
        augment=False
    )
    
    # Split
    train_size = int(len(full_dataset) * train_split)
    val_size = len(full_dataset) - train_size
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset,
        [train_size, val_size]
    )
    
    # Enable augmentation for training
    train_dataset.dataset.augment = True
    
    # Create loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    logger.info(f"✅ Train batches: {len(train_loader)}")
    logger.info(f"✅ Val batches: {len(val_loader)}")
    
    return train_loader, val_loader


if __name__ == "__main__":
    # Test pipeline
    logger.info("Тестування data pipeline...")
    
    # 1. Download data
    downloader = OSWorldDataDownloader(cache_dir="./data/cache")
    data_paths = downloader.download_all()
    
    # 2. Process data
    processor = OSWorldDataProcessor(data_paths)
    trajectories = processor.load_trajectories()
    
    # 3. Create cache
    cache_path = Path("./data/cache/training_cache.pkl")
    processor.create_training_cache(trajectories, cache_path)
    
    # 4. Create dataloaders
    train_loader, val_loader = create_dataloaders(
        cache_path=cache_path,
        batch_size=8,
        num_workers=2
    )
    
    # 5. Test batch
    logger.info("Тестування batch...")
    batch = next(iter(train_loader))
    logger.info(f"Image shape: {batch['image'].shape}")
    logger.info(f"Task IDs: {batch['task_id']}")
    logger.info(f"Action types: {batch['action_type']}")
    logger.info(f"Coordinates: {batch['coordinates']}")
    
    logger.info("✅ Data pipeline працює!")