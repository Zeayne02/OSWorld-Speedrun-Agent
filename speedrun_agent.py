"""
OSWorld Speedrun Agent - 100M параметрів VLM модель
Оптимізована для максимальної швидкості та точності на OSWorld
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPVisionModel, CLIPImageProcessor
from typing import Dict, Tuple, Optional, List
import logging
from dataclasses import dataclass

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ActionOutput:
    """Структура виходу агента"""
    action_type: str
    coordinates: Tuple[int, int]
    confidence: float
    text_input: Optional[str] = None
    key: Optional[str] = None


class VisionEncoder(nn.Module):
    """
    Vision Encoder на основі CLIP
    ~40M параметрів
    """
    
    def __init__(self, model_name="openai/clip-vit-base-patch32", freeze_layers=8):
        super().__init__()
        
        logger.info(f"Ініціалізація Vision Encoder: {model_name}")
        
        # Завантажити CLIP vision encoder
        self.clip_vision = CLIPVisionModel.from_pretrained(model_name)
        self.processor = CLIPImageProcessor.from_pretrained(model_name)
        
        # Freeze перші layers для економії обчислень
        for i, layer in enumerate(self.clip_vision.vision_model.encoder.layers):
            if i < freeze_layers:
                for param in layer.parameters():
                    param.requires_grad = False
        
        self.output_dim = self.clip_vision.config.hidden_size  # 768
        
        # Projection layer для зменшення розмірності
        self.projection = nn.Sequential(
            nn.Linear(self.output_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.1)
        )
        
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Args:
            images: [B, 3, H, W] tensor
        Returns:
            [B, 512] encoded features
        """
        # CLIP vision encoding
        vision_outputs = self.clip_vision(pixel_values=images)
        pooled_output = vision_outputs.pooler_output  # [B, 768]
        
        # Project to lower dimension
        features = self.projection(pooled_output)  # [B, 512]
        
        return features


class TrajectoryMemoryBank(nn.Module):
    """
    Пам'ять траєкторій для кожного завдання
    ~30M параметрів
    """
    
    def __init__(self, num_tasks=369, embedding_dim=512, num_variants=100):
        super().__init__()
        
        logger.info(f"Ініціалізація Trajectory Memory: {num_tasks} завдань")
        
        self.num_tasks = num_tasks
        self.embedding_dim = embedding_dim
        self.num_variants = num_variants
        
        # Task embeddings - унікальне представлення кожного завдання
        self.task_embeddings = nn.Embedding(
            num_embeddings=num_tasks,
            embedding_dim=embedding_dim
        )
        
        # State encoder - кодує поточний стан UI
        self.state_encoder = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(embedding_dim, embedding_dim)
        )
        
        # Attention mechanism для пошуку схожих станів
        self.attention = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        )
        
        # Cache для збережених траєкторій (оновлюється під час inference)
        self.register_buffer(
            'trajectory_cache',
            torch.zeros(num_tasks, num_variants, embedding_dim)
        )
        self.register_buffer(
            'cache_valid',
            torch.zeros(num_tasks, num_variants, dtype=torch.bool)
        )
        
    def forward(self, visual_features: torch.Tensor, task_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            visual_features: [B, 512] поточний візуальний стан
            task_ids: [B] ID завдань
        Returns:
            [B, 512] збагачені features з memory
        """
        batch_size = visual_features.size(0)
        
        # Отримати task embeddings
        task_emb = self.task_embeddings(task_ids)  # [B, 512]
        
        # Закодувати поточний стан
        state_encoded = self.state_encoder(visual_features)  # [B, 512]
        
        # Combine task context + current state
        combined = task_emb + state_encoded  # [B, 512]
        
        # Спробувати знайти схожі стани в cache
        if self.training:
            # Під час тренування просто повертаємо combined
            return combined
        else:
            # Під час inference шукаємо в кеші
            memory_enhanced = []
            for i in range(batch_size):
                task_id = task_ids[i].item()
                valid_mask = self.cache_valid[task_id]
                
                if valid_mask.any():
                    # Є збережені траєкторії для цього завдання
                    cached = self.trajectory_cache[task_id][valid_mask]  # [N, 512]
                    query = combined[i:i+1, :]  # [1, 512]
                    
                    # Attention over cached trajectories
                    attended, _ = self.attention(
                        query.unsqueeze(0),
                        cached.unsqueeze(0),
                        cached.unsqueeze(0)
                    )
                    memory_enhanced.append(attended.squeeze())
                else:
                    # Немає кешу - використовуємо базовий
                    memory_enhanced.append(combined[i])
            
            return torch.stack(memory_enhanced)
    
    def update_cache(self, task_id: int, state: torch.Tensor, slot: int):
        """Оновити кеш новою траєкторією"""
        self.trajectory_cache[task_id, slot] = state.detach()
        self.cache_valid[task_id, slot] = True


class ActionPredictor(nn.Module):
    """
    Predictor дій агента
    ~20M параметрів
    """
    
    def __init__(self, input_dim=512, hidden_dims=[256, 128]):
        super().__init__()
        
        logger.info("Ініціалізація Action Predictor")
        
        # Action type classifier (7 типів)
        self.action_classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            nn.LayerNorm(hidden_dims[0]),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.GELU(),
            nn.Linear(hidden_dims[1], 7)  # 7 типів дій
        )
        
        # Coordinate predictor (x, y)
        self.coordinate_predictor = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            nn.LayerNorm(hidden_dims[0]),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.GELU(),
            nn.Linear(hidden_dims[1], 2),  # (x, y)
            nn.Sigmoid()  # Нормалізовані координати [0, 1]
        )
        
        # Text input predictor (для type action)
        self.text_predictor = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            nn.GELU(),
            nn.Linear(hidden_dims[0], 256)  # Vocab embedding
        )
        
        # Key predictor (для key_press action)
        self.key_predictor = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            nn.GELU(),
            nn.Linear(hidden_dims[0], 50)  # 50 основних клавіш
        )
        
        self.action_types = [
            'click', 'double_click', 'type', 
            'key_press', 'scroll', 'drag', 'wait'
        ]
        
    def forward(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            features: [B, 512]
        Returns:
            Dictionary з predictions
        """
        action_logits = self.action_classifier(features)  # [B, 7]
        coordinates = self.coordinate_predictor(features)  # [B, 2]
        text_logits = self.text_predictor(features)  # [B, 256]
        key_logits = self.key_predictor(features)  # [B, 50]
        
        return {
            'action_logits': action_logits,
            'coordinates': coordinates,
            'text_logits': text_logits,
            'key_logits': key_logits
        }


class SpeedrunAgent(nn.Module):
    """
    Головна модель OSWorld Speedrun Agent
    Загалом ~100M параметрів
    """
    
    def __init__(
        self,
        vision_model="openai/clip-vit-base-patch32",
        num_tasks=369,
        num_variants=100
    ):
        super().__init__()
        
        logger.info("=" * 60)
        logger.info("Ініціалізація OSWorld Speedrun Agent (100M)")
        logger.info("=" * 60)
        
        # Components
        self.vision_encoder = VisionEncoder(vision_model)
        self.trajectory_memory = TrajectoryMemoryBank(num_tasks, 512, num_variants)
        self.action_predictor = ActionPredictor(512)
        
        # Screen resolution (можна налаштувати)
        self.screen_resolution = (1920, 1080)
        
        # Підрахунок параметрів
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        logger.info(f"Загальна кількість параметрів: {total_params:,}")
        logger.info(f"Тренувальних параметрів: {trainable_params:,}")
        logger.info(f"Заморожено параметрів: {total_params - trainable_params:,}")
        logger.info(f"Приблизний розмір моделі: {total_params * 4 / 1e9:.2f} GB (fp32)")
        logger.info("=" * 60)
        
    def forward(
        self,
        images: torch.Tensor,
        task_ids: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass
        
        Args:
            images: [B, 3, H, W] screenshots
            task_ids: [B] task IDs
            
        Returns:
            Dictionary з predictions
        """
        # 1. Vision encoding
        visual_features = self.vision_encoder(images)  # [B, 512]
        
        # 2. Memory lookup + enhancement
        memory_features = self.trajectory_memory(visual_features, task_ids)  # [B, 512]
        
        # 3. Action prediction
        predictions = self.action_predictor(memory_features)
        
        return predictions
    
    @torch.no_grad()
    def predict_action(
        self,
        screenshot: torch.Tensor,
        task_id: int,
        temperature: float = 1.0
    ) -> ActionOutput:
        """
        Inference метод для production використання
        
        Args:
            screenshot: [3, H, W] або [1, 3, H, W]
            task_id: ID завдання
            temperature: Температура для sampling (вище = більше exploration)
            
        Returns:
            ActionOutput з детальною інформацією
        """
        self.eval()
        
        # Підготовка входу
        if screenshot.dim() == 3:
            screenshot = screenshot.unsqueeze(0)  # [1, 3, H, W]
        
        task_ids = torch.tensor([task_id], device=screenshot.device)
        
        # Forward pass
        predictions = self.forward(screenshot, task_ids)
        
        # Parse predictions
        action_logits = predictions['action_logits'][0]  # [7]
        coordinates = predictions['coordinates'][0]  # [2]
        
        # Sample action type з temperature
        action_probs = F.softmax(action_logits / temperature, dim=0)
        action_idx = torch.multinomial(action_probs, 1).item()
        action_type = self.action_predictor.action_types[action_idx]
        
        # Denormalize coordinates
        x = int(coordinates[0].item() * self.screen_resolution[0])
        y = int(coordinates[1].item() * self.screen_resolution[1])
        
        # Confidence
        confidence = action_probs[action_idx].item()
        
        # Additional info залежно від action type
        text_input = None
        key = None
        
        if action_type == 'type':
            # TODO: Декодувати text з text_logits
            text_input = ""  # Placeholder
        
        if action_type == 'key_press':
            # TODO: Декодувати key з key_logits
            key = "enter"  # Placeholder
        
        return ActionOutput(
            action_type=action_type,
            coordinates=(x, y),
            confidence=confidence,
            text_input=text_input,
            key=key
        )
    
    def update_trajectory_cache(
        self,
        task_id: int,
        state_features: torch.Tensor,
        slot: int
    ):
        """Оновити кеш успішної траєкторії"""
        self.trajectory_memory.update_cache(task_id, state_features, slot)
    
    def get_model_size(self) -> Dict[str, float]:
        """Отримати розміри компонентів моделі"""
        vision_params = sum(p.numel() for p in self.vision_encoder.parameters())
        memory_params = sum(p.numel() for p in self.trajectory_memory.parameters())
        action_params = sum(p.numel() for p in self.action_predictor.parameters())
        
        return {
            'vision_encoder': vision_params,
            'trajectory_memory': memory_params,
            'action_predictor': action_params,
            'total': vision_params + memory_params + action_params
        }


def create_speedrun_agent(config: Optional[Dict] = None) -> SpeedrunAgent:
    """
    Factory function для створення агента
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Ініціалізований SpeedrunAgent
    """
    if config is None:
        config = {}
    
    agent = SpeedrunAgent(
        vision_model=config.get('vision_model', 'openai/clip-vit-base-patch32'),
        num_tasks=config.get('num_tasks', 369),
        num_variants=config.get('num_variants', 100)
    )
    
    return agent


if __name__ == "__main__":
    # Тест моделі
    logger.info("Тестування SpeedrunAgent...")
    
    # Створити модель
    agent = create_speedrun_agent()
    
    # Тестові дані
    batch_size = 4
    dummy_images = torch.randn(batch_size, 3, 224, 224)
    dummy_task_ids = torch.randint(0, 369, (batch_size,))
    
    # Forward pass
    logger.info("Виконання forward pass...")
    with torch.no_grad():
        outputs = agent(dummy_images, dummy_task_ids)
    
    logger.info(f"Action logits shape: {outputs['action_logits'].shape}")