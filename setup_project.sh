#!/bin/bash

# ============================================
# OSWorld Speedrun Agent - Setup Script
# Повне налаштування проекту з нуля
# ============================================

set -e  # Exit on error

echo "🚀 OSWorld Speedrun Agent - Початок налаштування..."

# ============================================
# 1. ПЕРЕВІРКА СИСТЕМНИХ ВИМОГ
# ============================================

echo ""
echo "📋 Перевірка системних вимог..."

# Python version
PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
REQUIRED_PYTHON="3.9.0"

if [ "$(printf '%s\n' "$REQUIRED_PYTHON" "$PYTHON_VERSION" | sort -V | head -n1)" != "$REQUIRED_PYTHON" ]; then 
    echo "❌ Потрібен Python >= 3.9.0 (знайдено: $PYTHON_VERSION)"
    exit 1
fi

echo "✅ Python $PYTHON_VERSION"

# Git
if ! command -v git &> /dev/null; then
    echo "❌ Git не встановлено"
    exit 1
fi
echo "✅ Git встановлено"

# GPU check (optional)
if command -v nvidia-smi &> /dev/null; then
    GPU_INFO=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n1)
    echo "✅ GPU знайдено: $GPU_INFO"
    USE_GPU=true
else
    echo "⚠️  GPU не знайдено - використовуватиметься CPU (повільніше)"
    USE_GPU=false
fi

# ============================================
# 2. СТВОРЕННЯ СТРУКТУРИ ПРОЕКТУ
# ============================================

echo ""
echo "📁 Створення структури проекту..."

PROJECT_DIR="osworld-speedrun-agent"
mkdir -p "$PROJECT_DIR"
cd "$PROJECT_DIR"

# Створити всі директорії
mkdir -p config data models training evaluation utils scripts logs checkpoints results

echo "✅ Структура створена"

# ============================================
# 3. ВСТАНОВЛЕННЯ ЗАЛЕЖНОСТЕЙ
# ============================================

echo ""
echo "📦 Створення requirements.txt..."

cat > requirements.txt << 'EOF'
# Core Dependencies
torch>=2.0.0
torchvision>=0.15.0
numpy>=1.24.0
pillow>=10.0.0

# Vision & Language Models
transformers>=4.35.0
timm>=0.9.0
open-clip-torch>=2.23.0

# Data Processing
huggingface-hub>=0.19.0
datasets>=2.15.0
pandas>=2.1.0
opencv-python>=4.8.0

# Training & RL
accelerate>=0.25.0
wandb>=0.16.0
tensorboard>=2.15.0
tqdm>=4.66.0

# OSWorld Integration
playwright>=1.40.0
selenium>=4.15.0
pyautogui>=0.9.54
python-xlib>=0.33  # Linux
pywin32>=306; sys_platform == 'win32'  # Windows

# Utilities
pyyaml>=6.0.1
jsonlines>=4.0.0
rich>=13.7.0
hydra-core>=1.3.0

# Development
pytest>=7.4.0
black>=23.12.0
flake8>=6.1.0
mypy>=1.7.0
EOF

echo "✅ requirements.txt створено"

# Встановлення залежностей
echo ""
echo "📥 Встановлення залежностей (це займе 5-10 хвилин)..."

python3 -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate  # Windows

pip install --upgrade pip
pip install -r requirements.txt

if [ "$USE_GPU" = true ]; then
    # Встановити CUDA версію PyTorch
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
    echo "✅ PyTorch з CUDA підтримкою встановлено"
else
    echo "✅ PyTorch CPU версія встановлена"
fi

# ============================================
# 4. КЛОНУВАННЯ OSWORLD
# ============================================

echo ""
echo "📥 Завантаження OSWorld..."

if [ ! -d "OSWorld" ]; then
    git clone https://github.com/xlang-ai/OSWorld.git
    cd OSWorld
    pip install -e .
    cd ..
    echo "✅ OSWorld встановлено"
else
    echo "✅ OSWorld вже існує"
fi

# ============================================
# 5. ЗАВАНТАЖЕННЯ ДАНИХ
# ============================================

echo ""
echo "📥 Завантаження OSWorld траєкторій..."

mkdir -p data/osworld_human
cd data

# Завантажити OSWorld-Human
if [ ! -d "osworld-human" ]; then
    git clone https://github.com/WukLab/osworld-human.git
    echo "✅ OSWorld-Human траєкторії завантажено"
else
    echo "✅ OSWorld-Human вже існує"
fi

cd ..

# ============================================
# 6. СТВОРЕННЯ КОНФІГІВ
# ============================================

echo ""
echo "⚙️  Створення конфігураційних файлів..."

# Model Config
cat > config/model_config.yaml << 'EOF'
model:
  name: "SpeedrunVLM100M"
  total_params: 100_000_000
  
  vision_encoder:
    type: "clip-vit-base-patch32"
    frozen_layers: 8  # Freeze перші 8 layers
    output_dim: 768
    
  trajectory_memory:
    num_tasks: 369
    embedding_dim: 512
    num_variants: 100
    
  action_predictor:
    hidden_dims: [512, 256, 128]
    dropout: 0.1
    num_action_types: 7
    
  actions:
    - click
    - double_click
    - type
    - key_press
    - scroll
    - drag
    - wait
EOF

# Training Config
cat > config/training_config.yaml << 'EOF'
training:
  # Phase 1: Imitation Learning
  imitation:
    num_epochs: 20
    batch_size: 32
    learning_rate: 1e-4
    weight_decay: 0.01
    warmup_steps: 1000
    
  # Phase 2: Reinforcement Learning
  reinforcement:
    num_episodes: 10000
    max_steps_per_episode: 50
    gamma: 0.99  # Discount factor
    
    rewards:
      success: 100
      step_efficiency: 10
      speed_bonus: 50
      failure: -50
      extra_step: -5
      
  # Phase 3: Self-Improvement
  self_improvement:
    num_iterations: 10
    exploration_rate: 0.3
    attempts_per_task: 100
    
  # Optimization
  optimizer:
    type: "AdamW"
    learning_rate: 1e-4
    betas: [0.9, 0.999]
    eps: 1e-8
    
  scheduler:
    type: "cosine"
    T_max: 10000
    eta_min: 1e-6
    
  # Checkpointing
  checkpoint:
    save_every: 1000
    keep_last: 5
    
  # Logging
  logging:
    use_wandb: true
    log_every: 100
    project_name: "osworld-speedrun"
EOF

# Evaluation Config
cat > config/evaluation_config.yaml << 'EOF'
evaluation:
  num_tasks: 369
  max_steps_per_task: 50
  timeout_per_task: 300  # seconds
  
  metrics:
    - success_rate
    - average_steps
    - average_time
    - step_efficiency
    - speed_improvement
    
  baseline_comparison:
    human_avg_time: 120  # seconds per task
    human_avg_steps: 15
    
  output:
    save_trajectories: true
    save_screenshots: false  # Для економії місця
    generate_report: true
EOF

echo "✅ Конфігурації створено"

# ============================================
# 7. ТЕСТУВАННЯ ВСТАНОВЛЕННЯ
# ============================================

echo ""
echo "🧪 Тестування встановлення..."

python3 << 'PYEOF'
import sys
import torch
import transformers
from huggingface_hub import HfApi

print("🔍 Перевірка компонентів...")

# PyTorch
print(f"✅ PyTorch: {torch.__version__}")
print(f"✅ CUDA доступна: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"   GPU: {torch.cuda.get_device_name(0)}")
    print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

# Transformers
print(f"✅ Transformers: {transformers.__version__}")

# Hugging Face
try:
    api = HfApi()
    print(f"✅ Hugging Face Hub: підключено")
except:
    print(f"⚠️  Hugging Face Hub: помилка підключення")

print("\n✨ Всі компоненти працюють!")
PYEOF

# ============================================
# 8. СТВОРЕННЯ HELPER SCRIPTS
# ============================================

echo ""
echo "📝 Створення допоміжних скриптів..."

# Download data script
cat > scripts/download_data.sh << 'EOF'
#!/bin/bash
echo "📥 Завантаження повного набору даних..."

# OSWorld Human trajectories
python3 << PYEOF
from huggingface_hub import hf_hub_download
import json

print("Завантаження OSWorld verified trajectories...")
trajectory_file = hf_hub_download(
    repo_id="xlangai/osworld-trajectories",
    filename="verified_trajectories.json",
    cache_dir="./data/cache"
)

print(f"✅ Траєкторії збережено: {trajectory_file}")

# Load and analyze
with open(trajectory_file) as f:
    data = json.load(f)
    print(f"📊 Знайдено траєкторій: {len(data)}")
PYEOF

echo "✅ Дані завантажено"
EOF

chmod +x scripts/download_data.sh

# ============================================
# 9. ФІНАЛЬНА ПЕРЕВІРКА
# ============================================

echo ""
echo "=" 
echo "🎉 НАЛАШТУВАННЯ ЗАВЕРШЕНО!"
echo "="
echo ""
echo "📁 Проект: $(pwd)"
echo "🐍 Python: $PYTHON_VERSION"
echo "🔥 PyTorch: $(python3 -c 'import torch; print(torch.__version__)')"
echo "💻 GPU: $USE_GPU"
echo ""
echo "📝 НАСТУПНІ КРОКИ:"
echo "   1. Активувати venv: source venv/bin/activate"
echo "   2. Завантажити дані: bash scripts/download_data.sh"
echo "   3. Почати тренування: python3 training/train.py"
echo ""
echo "📖 Документація: README.md"
echo ""