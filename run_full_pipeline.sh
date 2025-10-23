#!/bin/bash

# ============================================
# OSWorld Speedrun Agent - Full Pipeline
# Автоматичний запуск ВСЬОГО процесу
# ============================================

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
PURPLE='\033[0;35m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

# Functions
print_header() {
    echo ""
    echo -e "${PURPLE}═══════════════════════════════════════════════════════════${NC}"
    echo -e "${PURPLE}  $1${NC}"
    echo -e "${PURPLE}═══════════════════════════════════════════════════════════${NC}"
    echo ""
}

print_success() {
    echo -e "${GREEN}✅ $1${NC}"
}

print_error() {
    echo -e "${RED}❌ $1${NC}"
}

print_info() {
    echo -e "${CYAN}ℹ️  $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠️  $1${NC}"
}

# ASCII Art Logo
echo ""
echo -e "${CYAN}"
cat << "EOF"
   ____  ______       __           __     __   _____                   __                 
  / __ \/ ___/ |     / /___  _____/ /____/ /  / ___/____  ___  ___  __/ /______  ______  
 / / / /\__ \| | /| / / __ \/ ___/ / __  /   \__ \/ __ \/ _ \/ _ \/ _  / ___/ / / / __ \ 
/ /_/ /___/ /| |/ |/ / /_/ / /  / / /_/ /   ___/ / /_/ /  __/  __/ /_/ / /  / /_/ / / / / 
\____//____/ |__/|__/\____/_/  /_/\__,_/   /____/ .___/\___/\___/\__,_/_/   \__,_/_/ /_/  
                                               /_/                                         
                    100M Parameter Vision-Language-Action Model
                         🚀 ПОВНИЙ АВТОМАТИЧНИЙ ЗАПУСК 🚀
EOF
echo -e "${NC}"

# ============================================
# STEP 0: Перевірка аргументів
# ============================================

print_header "НАЛАШТУВАННЯ"

MODE="full"  # full, train, eval
SKIP_SETUP=false
SKIP_DOWNLOAD=false
SKIP_TRAIN=false
USE_PRETRAINED=false

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --mode)
            MODE="$2"
            shift 2
            ;;
        --skip-setup)
            SKIP_SETUP=true
            shift
            ;;
        --skip-download)
            SKIP_DOWNLOAD=true
            shift
            ;;
        --skip-train)
            SKIP_TRAIN=true
            shift
            ;;
        --use-pretrained)
            USE_PRETRAINED=true
            shift
            ;;
        --help)
            echo "Використання: $0 [OPTIONS]"
            echo ""
            echo "Опції:"
            echo "  --mode MODE           Режим: full, train, eval (default: full)"
            echo "  --skip-setup          Пропустити налаштування середовища"
            echo "  --skip-download       Пропустити завантаження даних"
            echo "  --skip-train          Пропустити тренування"
            echo "  --use-pretrained      Використати pre-trained модель"
            echo "  --help                Показати цю довідку"
            exit 0
            ;;
        *)
            print_error "Невідомий аргумент: $1"
            exit 1
            ;;
    esac
done

print_info "Режим: $MODE"
print_info "Skip setup: $SKIP_SETUP"
print_info "Skip download: $SKIP_DOWNLOAD"
print_info "Skip train: $SKIP_TRAIN"
print_info "Use pretrained: $USE_PRETRAINED"

# ============================================
# STEP 1: Налаштування середовища
# ============================================

if [ "$SKIP_SETUP" = false ]; then
    print_header "КРОК 1: НАЛАШТУВАННЯ СЕРЕДОВИЩА"
    
    if [ ! -f "scripts/setup_project.sh" ]; then
        print_error "setup_project.sh не знайдено!"
        exit 1
    fi
    
    bash scripts/setup_project.sh
    
    print_success "Середовище налаштовано"
else
    print_warning "Пропускаємо налаштування середовища"
fi

# Activate virtual environment
if [ -d "venv" ]; then
    print_info "Активація віртуального середовища..."
    source venv/bin/activate || source venv/Scripts/activate
    print_success "Віртуальне середовище активовано"
else
    print_error "Віртуальне середовище не знайдено!"
    exit 1
fi

# ============================================
# STEP 2: Завантаження даних
# ============================================

if [ "$SKIP_DOWNLOAD" = false ] && [ "$MODE" != "eval" ]; then
    print_header "КРОК 2: ЗАВАНТАЖЕННЯ ДАНИХ"
    
    python3 << 'PYEOF'
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))

from data.data_loader import OSWorldDataDownloader, OSWorldDataProcessor

print("📥 Завантаження OSWorld даних...")

# Download
downloader = OSWorldDataDownloader(cache_dir="./data/cache")
data_paths = downloader.download_all()

# Process
processor = OSWorldDataProcessor(data_paths)
trajectories = processor.load_trajectories()

# Create cache
cache_path = Path("./data/cache/training_cache.pkl")
processor.create_training_cache(trajectories, cache_path)

print("✅ Дані готові!")
PYEOF
    
    print_success "Дані завантажено та оброблено"
else
    print_warning "Пропускаємо завантаження даних"
fi

# ============================================
# STEP 3: Тренування моделі
# ============================================

if [ "$SKIP_TRAIN" = false ] && [ "$USE_PRETRAINED" = false ] && [ "$MODE" != "eval" ]; then
    print_header "КРОК 3: ТРЕНУВАННЯ МОДЕЛІ"
    
    print_info "Це займе 6-12 годин на GPU або 48+ годин на CPU..."
    print_info "Можна перервати (Ctrl+C) та продовжити пізніше"
    
    # Ask for confirmation
    read -p "Почати тренування? (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        
        print_info "═══════════════════════════════════════════════════════"
        print_info "  PHASE 1: IMITATION LEARNING (20 epochs)"
        print_info "═══════════════════════════════════════════════════════"
        
        python training/train.py \
            --config config/training_config.yaml \
            --output-dir ./checkpoints \
            --use-wandb
        
        print_success "Тренування завершено!"
        
    else
        print_warning "Тренування скасовано користувачем"
        exit 0
    fi
    
elif [ "$USE_PRETRAINED" = true ]; then
    print_header "КРОК 3: ЗАВАНТАЖЕННЯ PRE-TRAINED МОДЕЛІ"
    
    print_info "Завантаження pre-trained моделі..."
    
    # Download pretrained model (mock - в реальності з Hugging Face Hub)
    mkdir -p checkpoints
    
    python3 << 'PYEOF'
from huggingface_hub import hf_hub_download

print("📥 Завантаження з Hugging Face...")
model_path = hf_hub_download(
    repo_id="YOUR_USERNAME/osworld-speedrun-100m",
    filename="final_model.pt",
    cache_dir="./checkpoints"
)
print(f"✅ Модель завантажено: {model_path}")
PYEOF
    
    print_success "Pre-trained модель готова"
else
    print_warning "Пропускаємо тренування"
fi

# ============================================
# STEP 4: Evaluation на OSWorld
# ============================================

if [ "$MODE" = "full" ] || [ "$MODE" = "eval" ]; then
    print_header "КРОК 4: EVALUATION НА OSWORLD"
    
    print_info "Запуск speedrun на всіх 369 завданнях..."
    print_info "Це займе 20-60 хвилин залежно від hardware"
    
    # Determine checkpoint path
    if [ "$USE_PRETRAINED" = true ]; then
        CHECKPOINT="./checkpoints/final_model.pt"
    else
        CHECKPOINT="./checkpoints/final_model.pt"
    fi
    
    if [ ! -f "$CHECKPOINT" ]; then
        print_error "Checkpoint не знайдено: $CHECKPOINT"
        exit 1
    fi
    
    print_info "Використовуємо checkpoint: $CHECKPOINT"
    
    # Run evaluation
    python evaluation/evaluate.py \
        --checkpoint "$CHECKPOINT" \
        --num-tasks 369 \
        --output ./results \
        --device cuda \
        --max-steps 50 \
        --timeout 300
    
    print_success "Evaluation завершено!"
    
    # ============================================
    # STEP 5: Генерування звітів
    # ============================================
    
    print_header "КРОК 5: ГЕНЕРУВАННЯ ЗВІТІВ"
    
    # Find latest results file
    RESULTS_FILE=$(ls -t results/osworld_results_*.json | head -1)
    
    if [ -f "$RESULTS_FILE" ]; then
        print_info "Результати: $RESULTS_FILE"
        
        # Display summary
        python3 << PYEOF
import json

with open('$RESULTS_FILE') as f:
    results = json.load(f)

summary = results['summary']

print("\n" + "="*60)
print("🏆 ФІНАЛЬНІ РЕЗУЛЬТАТИ")
print("="*60)
print(f"✅ Success Rate:     {summary['success_rate']:.1%}")
print(f"⚡ Avg Time:         {summary['average_time']:.2f}s")
print(f"📊 Avg Steps:        {summary['average_steps']:.1f}")
print(f"🚀 Speedup vs Human: {summary['speedup_vs_human']:.1f}x FASTER")
print(f"⏱️  Total Time:       {summary['total_time']/3600:.2f} hours")
print("="*60)
PYEOF
        
        print_success "Звіти згенеровано в ./results/"
        
    else
        print_error "Файл результатів не знайдено"
    fi
fi

# ============================================
# ФІНАЛ
# ============================================

print_header "✨ ЗАВЕРШЕНО!"

echo ""
echo -e "${GREEN}═══════════════════════════════════════════════════════${NC}"
echo -e "${GREEN}  OSWorld Speedrun Agent - Pipeline Complete!${NC}"
echo -e "${GREEN}═══════════════════════════════════════════════════════${NC}"
echo ""

print_success "Всі кроки виконано успішно!"
echo ""
print_info "📁 Результати збережено в:"
echo "   - Модель: ./checkpoints/final_model.pt"
echo "   - Результати: ./results/"
echo "   - Звіти: ./results/evaluation_report.txt"
echo "   - Графіки: ./results/*.png"
echo ""
print_info "📊 Наступні кроки:"
echo "   1. Переглянути результати: cat results/evaluation_report.txt"
echo "   2. Подивитись графіки: open results/performance_analysis.png"
echo "   3. Запустити inference: python inference.py --task-id 42"
echo ""

# Show final stats if available
if [ -f "results/evaluation_report.txt" ]; then
    echo -e "${CYAN}📈 Quick Stats:${NC}"
    tail -n 10 results/evaluation_report.txt
fi

echo ""
echo -e "${PURPLE}🎉 Дякуємо що використовуєте OSWorld Speedrun Agent!${NC}"
echo ""

# Deactivate virtual environment
deactivate 2>/dev/null || true