from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
DATA_SPLITS_DIR = ROOT_DIR / "data" / "splits"
MODELS_DIR = ROOT_DIR / "models" / "v1"
DOCS_DIR = ROOT_DIR / "docs"

RAW_RECIPES_PATH = DATA_RAW_DIR / "RAW_recipes.csv"
RAW_INTERACTIONS_PATH = DATA_RAW_DIR / "RAW_interactions.csv"
CLEANED_RECIPES_PATH = DATA_PROCESSED_DIR / "recipes_clean.parquet"

TRAIN_SPLIT_PATH = DATA_SPLITS_DIR / "train.parquet"
VAL_SPLIT_PATH = DATA_SPLITS_DIR / "val.parquet"
TEST_SPLIT_PATH = DATA_SPLITS_DIR / "test.parquet"

VOCAB_PATH = MODELS_DIR / "ingredient_vocab.json"

RANDOM_SEED = 42

@dataclass(frozen=True)
class PreprocessingConfig:
    stopword_ingredients: tuple[str, ...] = (
        "salt", "water", "pepper", "black pepper", "ground black pepper",
    )

    min_ingredient_frequency: int = 5

    min_steps: int = 2

    # Recipes with an implausible cook time are dropped rather than clipped,
    # because clipping would silently fabricate a plausible-looking but
    # false value; dropping is the honest choice for data we can't trust.
    min_minutes: int = 1
    max_minutes: int = 24 * 60  # 1 day - anything longer is almost always a data error


@dataclass(frozen=True)
class SplitConfig:
    train_frac: float = 0.8
    val_frac: float = 0.1
    test_frac: float = 0.1


@dataclass(frozen=True)
class ModelConfig:
    embedding_dim: int = 128
    vocab_size: int = 8000          # set dynamically from the real vocab at train time
    max_ingredients_per_recipe: int = 20
    dense_hidden_units: tuple[int, ...] = (256, 128)
    dropout_rate: float = 0.2


@dataclass(frozen=True)
class TrainingConfig:
    batch_size: int = 256
    epochs: int = 50
    learning_rate: float = 1e-3
    early_stopping_patience: int = 5
    reduce_lr_patience: int = 3
    reduce_lr_factor: float = 0.5
    triplet_margin: float = 0.3     # margin for the contrastive/triplet loss, see ml/training/train.py


PREPROCESSING = PreprocessingConfig()
SPLIT = SplitConfig()
MODEL = ModelConfig()
TRAINING = TrainingConfig()
