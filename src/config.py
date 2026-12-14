"""Central, reproducible configuration for SentimentSense AI.

Every training and evaluation script imports these values so the SimpleRNN
and LSTM are compared under identical data and preprocessing conditions.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
WEB_DIR = PROJECT_ROOT / "web"

SEED = 42
SAMPLES_PER_CLASS = 1200         # 3,600 sentences in total
MAX_VOCAB_SIZE = 4000            # Keras Tokenizer num_words cap
MAX_SEQUENCE_LENGTH = 35         # Tweets are short; 40 tokens covers them well
EMBEDDING_DIM = 48
RECURRENT_UNITS = 48
DROPOUT_RATE = 0.40
BATCH_SIZE = 32
MAX_EPOCHS = 30
LEARNING_RATE = 0.0008
EARLY_STOPPING_PATIENCE = 5

# Keep the original TweetEval label mapping: 0 negative, 1 neutral, 2 positive.
LABEL_NAMES = ["negative", "neutral", "positive"]
LABEL_TO_ID = {name: idx for idx, name in enumerate(LABEL_NAMES)}
