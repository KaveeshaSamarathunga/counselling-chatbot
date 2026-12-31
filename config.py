"""All settings in one place, so the report can quote them exactly."""
from pathlib import Path

ROOT = Path(__file__).parent
KB_DIR = ROOT / "kb"
INDEX_DIR = ROOT / "index"
ONTOLOGY_FILE = ROOT / "ontology.ttl"

CHAT_MODEL = "llama3.2:3b"        # use "llama3.2:1b" on a computer with little memory
EMBED_MODEL = "nomic-embed-text"
TEMPERATURE = 0.2                 # low, so answers stay close to the evidence
CONTEXT_TOKENS = 4096

CHUNK_WORDS = 80
CHUNK_OVERLAP = 15
TOP_K = 4                         # passages given to the model
CANDIDATES = 12                   # passages scored before ontology re-ranking
ONTOLOGY_BOOST = 0.10             # added when a passage matches an ontology concern
MIN_SIMILARITY = 0.55             # below this, the chatbot abstains. TUNE THIS (see README)
