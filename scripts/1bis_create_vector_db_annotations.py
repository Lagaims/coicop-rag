import os
import logging
import yaml
import duckdb
from langfuse.openai import OpenAI
from qdrant_client import QdrantClient

# --------------------------------------------------------------------
# Config
# --------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('vectorDB.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

with open("config/config.yaml", "r") as f:
    config = yaml.safe_load(f)

# --------------------------------------------------------------------
# Set clients
# --------------------------------------------------------------------

con = duckdb.connect(database=":memory:")

client_gen = OpenAI(
    base_url=os.environ["VLLM_EMBEDDING_URL"],
    api_key=os.environ["VLLM_EMBEDDING_API_KEY"]
)

model_name = client_gen.models.list().data[0].id
logger.info(f"Embedding model used : {model_name}")


# Qdrant config
client_qdrant = QdrantClient(
    url=os.environ["QDRANT_URL"],
    api_key=os.environ["QDRANT_API_KEY"],
    port=os.environ["QDRANT_API_PORT"]
)
