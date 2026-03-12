import os
import logging
import yaml
import duckdb
import uuid

from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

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

# Embedding model config with Langfuse monitoring
client_gen = OpenAI(
    base_url=os.environ["OLLAMA_URL"],
    api_key=os.environ["OLLAMA_API_KEY"]
)

# Qdrant config
client_qdrant = QdrantClient(
    url=os.environ["QDRANT_URL"],
    api_key=os.environ["QDRANT_API_KEY"],
    port=os.environ["QDRANT_API_PORT"]
)

# --------------------------------------------------------------------
# DATA IMPORT
# --------------------------------------------------------------------

logger.info("Starting data import process")

annotations = duckdb.sql(f"""
    SELECT *
    FROM read_parquet('{config["annotations"]["s3_path"]}');
    """).to_df()

annotations["origine"] = annotations[["bdf_2017", 'copain', 'manual_from_app', "receipts_from_app", "suggester"]].idxmax(axis=1)

annotations = annotations[["product", "code", "coicop", "shop", "shop_type_name", "budget", "origine"]]

annotations_dict = annotations.iloc[1:10, ].to_dict(orient="records")

logger.info(f"Loaded {len(annotations_dict)} annotations from parquet file")

documents = []
for annotation in annotations_dict:
    documents.append({
                        "id": str(uuid.uuid4()),
                        "text": annotation["product"],
                        "metadata": {
                            "code": annotation["code"],
                            "label_fr": annotation["coicop"],
                            "origine": annotation["origine"],
                            "budget": annotation["budget"],
                            "shop_type_name": annotation["shop_type_name"],
                            "strategy": "all_info",
                        }
                    })

# --------------------------------------------------------------------
# CREATE QDRANT COLLECTION
# --------------------------------------------------------------------

client_qdrant.recreate_collection(
    collection_name=config["qdrant"]["annotations"]["collection_name"],
    vectors_config=VectorParams(
        size=config["embedding"]["model_len"],
        distance=Distance.COSINE
    )
)

logger.info(f"Recreated Qdrant collection: {config['qdrant']["annotations"]['collection_name']}")

# --------------------------------------------------------------------
# GENERATE EMBEDDINGS
# --------------------------------------------------------------------

embeddings = []
for i, document in enumerate(documents):
    try:
        response = client_gen.embeddings.create(
            model=config["embedding"]["model_name"],
            input=document["text"]
        )
        embeddings.append(response.data[0].embedding)
        if (i + 1) % 10 == 0:
            logger.info(f"Processed {i + 1}/{len(documents)} embeddings")
    except Exception as e:
        logger.error(f"Failed to generate embedding for document {i}: {str(e)}")
        continue

logger.info(f"Generated {len(embeddings)} embeddings")

# --------------------------------------------------------------------
# Create points for qdrant
# --------------------------------------------------------------------

points = []
for i, (document, embedding) in enumerate(zip(documents, embeddings)):
    points.append(
        PointStruct(
            id=document["id"],
            vector=embedding,
            payload={
                "text": document["text"],
                **document["metadata"]
            }
        )
    )

logger.info(f"Prepared {len(points)} points for upload")

# --------------------------------------------------------------------
# Upload on qdrant
# --------------------------------------------------------------------

upload_batch_size = config["qdrant"]["annotations"]["upload_batch_size"]

logger.info(f"Starting upload using batches of size {upload_batch_size}")

for i in range(0, len(points), upload_batch_size):
    batch = points[i:i + upload_batch_size]
    try:
        client_qdrant.upsert(
            collection_name=config["qdrant"]["annotations"]["collection_name"],
            points=batch
        )
        logger.info(f"Uploaded batch {i//upload_batch_size + 1}/{(len(points)-1)//upload_batch_size + 1}")
    except Exception as e:
        logger.error(f"Failed to upload batch {i//upload_batch_size + 1}: {str(e)}")
        continue

logger.info("✓ Upload completed successfully")
