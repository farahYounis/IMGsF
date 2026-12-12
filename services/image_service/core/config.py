from pathlib import Path
from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict

# SAVI project root: services/image_service/core/config.py -> parents[3]
PROJECT_ROOT = Path(__file__).resolve().parents[3]
SERVICE_ROOT = PROJECT_ROOT / "services" / "image_service"


class EmbeddingModelConfig(BaseModel):
    """One embedding model + its Qdrant collection, per product domain."""
    model_name: str          # open_clip model name or "hf-hub:..." id
    pretrained: str = ""     # open_clip pretrained tag ("" for hf-hub models)
    dim: int
    collection: str


class Settings(BaseSettings):

    # Domain -> embedding model. Add a new domain here, then run the indexer.
    EMBEDDING_MODELS: dict[str, EmbeddingModelConfig] = {
        "fashion": EmbeddingModelConfig(
            model_name="hf-hub:Marqo/marqo-fashionSigLIP",
            dim=768,
            collection="savi_fashion_fsiglip_v1",
        )
      
    }
    DEFAULT_DOMAIN: str = "fashion"

    # YOLO (fashion detector, inference only)
    YOLO_WEIGHTS_PATH: Path = SERVICE_ROOT / "models" / "last.pt"

    YOLO_CONF_THRESHOLD: float = 0.30
    YOLO_IMG_SIZE: int = 640

    # Qdrant (native qdrant.exe server)
    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_TIMEOUT: int = 30

    # Image validation
    MAX_UPLOAD_MB: int = 10
    MIN_IMAGE_SIDE: int = 128
    ALLOWED_FORMATS: set[str] = {"JPEG", "PNG", "WEBP"}

    # Image quality
    BLUR_THRESHOLD: float = 20.0

    # Search
    MAX_CROPS: int = 10
    TOP_K_DEFAULT: int = 10

    # Indexing
    INDEX_BATCH_SIZE: int = 32
    DOWNLOAD_TIMEOUT: int = 10

    # Execution
# Execution
    DEVICE: str = "cuda"

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    def embedding_for(self, domain: str | None = None) -> EmbeddingModelConfig:
        domain = domain or self.DEFAULT_DOMAIN
        if domain not in self.EMBEDDING_MODELS:
            raise ValueError(f"No embedding model configured for domain '{domain}'")
        return self.EMBEDDING_MODELS[domain]


settings = Settings()