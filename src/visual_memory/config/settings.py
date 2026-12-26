from dataclasses import dataclass, field
import os
from typing import Optional


@dataclass
class Settings:
    grounding_dino_model: str = "IDEA-Research/grounding-dino-base"
    box_threshold: float = 0.3
    text_threshold: float = 0.25

    yoloe_confidence: float = 0.35
    yoloe_iou: float = 0.45

    image_embedder_model: str = "facebook/dinov3-vitl16-pretrain-lvd1689m"

    embedder_model: str = "openai/clip-vit-base-patch32"

    similarity_threshold: float = 0.27
    similarity_threshold_baseline: Optional[float] = None
    similarity_threshold_personalized: Optional[float] = None
    similarity_threshold_document: Optional[float] = None
    scan_similarity_margin: float = 0.0
    scan_similarity_margin_document: Optional[float] = 0.0
    dedup_iou_threshold: float = 0.5

    narration_high_confidence: float = 0.6

    detection_quality_low_max: float = 0.40
    detection_quality_high_min: float = 0.65

    blur_sharpness_threshold: float = 120.0

    detection_second_pass_enabled: bool = True

    darkness_threshold: float = 30.0

    ocr_text_likelihood_threshold: float = 0.30
    ocr_text_likelihood_rescue_threshold: float = 0.10
    ocr_text_likelihood_rescue_min_luminance: float = 40.0
    ocr_text_likelihood_rescue_min_blur_score: float = 130.0

    ocr_backend: str = "http"
    ocr_languages: list = field(default_factory=lambda: ["en"])
    ocr_min_confidence: float = 0.3
    ocr_service_url: str = field(default_factory=lambda: os.environ.get("OCR_SERVICE_URL", "http://127.0.0.1:8001/ocr"))
    ocr_health_url: str = field(default_factory=lambda: os.environ.get("OCR_HEALTH_URL", ""))
    ocr_timeout_seconds: float = field(default_factory=lambda: float(os.environ.get("OCR_TIMEOUT_SECONDS", "3.5")))
    ocr_text_likelihood_upper_threshold: float = 0.85

    text_similarity_threshold: float = 0.4
    combined_text_weight: float = 1.10
    combined_text_weight_high_confidence_boost: float = 0.10

    enable_depth: bool = field(default_factory=lambda: os.environ.get("ENABLE_DEPTH", "1") != "0")
    enable_ocr:   bool = field(default_factory=lambda: os.environ.get("ENABLE_OCR",   "1") != "0")
    enable_dedup: bool = field(default_factory=lambda: os.environ.get("ENABLE_DEDUP", "1") != "0")

    projection_head_path: str = "models/projection_head.pt"
    projection_head_dim: int = 1536

    save_vram: bool = field(default_factory=lambda: os.environ.get("SAVE_VRAM", "0") != "0")

    enable_learning: bool = field(default_factory=lambda: os.environ.get("ENABLE_LEARNING", "1") != "0")
    min_feedback_for_training: int = 10
    projection_head_weight: float = 1.0
    projection_head_ramp_at: int = 50
    projection_head_ramp_power: float = 1.0
    projection_head_epochs: int = 20
    triplet_margin: float = 0.2
    triplet_positive_weight: float = 1.0
    triplet_negative_weight: float = 1.0
    triplet_hard_negative_boost: float = 0.0

    llm_query_fallback_enabled: bool = True
    llm_ocr_qa_enabled: bool = field(default_factory=lambda: os.environ.get("LLM_OCR_QA_ENABLED", "1") != "0")
    llm_agent_enabled: bool = field(default_factory=lambda: os.environ.get("LLM_AGENT_ENABLED", "0") != "0")
    llm_agent_max_steps: int = field(default_factory=lambda: int(os.environ.get("LLM_AGENT_MAX_STEPS", "3")))
    llm_agent_timeout_seconds: float = field(default_factory=lambda: float(os.environ.get("LLM_AGENT_TIMEOUT_SECONDS", "3.0")))
    ollama_max_retries: int = 2
    ollama_detection_retries: int = 2
    ollama_timeout_seconds: float = field(default_factory=lambda: float(os.environ.get("OLLAMA_TIMEOUT_SECONDS", "5.0")))
    ollama_model_balanced: str = field(default_factory=lambda: os.environ.get("OLLAMA_MODEL_BALANCED", "llama3.2:1b"))
    ollama_model_accurate: str = field(default_factory=lambda: os.environ.get("OLLAMA_MODEL_ACCURATE", "llama3.1:8b"))
    ollama_agent_model: str = field(default_factory=lambda: os.environ.get("OLLAMA_AGENT_MODEL", ""))

    def get_ollama_model(self, mode: str = "balanced") -> str | None:
        if mode == "fast":
            return None
        if mode == "accurate":
            return self.ollama_model_accurate
        return self.ollama_model_balanced

    def get_ollama_agent_model(self) -> str | None:
        if self.ollama_agent_model:
            return self.ollama_agent_model
        return self.get_ollama_model("accurate")

    def get_similarity_threshold_baseline(self) -> float:
        if self.similarity_threshold_baseline is not None:
            return float(self.similarity_threshold_baseline)
        return float(self.similarity_threshold)

    def get_similarity_threshold_personalized(self) -> float:
        if self.similarity_threshold_personalized is not None:
            return float(self.similarity_threshold_personalized)
        return self.get_similarity_threshold_baseline()

    def get_similarity_threshold_document(self) -> float:
        if self.similarity_threshold_document is not None:
            return float(self.similarity_threshold_document)
        return self.get_similarity_threshold_baseline()

    def get_scan_similarity_margin(self) -> float:
        return float(self.scan_similarity_margin)

    def get_scan_similarity_margin_document(self) -> float:
        if self.scan_similarity_margin_document is not None:
            return float(self.scan_similarity_margin_document)
        return self.get_scan_similarity_margin()

    whisper_model: str = "openai/whisper-large-v3-turbo"
    whisper_sample_rate: int = 16000
    whisper_language: str = "en"
    whisper_context_enabled: bool = True
    whisper_keep_warm: bool = field(default_factory=lambda: os.environ.get("WHISPER_KEEP_WARM", "0") != "0")
    whisper_context_max_labels: int = 64
    whisper_context_max_rooms: int = 24
    whisper_context_max_chars: int = 512

    db_path: str = "data/memory.db"
    remember_max_prototypes_per_label: int = 3
    score_aggregation_mode: str = "max"
    centroid_db_mode: bool = False
    scan_cache_ttl_seconds: int = field(default_factory=lambda: int(os.environ.get("SCAN_CACHE_TTL_SECONDS", "600")))

    api_host: str = field(default_factory=lambda: os.environ.get("API_HOST", "127.0.0.1"))
    api_port: int = field(default_factory=lambda: int(os.environ.get("API_PORT", "5000")))
