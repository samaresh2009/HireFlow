"""Configuration file for the HireFlow RAG system."""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from dotenv import load_dotenv

load_dotenv()


class AppConfig(BaseSettings):
    """Application configuration settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        case_sensitive=False,
        extra="ignore"
    )

    PINECONE_API_KEY: str = Field(default="")
    PINECONE_INDEX_NAME: str = Field(default="hireflow")
    PINECONE_DIMENSION: int = Field(default=3072)
    PINECONE_METRIC: str = Field(default="cosine")

    GEMINI_API_KEY: str = Field(default="")
    LLM_MODEL: str = Field(default="gemini-3.6-flash")

    MAX_TEXT_LENGTH: int = Field(default=4000)

    LOG_LEVEL: str = Field(default="INFO")


config = AppConfig()

GEMINI_API_KEY = config.GEMINI_API_KEY
LLM_MODEL = config.LLM_MODEL
MAX_TEXT_LENGTH = config.MAX_TEXT_LENGTH
LOG_LEVEL = config.LOG_LEVEL
PINECONE_API_KEY = config.PINECONE_API_KEY
PINECONE_INDEX_NAME = config.PINECONE_INDEX_NAME
PINECONE_DIMENSION = config.PINECONE_DIMENSION
PINECONE_METRIC = config.PINECONE_METRIC
