from __future__ import annotations
from google import genai
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import routes_recipe, routes_chat, routes_health
from app.config.settings import settings
from app.services.chat_service import ChatService
from app.services.recipe_service import RecipeService
from app.utils.exceptions import register_exception_handlers
from app.utils.logger import setup_logging, get_logger

setup_logging()
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    from ml.inference.predictor import RecipePredictor
    from rag.vector_store import KnowledgeVectorStore
    gemini_client = genai.Client(
        api_key=settings.gemini_api_key
    )
    logger.info("Loading model artifacts from %s ...", settings.models_dir)
    predictor = RecipePredictor(models_dir=settings.models_dir)
    vector_store = KnowledgeVectorStore.load(settings.models_dir / "rag_knowledge_store.joblib")
    logger.info("LLM model: %s", settings.gemini_llm_model)
    logger.info("Loaded. Index size: %d recipes.", len(predictor.index.recipe_ids))

    app.state.predictor = predictor
    app.state.vector_store = vector_store
    app.state.recipe_service = RecipeService(predictor)
    app.state.gemini_client = gemini_client
    app.state.chat_service = ChatService(
        vector_store,
        gemini_client,
        predictor=predictor,
        model=settings.gemini_llm_model,
    )
    yield

    logger.info("Shutting down.")


app = FastAPI(
    title="AI Recipe Generator API",
    description="Ingredient-aware recipe recommendation with a RAG-backed cooking assistant.",
    version="1.0.0",
    lifespan=lifespan,
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://zaika-ai-six.vercel.app",
        "http://localhost:5173",
        "http://localhost:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


register_exception_handlers(app)

app.include_router(routes_health.router)
app.include_router(routes_recipe.router)
app.include_router(routes_chat.router)
