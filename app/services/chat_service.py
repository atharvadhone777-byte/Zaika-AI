from __future__ import annotations

from rag import chatbot


class ChatService:
    def __init__(self, vector_store, gemini_client, predictor=None, model: str | None = None):
        self._store = vector_store
        self._gemini = gemini_client
        self._predictor = predictor
        self._model = model

    def _recipe(self, recipe_id: int | None) -> dict | None:
        """Load the full recipe so the LLM can reason about the recipe being viewed."""
        if recipe_id is None or self._predictor is None:
            return None
        try:
            return self._predictor.get_recipe(recipe_id)
        except Exception:
            return None

    def ask(self, question: str, recipe_id: int | None, history: list[dict] | None = None) -> dict:
        return chatbot.generate_answer(
            question,
            self._store,
            history=history or [],
            recipe_id=recipe_id,
            recipe=self._recipe(recipe_id),
            gemini_client=self._gemini,
            model=self._model,
        )

    def substitute(self, ingredient: str, recipe_id: int | None) -> dict:
        return chatbot.suggest_substitution(
            ingredient,
            self._store,
            recipe_id=recipe_id,
            recipe=self._recipe(recipe_id),
            gemini_client=self._gemini,
            model=self._model,
        )
