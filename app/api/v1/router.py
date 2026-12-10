from fastapi import APIRouter

from app.api.v1 import documents, entities, graph, health

api_router = APIRouter()
api_router.include_router(documents.router)
api_router.include_router(entities.router)
api_router.include_router(graph.router)
api_router.include_router(health.router)
