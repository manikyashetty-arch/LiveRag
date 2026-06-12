"""
LiveRAG — Adaptive Retrieval-Augmented Generation.
A RAG that learns what to precompute from actual usage.
"""
__version__ = "0.6.0"

from .liverag import LiveRAG, QueryResult
from .query_router import QueryTier
from .learning_loop import LearningLoop, QueryRecord
from .euu import EUU, EUUStore
from .reranker import Reranker
from .query_decomposer import QueryDecomposer
from .knowledge_graph import EntityGraph
from .reasoning_memory import ReasoningMemory
from .visual_store import VisualStore
from .policy import (
    QueryProfiler, RetrievalQualityJudge, CorrectionEngine, CostEstimator,
    TrustLayer, AdaptiveExecutionController,
)

__all__ = [
    'LiveRAG', 'QueryResult', 'QueryTier',
    'LearningLoop', 'QueryRecord',
    'EUU', 'EUUStore',
    'Reranker', 'QueryDecomposer', 'EntityGraph', 'ReasoningMemory', 'VisualStore',
    'QueryProfiler', 'RetrievalQualityJudge', 'CorrectionEngine', 'CostEstimator',
    'TrustLayer', 'AdaptiveExecutionController',
]

