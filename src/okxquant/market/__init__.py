"""Market data ingestion, validation, atomic Parquet publishing, and deterministic fixtures."""

from okxquant.market.manifest import (
    CandleConflictError,
    DataQualityReport,
    DatasetFileEntry,
    DatasetManifest,
    GapRange,
    validate_and_deduplicate_candles,
)
from okxquant.market.okx_client import (
    OkxApiError,
    OkxPublicRestClient,
    PaginationCursorError,
)
from okxquant.market.storage import DatasetTamperError, ParquetDatasetStore
from okxquant.market.synthetic import default_btc_usdt_spec, generate_synthetic_candles

__all__ = [
    "CandleConflictError",
    "DataQualityReport",
    "DatasetFileEntry",
    "DatasetManifest",
    "DatasetTamperError",
    "GapRange",
    "OkxApiError",
    "OkxPublicRestClient",
    "PaginationCursorError",
    "ParquetDatasetStore",
    "default_btc_usdt_spec",
    "generate_synthetic_candles",
    "validate_and_deduplicate_candles",
]
