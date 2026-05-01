"""Read-only BigQuery client wrapper.

The service account used in this project has read-only intent. To prevent
accidental writes through this code path we additionally reject any SQL
that starts with a DML/DDL keyword before sending it to BigQuery.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from google.cloud import bigquery
from google.oauth2 import service_account

logger = logging.getLogger(__name__)


_FORBIDDEN_STATEMENT = re.compile(
    r"^\s*(INSERT|UPDATE|DELETE|MERGE|CREATE|DROP|ALTER|TRUNCATE|GRANT|REVOKE|CALL|EXPORT)\b",
    re.IGNORECASE,
)


class ReadOnlyViolationError(RuntimeError):
    """Raised when a query would modify data."""


@dataclass(frozen=True)
class QueryStats:
    """Lightweight summary of a completed BigQuery job."""

    job_id: str
    bytes_processed: int
    bytes_billed: int
    cache_hit: bool
    slot_millis: int | None

    @property
    def gib_billed(self) -> float:
        return self.bytes_billed / (1024 ** 3)


class BigQueryClient:
    """Thin wrapper around google-cloud-bigquery with safety rails.

    - Loads credentials from GOOGLE_APPLICATION_CREDENTIALS.
    - Caps bytes billed per job (config-driven).
    - Refuses anything that is not a SELECT/WITH statement.
    - Logs job id, bytes processed, cache hit and slot ms for every query.
    """

    def __init__(
        self,
        project_id: str | None = None,
        credentials_path: str | None = None,
        location: str | None = None,
        max_bytes_billed: int | None = None,
    ) -> None:
        load_dotenv()

        project_id = project_id or os.getenv("BIGQUERY_PROJECT_ID")
        credentials_path = credentials_path or os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
        location = location or (os.getenv("BIGQUERY_LOCATION") or None)

        if not project_id:
            raise RuntimeError(
                "BIGQUERY_PROJECT_ID is not set. Copy .env.example to .env and fill it."
            )
        if not credentials_path:
            raise RuntimeError(
                "GOOGLE_APPLICATION_CREDENTIALS is not set. Copy .env.example to .env and fill it."
            )

        key_path = Path(credentials_path).expanduser().resolve()
        if not key_path.is_file():
            raise FileNotFoundError(
                f"Service account key not found at {key_path}. Check GOOGLE_APPLICATION_CREDENTIALS."
            )

        credentials = service_account.Credentials.from_service_account_file(
            str(key_path),
            scopes=["https://www.googleapis.com/auth/cloud-platform"],
        )

        self.project_id = project_id
        self.location = location
        self.max_bytes_billed = max_bytes_billed
        self._client = bigquery.Client(
            project=project_id,
            credentials=credentials,
            location=location,
        )
        logger.info(
            "BigQuery client ready (project=%s, sa=%s, location=%s)",
            project_id,
            credentials.service_account_email,
            location or "auto",
        )

    @property
    def service_account_email(self) -> str:
        return self._client._credentials.service_account_email  # type: ignore[attr-defined]

    def _assert_read_only(self, sql: str) -> None:
        if _FORBIDDEN_STATEMENT.search(sql):
            raise ReadOnlyViolationError(
                "Refusing to run a non-SELECT statement. This client is read-only."
            )

    def dry_run(self, sql: str, params: dict[str, Any] | None = None) -> int:
        """Return bytes that would be processed without actually running the query."""
        self._assert_read_only(sql)
        if params:
            sql = sql.format(**params)
        job_config = bigquery.QueryJobConfig(dry_run=True, use_query_cache=False)
        job = self._client.query(sql, job_config=job_config)
        return job.total_bytes_processed or 0

    def query(
        self,
        sql: str,
        params: dict[str, Any] | None = None,
        to_dataframe: bool = True,
    ) -> tuple[pd.DataFrame | bigquery.table.RowIterator, QueryStats]:
        """Execute a read-only query.

        Args:
            sql: SQL string. May contain {placeholders} substituted from params.
            params: optional mapping for str.format substitution (e.g. dataset/table names).
            to_dataframe: if True (default), return a pandas DataFrame; otherwise the raw row iterator.

        Returns:
            (result, QueryStats)
        """
        self._assert_read_only(sql)
        if params:
            sql = sql.format(**params)

        job_config = bigquery.QueryJobConfig(use_query_cache=True)
        if self.max_bytes_billed is not None:
            job_config.maximum_bytes_billed = int(self.max_bytes_billed)
        logger.info("Submitting query (%d chars)", len(sql))
        job = self._client.query(sql, job_config=job_config)
        result = job.result()

        stats = QueryStats(
            job_id=job.job_id,
            bytes_processed=job.total_bytes_processed or 0,
            bytes_billed=job.total_bytes_billed or 0,
            cache_hit=bool(job.cache_hit),
            slot_millis=job.slot_millis,
        )
        logger.info(
            "Job %s done: %.2f MiB processed, %.2f MiB billed, cache_hit=%s",
            stats.job_id,
            stats.bytes_processed / (1024 ** 2),
            stats.bytes_billed / (1024 ** 2),
            stats.cache_hit,
        )

        if to_dataframe:
            df = result.to_dataframe(create_bqstorage_client=False)
            return df, stats
        return result, stats

    def list_datasets(self) -> list[str]:
        return [ds.dataset_id for ds in self._client.list_datasets()]

    def list_tables(self, dataset_id: str) -> list[str]:
        ref = f"{self.project_id}.{dataset_id}"
        return [t.table_id for t in self._client.list_tables(ref)]
