"""OpenRouter's Batch API, on top of the chat completions adapter.

Notes from the docs (read 2026-12-24):
- ``requests`` must be the LAST key of the submit body, or it is rejected with 400.
- One model and one API shape per batch. The model is its normal slug.
- Results are unordered; match them on ``custom_id``.
- Cancel exists only for OpenAI and Google Vertex batches, and is enabled per
  organization. Other providers answer 409.
- Results are kept for 30 days, then 410.
- No chat completions example in the docs shows per-row ``usage``, but a real
  batch (2026-12-24) returned it in ``response.body.usage``.
"""

import logging
import time
from typing import Any

from snug.providers.base import BatchEntry, BatchItem, BatchProgress, BatchStatus
from snug.providers.errors import InvalidRequestError, NotSupportedError, ProviderError
from snug.providers.openai_compatible import OpenAICompatibleAdapter, _network_errors

log = logging.getLogger("snug.providers")

_STATUS = {
    "validating": BatchStatus.IN_PROGRESS,
    "in_progress": BatchStatus.IN_PROGRESS,
    "finalizing": BatchStatus.IN_PROGRESS,
    "completed": BatchStatus.COMPLETED,
    "failed": BatchStatus.FAILED,
    "expired": BatchStatus.EXPIRED,
    "cancelled": BatchStatus.CANCELLED,
}


class OpenRouterBatchAdapter(OpenAICompatibleAdapter):
    async def _call(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        headers = dict(self._config.headers)
        key = self._config.api_key()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        url = f"{(self._config.base_url or '').rstrip('/')}/batches{path}"
        with _network_errors():
            response = await self._client.request(
                method, url, headers=headers, timeout=60.0, **kwargs
            )
        self._check_status(response)
        try:
            return response.json()
        except ValueError as exc:
            # Deliberately not retryable: a submit may have been accepted, and
            # sending it again would be billed twice.
            raise ProviderError("unreadable response from provider") from exc

    async def submit_batch(self, entries: list[BatchEntry]) -> str:
        models = {entry.request.model for entry in entries}
        if len(models) != 1:
            raise InvalidRequestError("a batch needs at least one request and exactly one model")

        requests = []
        for entry in entries:
            body = self._body(entry.request, stream=False)
            del body["stream"]
            requests.append({"custom_id": entry.custom_id, "body": body})

        data = await self._call(
            "POST",
            "",
            # Key order matters: "requests" goes last.
            json={"endpoint": "/v1/chat/completions", "model": models.pop(), "requests": requests},
        )
        batch_id = data.get("id")
        if not batch_id:
            raise ProviderError("provider accepted the batch but returned no id", raw=data)
        return batch_id

    async def poll_batch(self, batch_id: str) -> BatchProgress:
        data = await self._call("GET", f"/{batch_id}")
        status = _STATUS.get(data.get("status"))
        if status is None:
            # Waiting is the safe reading of a status we do not know.
            log.warning("batch %s has unknown status %r", batch_id, data.get("status"))
            status = BatchStatus.IN_PROGRESS
        counts = data.get("request_counts") or {}
        return BatchProgress(
            status=status,
            total=counts.get("total") or 0,
            completed=counts.get("completed") or 0,
            failed=counts.get("failed") or 0,
            error=(data.get("error") or {}).get("message"),
        )

    async def fetch_batch_results(self, batch_id: str) -> list[BatchItem]:
        items: list[BatchItem] = []
        params: dict[str, Any] = {"limit": 500}
        while True:
            page = await self._call("GET", f"/{batch_id}/results", params=params)
            items += [self._item(row) for row in page.get("data") or []]
            # A short page does not mean the end; only these two fields do.
            if not (page.get("has_more") and page.get("next_cursor")):
                return items
            params["cursor"] = page["next_cursor"]

    def _item(self, row: dict[str, Any]) -> BatchItem:
        custom_id = row.get("custom_id") or ""
        response = row.get("response") or {}
        body = response.get("body") or {}
        error = row.get("error") or body.get("error")
        if error:
            return BatchItem(
                custom_id=custom_id,
                error_type=error.get("error_type") or error.get("type") or "unknown",
                error_message=str(error.get("message") or "request failed inside batch"),
            )
        try:
            choice = body["choices"][0]
            text = choice["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            return BatchItem(
                custom_id=custom_id,
                error_type="unknown",
                error_message="unreadable result row",
            )
        result = self._result(
            text,
            choice.get("finish_reason"),
            choice.get("native_finish_reason"),
            body.get("usage") or {},
            body.get("id"),
            time.monotonic(),
        )
        # A batch row has no meaningful latency.
        return BatchItem(
            custom_id=custom_id,
            result=result.model_copy(update={"mode": "batch", "latency_ms": None}),
        )

    async def cancel_batch(self, batch_id: str) -> None:
        try:
            await self._call("POST", f"/{batch_id}/cancel")
        except ProviderError as exc:
            if exc.status in (403, 409):
                raise NotSupportedError(exc.message, status=exc.status) from exc
            raise
