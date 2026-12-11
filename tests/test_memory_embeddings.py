"""Контракт эмбеддингов Polza: цена, размерность, без чужой модели."""

from __future__ import annotations

from collections.abc import Callable

import httpx
import pytest
import respx

from app.infra.circuit_breaker import CircuitState, get_breaker
from app.llm.assist_ai import AssistAIClient, AssistAIError
from app.memory.embeddings import MemoryEmbeddings

_POLZA = "https://polza.ai/api/v1/embeddings"
_PROXY = "https://api.proxyapi.ru/v1/embeddings"
_MODEL = "baai/bge-m3"


def _body(
    vectors: list[list[float]], usage: dict[str, object] | None
) -> dict[str, object]:
    data = [
        {"object": "embedding", "index": index, "embedding": vector}
        for index, vector in enumerate(vectors)
    ]
    payload: dict[str, object] = {"object": "list", "data": data, "model": _MODEL}
    if usage is not None:
        payload["usage"] = usage
    return payload


def _client(factory: Callable[..., AssistAIClient]) -> AssistAIClient:
    return factory(
        routes={
            "text": "proxyapi",
            "image": "proxyapi",
            "audio": "proxyapi",
            "video": "proxyapi",
        },
        text_fallback="proxyapi",
    )


@pytest.fixture
def _dim4(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEMORY_EMBEDDING_MODEL", _MODEL)
    monkeypatch.setenv("MEMORY_EMBEDDING_DIM", "4")
    monkeypatch.delenv("MEMORY_EMBEDDING_UPSTREAM_ONLY", raising=False)


async def test_polza_contract_reorders_by_index(
    multi_client_factory: Callable[..., AssistAIClient],
    _dim4: None,
) -> None:
    client = _client(multi_client_factory)
    swapped = {
        "data": [
            {"index": 1, "embedding": [0.0, 0.0, 0.0, 2.0]},
            {"index": 0, "embedding": [0.0, 0.0, 0.0, 1.0]},
        ],
        "usage": {"cost_rub": 30.4},
    }
    with respx.mock(assert_all_called=False) as router:
        route = router.post(_POLZA).mock(return_value=httpx.Response(200, json=swapped))
        vectors = await MemoryEmbeddings(client).embed(["первый", "второй"], user_id=7)
    assert vectors == ((0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 2.0))
    sent = route.calls[0].request
    body = sent.read().decode()
    assert '"model":"baai/bge-m3"' in body or '"model": "baai/bge-m3"' in body
    assert "dimensions" not in body
    assert "provider" not in body


@pytest.mark.parametrize("status", [400, 401, 404])
async def test_client_4xx_does_not_open_polza_breaker(
    multi_client_factory: Callable[..., AssistAIClient],
    _dim4: None,
    status: int,
) -> None:
    """Неверный model id — быстрый 4xx. Порог breaker эмбеддинги не закрывает."""
    client = _client(multi_client_factory)
    breaker = get_breaker("polza")
    attempts = breaker.failure_threshold + 1
    with respx.mock(assert_all_called=False) as router:
        route = router.post(_POLZA).mock(
            return_value=httpx.Response(
                status, json={"error": {"message": "unknown model"}}
            )
        )
        for _ in range(attempts):
            with pytest.raises(AssistAIError) as caught:
                await MemoryEmbeddings(client).embed(["текст"])
            assert caught.value.status_code == status
            assert caught.value.error_code != "CIRCUIT_OPEN"
    assert route.call_count == attempts
    assert breaker.state == CircuitState.CLOSED


async def test_wrong_dimension_is_guard_and_not_written(
    multi_client_factory: Callable[..., AssistAIClient],
    _dim4: None,
) -> None:
    client = _client(multi_client_factory)
    with respx.mock(assert_all_called=False) as router:
        router.post(_POLZA).mock(
            return_value=httpx.Response(
                200,
                json=_body([[1.0, 2.0]], {"cost_rub": 1.0}),
            )
        )
        with pytest.raises(ValueError, match="guard_embedding_dim"):
            await MemoryEmbeddings(client).embed(["текст"])
        assert router.calls.call_count == 1


async def test_upstream_pin_and_no_proxy_fallback(
    multi_client_factory: Callable[..., AssistAIClient],
    monkeypatch: pytest.MonkeyPatch,
    _dim4: None,
) -> None:
    monkeypatch.setenv("MEMORY_EMBEDDING_UPSTREAM_ONLY", "BAAI")
    client = _client(multi_client_factory)
    with respx.mock(assert_all_called=False) as router:
        polza = router.post(_POLZA).mock(return_value=httpx.Response(503))
        proxy = router.post(_PROXY).mock(
            return_value=httpx.Response(
                200,
                json=_body([[1.0, 0.0, 0.0, 0.0]], {"cost_rub": 1.0}),
            )
        )
        with pytest.raises(AssistAIError):
            await MemoryEmbeddings(client).embed(["текст"])
    assert polza.call_count == 1
    assert proxy.call_count == 0
    sent = polza.calls[0].request.read().decode()
    assert "BAAI" in sent
    assert _MODEL in sent
    assert "dimensions" not in sent


async def test_non_finite_vector_is_guard(
    multi_client_factory: Callable[..., AssistAIClient],
    _dim4: None,
) -> None:
    client = _client(multi_client_factory)
    raw = b'{"data":[{"index":0,"embedding":[1.0,0.0,0.0,NaN]}],"model":"baai/bge-m3"}'
    with respx.mock(assert_all_called=False) as router:
        router.post(_POLZA).mock(
            return_value=httpx.Response(
                200,
                content=raw,
                headers={"content-type": "application/json"},
            )
        )
        with pytest.raises(ValueError, match="guard_embedding_value"):
            await MemoryEmbeddings(client).embed(["текст"])


async def test_embed_post_keeps_client_timeout(
    multi_client_factory: Callable[..., AssistAIClient],
    _dim4: None,
) -> None:
    """Эмбеддинги не передают timeout=None в httpx — иначе чат может зависнуть."""
    client = _client(multi_client_factory)
    provider = client.get_provider("polza")
    http = client._client_for(provider)
    seen: list[object] = []
    original = http.post

    async def wrapped(url: str, **kwargs: object) -> httpx.Response:
        seen.append(kwargs.get("timeout", "CLIENT_DEFAULT"))
        return await original(url, **kwargs)

    http.post = wrapped  # type: ignore[method-assign]
    with respx.mock(assert_all_called=False) as router:
        router.post(_POLZA).mock(
            return_value=httpx.Response(
                200,
                json=_body([[1.0, 0.0, 0.0, 0.0]], {"prompt_tokens": 3}),
            )
        )
        await MemoryEmbeddings(client).embed(["текст"], user_id=1)
    assert seen == ["CLIENT_DEFAULT"]


async def test_rate_limit_retries_longer_than_image_pauses(
    multi_client_factory: Callable[..., AssistAIClient],
    monkeypatch: pytest.MonkeyPatch,
    _dim4: None,
) -> None:
    """Три 429 подряд ещё не провал: паузы 5, 10 и 20 с, затем вектор."""
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr("app.memory.embeddings.retry.sleep", fake_sleep)
    client = _client(multi_client_factory)
    answers = [
        httpx.Response(429, json={"error": {"message": "rate"}}),
        httpx.Response(429, json={"error": {"message": "rate"}}),
        httpx.Response(429, json={"error": {"message": "rate"}}),
        httpx.Response(200, json=_body([[1.0, 0.0, 0.0, 0.0]], {"cost_rub": 1.0})),
    ]

    def next_response(_request: httpx.Request) -> httpx.Response:
        return answers.pop(0)

    with respx.mock(assert_all_called=False) as router:
        route = router.post(_POLZA).mock(side_effect=next_response)
        vectors = await MemoryEmbeddings(client).embed(["текст"])
    assert vectors == ((1.0, 0.0, 0.0, 0.0),)
    assert route.call_count == 4
    assert sleeps == [5.0, 10.0, 20.0]
