import httpx
import pytest
from pydantic import SecretStr

from app.services import commerce_gateway as gateway
from app.services.returns import CaseError, Principal


@pytest.mark.parametrize(
    "path,key,attempts", [("refunds", "one-stable-key", 2), ("agent/order", None, 1)]
)
def test_timeout_retry_requires_read_only_operation_or_bound_key(monkeypatch, path, key, attempts):
    monkeypatch.setattr(gateway.config, "commerce_url", "http://commerce.example")
    monkeypatch.setattr(gateway.config, "superbiz_jwt_secret", SecretStr("x" * 32))
    monkeypatch.setattr(gateway, "sleep", lambda seconds: None)
    keys = []

    def request(method, url, **kwargs):
        keys.append(kwargs["headers"].get("Idempotency-Key"))
        if len(keys) == 1:
            raise httpx.ReadTimeout("reply lost")
        return httpx.Response(200, json={"run_id": "draft"})

    monkeypatch.setattr(gateway.httpx, "request", request)
    actor = Principal("103018", "customer")
    if key:
        assert gateway.call(actor, "POST", path, key=key)["run_id"] == "draft"
    else:
        with pytest.raises(CaseError) as exc:
            gateway.call(actor, "POST", path)
        assert exc.value.status == 503
    assert keys == [key] * attempts
