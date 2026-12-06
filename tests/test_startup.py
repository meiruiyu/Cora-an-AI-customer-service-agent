from scripts.smoke_api import wait_for_health


def test_container_readiness_retries_initial_connection_reset(monkeypatch):
    calls = []
    def request(path):
        calls.append(path)
        if len(calls) == 1:
            raise ConnectionResetError("container port open before server ready")
        return {"status": "ok"}
    monkeypatch.setattr("scripts.smoke_api.time.sleep", lambda _: None)
    assert wait_for_health(request, 10) == {"status": "ok"}
    assert calls == ["/health", "/health"]
