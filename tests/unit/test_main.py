from llmgate.main import app


def test_asgi_app_is_exported() -> None:
    assert app.title == "LLMGate"
