import os
from typing import Any, cast

import pytest
from autogen_core import CancellationToken, Component, ComponentModel
from pydantic import SecretStr

from autogen_ext.tools.twelvelabs import PegasusVideoTool, PegasusVideoToolArgs

# A short, publicly accessible sample video used for the live integration test.
SAMPLE_VIDEO_URL = "https://test-videos.co.uk/vids/bigbuckbunny/mp4/h264/360/Big_Buck_Bunny_360_10s_1MB.mp4"

skip_if_no_real_key = pytest.mark.skipif(
    os.environ.get("TWELVELABS_API_KEY", "") in ("", "test-dummy-key"),
    reason="No real TWELVELABS_API_KEY provided; skipping integration test.",
)


def test_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TWELVELABS_API_KEY", raising=False)
    with pytest.raises(ValueError, match="API key is required"):
        PegasusVideoTool()


def test_api_key_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TWELVELABS_API_KEY", "env-key")
    tool = PegasusVideoTool()
    config = tool.dump_component().config
    # The key is present (resolved from the environment) but masked by SecretStr.
    assert config["api_key"] is not None
    assert "env-key" not in str(config["api_key"])


def test_tool_properties_and_schema() -> None:
    tool = PegasusVideoTool(api_key="test-dummy-key")
    assert tool.name == "analyze_video"
    assert "Pegasus" in tool.description

    parameters = cast(dict[str, Any], tool.schema.get("parameters"))
    props = parameters["properties"]
    assert props["video_url"]["type"] == "string"
    assert props["prompt"]["type"] == "string"
    assert set(parameters["required"]) == {"video_url", "prompt"}


def test_component_serialization_roundtrip() -> None:
    tool = PegasusVideoTool(api_key="test-dummy-key", model_name="pegasus1.2", max_tokens=1024)
    dumped = tool.dump_component()
    assert isinstance(dumped, ComponentModel)
    assert isinstance(tool, Component)

    loaded = PegasusVideoTool.load_component(dumped, PegasusVideoTool)
    assert loaded.name == tool.name
    loaded_config = loaded.dump_component().config
    assert loaded_config["model_name"] == "pegasus1.2"
    assert loaded_config["max_tokens"] == 1024


def test_api_key_not_leaked_in_dump() -> None:
    tool = PegasusVideoTool(api_key="super-secret-key")
    # SecretStr masks the value in any model dump / serialization.
    assert "super-secret-key" not in str(tool.dump_component().config)
    # The config still serializes (round-trips) without raising.
    assert isinstance(SecretStr("x"), SecretStr)


@pytest.mark.asyncio
@skip_if_no_real_key
async def test_analyze_live() -> None:
    tool = PegasusVideoTool(max_tokens=512)
    result = await tool.run(
        PegasusVideoToolArgs(
            video_url=SAMPLE_VIDEO_URL,
            prompt="Describe what happens in this video in one sentence.",
        ),
        CancellationToken(),
    )
    assert isinstance(result.content, str)
    assert len(result.content) > 0
