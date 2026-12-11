"""Deploy refreshes the family stack: bot and redis, postgres only with its profile."""

from __future__ import annotations

from pathlib import Path


def test_deploy_updates_the_bot_image() -> None:
    text = Path(".github/workflows/deploy.yml").read_text(encoding="utf-8")
    assert "раскомментировать" not in text
    script = text.split("script: |", 1)[1]
    assert "cd /home/deploy/AI_assistants_VK_family" in script
    assert "AI_assistants_MAX" not in script
    assert "github.event.workflow_run.head_sha" in script
    assert "APP_IMAGE=" in script
    pull = script.index("docker compose")
    rewrite = script.index('sed -i "s|^APP_IMAGE=')
    assert pull < rewrite
    assert "if [ ! -f .env ]" in script
    assert "exit 1" in script
    assert " > .env" not in script
    assert "command_timeout: 20m" in text
    assert "concurrency:" in text
    assert "cancel-in-progress: false" in text
    assert "docker compose up -d" in script
    compose = Path("docker-compose.yml").read_text(encoding="utf-8")
    assert "redis:" in compose
    assert "bot:" in compose
    assert "postgres:" in compose
    assert 'profiles: ["memory", "backup"]' in compose
    ci = Path(".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "timeout-minutes:" in ci
