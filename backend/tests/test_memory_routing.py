import httpx
import pytest

from app.config import Config
from app.models.project import Project, ProjectManager
from app.utils.memory_backend import local_for_graph


@pytest.fixture
def local(monkeypatch, tmp_path):
    monkeypatch.setattr(ProjectManager, "PROJECTS_DIR", str(tmp_path))
    monkeypatch.setattr(Config, "MEMORY_BACKEND", "local")
    monkeypatch.setattr(Config, "MEMORY_PORT", "7391")
    monkeypatch.setattr(Config, "MEMORY_TOKEN", "t" * 32)
    monkeypatch.setattr(Config, "LLM_API_KEY", "test")
    monkeypatch.setattr(Config, "ZEP_API_KEY", None)
    monkeypatch.delenv("ZEP_API_URL", raising=False)
    p = ProjectManager.create_project()
    p.graph_id = "mirofish_local_123"
    ProjectManager.save_project(p)
    return p


def test_old_project_and_switch(local, monkeypatch):
    assert not Config.validate()
    old = local.to_dict()
    del old["memory_backend"]
    assert Project.from_dict(old).memory_backend == "zep"
    monkeypatch.setattr(Config, "MEMORY_BACKEND", "zep")
    assert local_for_graph(local.graph_id).project_id == local.project_id
    with pytest.raises(ValueError):
        local_for_graph("mirofish_local_orphan")
    local.memory_backend = "zep"
    with pytest.raises(ValueError):
        ProjectManager.save_project(local)


def test_conflicting_owners(local):
    another = ProjectManager.create_project()
    another.graph_id = local.graph_id
    ProjectManager.save_project(another)
    with pytest.raises(ValueError):
        local_for_graph(local.graph_id)


def test_no_cloud_fallback(local, monkeypatch):
    monkeypatch.setattr(Config, "ZEP_API_KEY", "unused")
    calls = []

    def offline(url, **kwargs):
        calls.append(url)
        assert kwargs["json"]["project_id"] == local.project_id
        assert not kwargs["trust_env"] and not kwargs["follow_redirects"]
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(httpx, "post", offline)
    with pytest.raises(httpx.ConnectError):
        local_for_graph(local.graph_id).graph.get(local.graph_id)
    assert calls == ["http://127.0.0.1:7391/v1/graph/get"]


@pytest.mark.parametrize("field,bad", [("MEMORY_PORT", "0"), ("MEMORY_TOKEN", "short"),
                                       ("MEMORY_BACKEND", "other")])
def test_local_config(local, monkeypatch, field, bad):
    monkeypatch.setattr(Config, field, bad)
    assert Config.validate()
