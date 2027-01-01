"""Resolve a local client from server-side ownership, never a user-provided URL."""
from ..config import Config
from ..models.project import ProjectManager
from .local_memory import LocalMemoryClient


def local_for_project(project):
    backend = getattr(project, "memory_backend", "zep")
    if backend == "zep":
        return None
    if backend != "local":
        raise ValueError("Unknown memory backend")
    return LocalMemoryClient(project.project_id, *Config.local_connection())


def local_for_graph(graph_id, *, require_complete=False):
    if not graph_id:
        return None
    owners = ProjectManager.find_projects_by_graph_id(graph_id, require_complete=require_complete)
    if not owners:
        if Config.MEMORY_BACKEND == "local" or graph_id.startswith("mirofish_local_"):
            raise ValueError("图谱缺少项目归属")
        return None
    if any(getattr(p, "memory_backend", "zep") != "zep" for p in owners) and len(owners) != 1:
        raise ValueError("图谱归属冲突")
    client = local_for_project(owners[0])
    if client is None and graph_id.startswith("mirofish_local_"):
        raise ValueError("本地图谱与项目记忆后端不匹配")
    return client
