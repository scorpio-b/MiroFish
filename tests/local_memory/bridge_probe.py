"""Run with the graph interpreter; exercise the unmodified batch protocol in the app interpreter."""
import asyncio
import os
from pathlib import Path
import secrets
import sys
from tempfile import TemporaryDirectory
import unittest


def application():
    import json
    from app.api.graph import _builder
    from app.models.project import ProjectManager
    from app.services.zep_graph_memory_updater import AgentActivity, ZepGraphMemoryUpdater
    from app.utils.memory_backend import local_for_project

    ProjectManager.PROJECTS_DIR = os.environ["PROBE_PROJECTS"]
    project = ProjectManager.create_project()
    assert project.memory_backend == "local"
    builder = _builder(local_for_project(project))
    project.graph_id = builder.create_graph("测试")
    ProjectManager.save_project(project)
    builder.set_ontology(project.graph_id, json.load(sys.stdin))
    receipt = builder.add_text_batches(project.graph_id, ["甲", "乙"])
    assert len(builder._wait_for_batch(receipt, timeout=40)) == 2
    updater = ZepGraphMemoryUpdater(project.graph_id, simulation_id="sim")
    updater.SEND_INTERVAL = 0
    updater.start()
    for platform in ("twitter", "reddit"):
        updater.add_activity(AgentActivity(
            platform=platform, agent_id=1, agent_name="甲", action_type="CREATE_POST",
            action_args={"content": "交接"}, round_num=1, timestamp="2026-07-22T12:00:00+08:00"))
    updater.stop()
    stats = updater.get_stats()
    assert stats["items_sent"] == 2 and stats["failed_count"] == stats["pending_episode_count"] == 0
    builder.delete_graph(project.graph_id)


class Bridge(unittest.TestCase):
    def test_application_to_service(self):
        from registry_probe import isolated_neo, record
        with TemporaryDirectory(dir=Path.cwd()) as directory:
            with isolated_neo(Path(directory), record) as (uri, auth):
                asyncio.run(self.exercise(uri, auth, directory))

    async def exercise(self, uri, auth, directory):
        import json
        from neo4j import AsyncGraphDatabase
        from batch_probe import Writer
        from registry_probe import ONTOLOGY, serve

        writer = Writer()
        token = secrets.token_urlsafe()
        async with AsyncGraphDatabase.driver(uri, auth=auth) as db:
            async with serve(db, token, writer=writer) as port:
                env = dict(os.environ, MEMORY_BACKEND="local", MIROFISH_MEMORY_PORT=str(port),
                           MIROFISH_MEMORY_TOKEN=token, LLM_API_KEY="fixture", ZEP_API_KEY="",
                           PROBE_PROJECTS=str(Path(directory) / "projects"),
                           PYTHONPATH=str(Path.cwd() / "backend"), PYTHON_DOTENV_DISABLED="1")
                child = await asyncio.create_subprocess_exec(
                    env["APP_PYTHON"], __file__, "app", env=env, stdin=asyncio.subprocess.PIPE)
                try:
                    await asyncio.wait_for(child.communicate(json.dumps(ONTOLOGY).encode()), 75)
                finally:
                    if child.returncode is None:
                        child.kill()
                        await child.wait()
                self.assertEqual(child.returncode, 0)
                self.assertEqual(writer.calls[:2], ["甲", "乙"])
                self.assertEqual(len(writer.verified), 4)


if __name__ == "__main__" and sys.argv[1:] == ["app"]:
    application()
