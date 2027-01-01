"""Run a disposable, loopback-only Neo4j service. Never use another project's data."""
from contextlib import contextmanager
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import time

import psutil
from neo4j import GraphDatabase


@contextmanager
def isolated_neo(base, record):
    jdk = Path(os.environ["JAVA_HOME"])
    dist = Path(os.environ["NEO4J_DIST"])
    home = base / "neo"
    if home.is_symlink():
        raise ValueError("Refusing linked home")
    home.mkdir(exist_ok=True)
    for part in ("bin", "conf", "lib"):
        if not (home / part).exists():
            shutil.copytree(dist / part, home / part)
    for part in ("logs", "data", "run", "plugins", "import", "certificates"):
        (home / part).mkdir(exist_ok=True)

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    (home / "conf/neo4j.conf").write_text(f"""server.default_listen_address=127.0.0.1
server.bolt.enabled=true
server.bolt.listen_address=127.0.0.1:{port}
server.http.enabled=false
server.https.enabled=false
dbms.security.auth_enabled=true
server.memory.heap.initial_size=256m
server.memory.heap.max_size=768m
server.memory.pagecache.size=256m
dbms.usage_report.enabled=false
""")
    env = {"PATH": f"{jdk}/bin:/usr/bin:/bin", "JAVA_HOME": str(jdk), "HOME": str(base),
           "NEO4J_HOME": str(home), "NEO4J_CONF": str(home / "conf")}
    token = home / ".local-pass"
    if not token.exists():
        if (home / "data/databases").exists():
            raise RuntimeError("Local database password missing")
        # Keep a random leading '-' from being interpreted as a neo4j-admin option.
        token.write_text("mf_" + secrets.token_urlsafe(24))
        result = subprocess.run([home / "bin/neo4j-admin", "dbms", "set-initial-password",
                                 token.read_text()], cwd=home, env=env, capture_output=True)
        if result.returncode:
            raise RuntimeError("Isolated database bootstrap failed")

    uri = f"bolt://127.0.0.1:{port}"
    auth = ("neo4j", token.read_text())
    start = time.monotonic()
    with (base / "neo-console.log").open("a") as log:
        proc = subprocess.Popen([home / "bin/neo4j", "console"], cwd=home, env=env, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
        try:
            for _ in range(90):
                if proc.poll() is not None:
                    raise RuntimeError("Database startup failed")
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                        break
                except OSError:
                    time.sleep(0.5)
            else:
                raise TimeoutError("Isolated Neo4j")
            with GraphDatabase.driver(uri, auth=auth) as db:
                db.verify_connectivity()
            record("database", ready=time.monotonic()-start)
            yield uri, auth
        finally:
            if proc.poll() is None:
                group = psutil.Process(proc.pid)
                members = [group, *group.children(recursive=True)]
                record("database_end", rss=sum(p.memory_info().rss for p in members if p.is_running()),
                       seconds=time.monotonic()-start)
                os.killpg(proc.pid, 15)
                proc.wait(timeout=60)
