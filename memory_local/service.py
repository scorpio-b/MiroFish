"""Single-process, authenticated loopback service for the trusted MiroFish backend."""
from collections import Counter
from contextlib import asynccontextmanager
import secrets

from aiohttp import web

from .ontology import extraction_schema
from .batches import Batches
from .activities import Activities
from .registry import GraphRegistry


def public_graph(graph):
    return {"graph_id": graph.graph_id, "name": graph.name, "ontology": graph.ontology}


async def graph_request(registry, action, data):
    graph_id = data["graph_id"]
    if action == "create":
        graph, created = await registry.create(graph_id, data["name"])
        return dict(public_graph(graph), created=created)
    if action == "get":
        return public_graph(await registry.get(graph_id))
    if action == "delete":
        return await registry.delete(graph_id)
    if action == "ontology":
        ontology = data["ontology"]
        extraction_schema(ontology)  # Validate before the irreversible freeze.
        return public_graph(await registry.set_ontology(graph_id, ontology))
    raise web.HTTPNotFound()


@asynccontextmanager
async def serve(client, token, port=0, *, writer=None, reader=None):
    """Only the application authenticates here. Project IDs come from persisted owners."""
    if not token or len(token) < 32 or not token.isascii():
        raise ValueError("Missing or short service credential")

    # Single event loop: do not allow a delete between batch validation and scheduling.
    active = Counter()
    retiring = set()

    async def dispatch(request):
        if not secrets.compare_digest(request.headers.get("Authorization", "").encode(),
                                      f"Bearer {token}".encode()):
            raise web.HTTPUnauthorized()
        project = None
        try:
            body = await request.json()
            registry = GraphRegistry(client, body["project_id"])
            action = request.match_info["action"]
            delete = request.match_info["family"] == "graph" and action == "delete"
            if registry.project_id in retiring or (delete and active[registry.project_id]):
                raise web.HTTPConflict()
            project = registry.project_id
            active[project] += 1
            if delete:
                retiring.add(project)
                if activities and body.get("graph_id") in activities.workers:
                    raise web.HTTPConflict()
            if request.match_info["family"] == "graph" and action == "ready":
                if reader is None or batches is None:
                    raise web.HTTPServiceUnavailable()
                await client.verify_connectivity()
                result = {"ready": True}
            elif request.match_info["family"] == "graph":
                result = await graph_request(registry, action, body)
            elif request.match_info["family"] == "read":
                if reader is None:
                    raise web.HTTPServiceUnavailable()
                result = await reader.request(registry, action, body)
            elif request.match_info["family"] == "activity" and activities is not None:
                result = await activities.request(registry, action, body)
            elif batches is not None:
                result = await batches.request(registry, action, body)
            else:
                raise web.HTTPServiceUnavailable()
            return web.json_response(result)
        except web.HTTPException:
            raise
        except PermissionError:
            raise web.HTTPForbidden() from None
        except FileExistsError:
            raise web.HTTPConflict() from None
        except KeyError:
            raise web.HTTPNotFound() from None
        except (TypeError, ValueError):
            raise web.HTTPBadRequest() from None
        except Exception:
            # Neither driver errors nor provider payloads belong in response bodies.
            raise web.HTTPServiceUnavailable() from None
        finally:
            if project is not None:
                active[project] -= 1
                if not active[project]:
                    del active[project]
                retiring.discard(project)

    await GraphRegistry(client, "_schema").initialize()
    app = web.Application(client_max_size=16 * 1024 * 1024)
    batches = Batches(client, writer) if writer is not None else None
    activities = Activities(client, writer) if writer is not None else None
    app.router.add_post("/v1/{family:graph|batch|read|activity}/{action}", dispatch)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    try:
        if batches:
            await batches.start()
            await activities.start()
        await web.TCPSite(runner, "127.0.0.1", port).start()
        yield runner.addresses[0][1]
    finally:
        await runner.cleanup()
        if batches:
            await activities.close()
            await batches.close()
