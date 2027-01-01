"""Translate normalized MiroFish ontology JSON into Graphiti add_episode options."""
from graphiti_core.edges import EntityEdge
from graphiti_core.nodes import EntityNode
from graphiti_core.utils.ontology_utils.entity_types_utils import validate_entity_types
from pydantic import BaseModel, Field, create_model


def _name(spec):
    name = spec.get("name") if isinstance(spec, dict) else None
    if not isinstance(name, str) or not name.isidentifier() or name.startswith("_"):
        raise ValueError(f"Invalid ontology identifier: {name!r}")
    return name


def _types(definitions, native):
    types = {}
    reserved = set(native.model_fields) | {"graph_id"}
    for definition in definitions:
        name = _name(definition)
        if name in types or (native is EntityNode and name == "Entity"):
            raise ValueError(f"Duplicate or reserved type: {name}")
        fields = {}
        for attr in definition.get("attributes", []):
            field = _name(attr)
            if attr.get("type", "text") not in ("text", "string"):
                raise ValueError(f"Unsupported attribute type: {name}.{field}")
            # Match the original builder's convention without hiding Graphiti fields.
            if field.lower() in reserved or hasattr(BaseModel, field):
                field = "entity_" + field
            if field in fields:
                raise ValueError(f"Conflicting attribute: {name}.{field}")
            fields[field] = (str | None, Field(default=None, description=attr.get("description") or field))
        types[name] = create_model(name, __doc__=definition.get("description") or name, **fields)
    return types


def extraction_schema(ontology):
    """Build the extraction schema, not a claim that every extracted edge conforms."""
    if not isinstance(ontology, dict):
        raise ValueError("No frozen ontology")
    entities = _types(ontology.get("entity_types", []), EntityNode)
    definitions = ontology.get("edge_types", [])
    edges = _types(definitions, EntityEdge)
    if not entities and not edges:
        raise ValueError("Empty ontology")
    validate_entity_types(entities)
    allowed = set(entities) | {"Entity"}
    directions = {}
    for edge in definitions:
        if not edge.get("source_targets"):
            raise ValueError(f"Relationship has no endpoint pair: {edge['name']}")
        for pair in edge["source_targets"]:
            key = pair["source"], pair["target"]
            if not allowed.issuperset(key):
                raise ValueError(f"Unknown endpoint for {edge['name']}: {key}")
            names = directions.setdefault(key, [])
            if edge["name"] not in names:
                names.append(edge["name"])
    return {"entity_types": entities, "edge_types": edges, "edge_type_map": directions}
