"""
Workaround for a known google-genai SDK limitation: passing a Pydantic
model with NESTED BaseModel fields directly as response_schema fails,
because the SDK's schema validator doesn't support JSON Schema's $ref/$defs
pointers (only flat, fully-inlined schemas). This is a longstanding,
documented issue -- see github.com/googleapis/python-genai/issues/60.

Any top-level model is fine on its own (QueryUnderstanding has no nested
models, for example). This utility is only needed for models like
ComparisonReport that nest other BaseModels (ComparisonReport -> ProgramProfile
-> SourceRef, etc.) -- pydantic represents that nesting via $defs/$ref by
default, and we resolve it away before handing the schema to Gemini.
"""
import json


def resolve_schema_refs(model_cls) -> dict:
    """
    Returns model_cls.model_json_schema() with every $ref inlined, $defs
    removed, and every "title" key stripped, so the result is safe to pass
    as response_schema even on an SDK build that's strict about both:
      - $ref/$defs unsupported (see module docstring)
      - "title" unsupported -- the installed SDK raises
        ValueError('title parameter is not supported in Google AI.')
        for ANY property carrying a title, which Pydantic adds to every
        field by default (e.g. {"title": "Url", "type": "string"}).
    """
    schema = model_cls.model_json_schema()
    if "$defs" not in schema:
        defs = {}
    else:
        defs = schema.pop("$defs")

    def _resolve(node):
        if not isinstance(node, dict):
            return
        if "$ref" in node:
            ref_name = node.pop("$ref").split("/")[-1]
            node.update(json.loads(json.dumps(defs[ref_name])))  # deep copy
            _resolve(node)  # the inlined definition may itself reference another $def
        node.pop("title", None)
        if "properties" in node:
            for prop in node["properties"].values():
                _resolve(prop)
        if "items" in node:
            _resolve(node["items"])
        for key in ("anyOf", "allOf", "oneOf"):
            if key in node:
                for item in node[key]:
                    _resolve(item)

    _resolve(schema)
    return schema