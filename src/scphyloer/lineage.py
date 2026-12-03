"""Validation for explicit lineage forests."""


def validate_parent_map(cell_nodes, parents):
    """Validate an explicit rooted forest, including internal unobserved nodes."""
    if not isinstance(parents, dict) or not parents:
        raise ValueError("Provide a nonempty child-to-parent JSON mapping.")
    parents = {str(k): str(v) for k, v in parents.items()}
    if set(cell_nodes) - set(parents):
        raise ValueError("The explicit parent map must contain every observed cell node.")
    # Linear forest validation; self-parented nodes are roots.
    done = set()
    for start in set(parents) | set(parents.values()):
        visiting = set()
        node = start
        while node not in done:
            if node in visiting:
                raise ValueError("The parent map contains a non-root cycle.")
            visiting.add(node)
            parent = parents.get(node, node)
            if parent == node:
                break
            node = parent
        done.update(visiting)
    return parents
