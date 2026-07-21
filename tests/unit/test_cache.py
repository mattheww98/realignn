from realignn.data.cache import GraphCache, cache_key
from realignn.data.transforms import GraphBuilder
from realignn.models.config import GraphConfig


def test_graph_cache_round_trip_and_config_invalidation(tmp_path, silicon):
    config = GraphConfig(strategy="fixed", cutoff=3, max_neighbors=6)
    graph = GraphBuilder(config)(silicon)
    cache = GraphCache(tmp_path)
    key = cache_key(silicon, config)
    cache.save(key, graph)
    restored = cache.load(key)
    assert restored is not None
    assert restored.to_dict().keys() == graph.to_dict().keys()
    changed = config.model_copy(update={"max_neighbors": 7})
    assert cache_key(silicon, changed) != key
