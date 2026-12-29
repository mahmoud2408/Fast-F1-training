# Enable the local FastF1 cache and load session data into memory.
import fastf1
import os


def load_session(year, gp, session_type, cache_dir=None):
    if cache_dir is None:
        # Resolve the cache path from this module's location.
        base_dir = os.path.dirname(os.path.abspath(__file__))
        cache_dir = os.path.join(base_dir, "..", "cache")

    if not os.path.exists(cache_dir):
        os.makedirs(cache_dir)

    fastf1.Cache.enable_cache(cache_dir)

    session = fastf1.get_session(year, gp, session_type)
    session.load()

    return session
