"""Free the memory of models that are not needed right now."""

from checks.llm_server import release_gpu


def free_models(*loaders) -> None:
    """Forget the models of these @st.cache_resource functions and give their GPU memory back.

    Example: free_models(load_detector, load_voice_detector). The next call of a loader loads its model again.
    Do not keep a model in a variable, or its memory stays in use."""
    for loader in loaders:
        loader.clear()
    release_gpu()
