"""The demo always uses the pipeline's local extractive answer path."""


class ProviderError(Exception):
    pass


class LocalOnly:
    enabled = False
    key = ""
    name = "local"
    model = "local-fallback"

    def complete(self, *args, **kwargs):
        raise ProviderError("disabled")


def provider(vision=False):
    return LocalOnly()


def describe(*args, **kwargs):
    raise ProviderError("disabled")
