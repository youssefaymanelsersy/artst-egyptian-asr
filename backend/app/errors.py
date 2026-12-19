class ModelUnavailableError(RuntimeError):
    """Raised when a requested model is not configured or cannot be loaded."""


class AudioValidationError(ValueError):
    """Raised when an uploaded file cannot be safely decoded as supported audio."""
