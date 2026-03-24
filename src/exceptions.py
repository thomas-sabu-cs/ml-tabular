"""Domain-specific exceptions for clearer error handling."""


class ConfigurationError(ValueError):
    """Raised when required configuration is missing or invalid."""


class DataLoadError(OSError):
    """Raised when tabular data cannot be loaded or is invalid."""
