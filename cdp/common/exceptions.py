"""Domain-specific exceptions for the clinical decision platform."""


class CDPError(Exception):
    """Base exception for all platform errors."""


class ConfigurationError(CDPError):
    """Raised when configuration is missing or invalid."""


class KafkaConnectionError(CDPError):
    """Raised when Kafka producer/consumer operations fail."""


class StorageError(CDPError):
    """Raised when MinIO or lakehouse write/read operations fail."""


class SerializationError(CDPError):
    """Raised when event serialization or deserialization fails."""


class ProcessingError(CDPError):
    """Raised when Spark feature engineering or feature store operations fail."""


class ModelServingError(CDPError):
    """Raised when model loading or inference fails."""


class FeatureStoreUnavailableError(CDPError):
    """Raised when the feature store cannot be reached during serving."""
