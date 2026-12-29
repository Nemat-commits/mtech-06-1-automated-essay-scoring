"""Domain errors for Project 06.1."""

from __future__ import annotations

from typing import Any


class AppError(Exception):
    status_code: int = 400
    error_code: str = "APP_ERROR"

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def to_payload(self) -> dict[str, Any]:
        return {"error_code": self.error_code, "message": self.message, "details": self.details}


class EssayValidationError(AppError):
    status_code = 422
    error_code = "ESSAY_VALIDATION_ERROR"


class ResourceNotFoundError(AppError):
    status_code = 404
    error_code = "RESOURCE_NOT_FOUND"


class ModelNotReadyError(AppError):
    status_code = 503
    error_code = "MODEL_NOT_READY"


class InvalidRequestError(AppError):
    status_code = 400
    error_code = "INVALID_REQUEST"
