"""Excepciones de dominio. Cada una lleva un código estable para la capa HTTP."""
from __future__ import annotations


class DomainError(Exception):
    code = "DOMAIN_ERROR"
    http_status = 400

    def __init__(self, message: str, **details: object) -> None:
        super().__init__(message)
        self.message = message
        self.details = details


class ValidationError(DomainError):
    code = "VALIDATION_ERROR"
    http_status = 422


class IdempotencyConflictError(DomainError):
    """Misma Idempotency-Key con payload distinto, o ejecución aún en curso."""
    code = "IDEMPOTENCY_CONFLICT"
    http_status = 409


class SequenceLockError(DomainError):
    code = "SEQUENCE_LOCK_ERROR"
    http_status = 503


class InvalidStateTransitionError(DomainError):
    code = "INVALID_STATE_TRANSITION"
    http_status = 409


class StampingProviderError(DomainError):
    """Error del PAC. `transient=True` => reintentable con backoff."""
    code = "STAMPING_PROVIDER_ERROR"
    http_status = 502

    def __init__(self, message: str, *, transient: bool, reason: str = "PROVIDER_ERROR",
                 **details: object) -> None:
        super().__init__(message, transient=transient, reason=reason, **details)
        self.transient = transient
        self.reason = reason


class AccountingImbalanceError(DomainError):
    code = "ACCOUNTING_IMBALANCE"
    http_status = 500


class InsufficientBalanceError(DomainError):
    """Cobro mayor al saldo pendiente sin regla de sobrepago habilitada."""
    code = "INSUFFICIENT_BALANCE"
    http_status = 409
