"""Motor de cálculo fiscal, multimoneda y asientos contables.

Puro y determinista: sin I/O, sin reloj, sin aleatoriedad. Nunca usa float.

SUPUESTOS DOCUMENTADOS (todos configurables vía RoundingPolicy / TaxSpec):
  S1. El importe de partida (cantidad * precio) se redondea a `line_scale`.
  S2. El impuesto se calcula y redondea POR PARTIDA (criterio CFDI 4.0) y los
      totales son la suma de los importes ya redondeados. Así el XML cuadra
      exactamente con el encabezado.
  S3. El descuento global se prorratea entre partidas por método de resto mayor
      (largest remainder): la suma de prorrateos == descuento global exacto.
  S4. Conversión a moneda base: se convierte CADA componente (ingreso, IVA,
      retenciones...) y la cuenta por cobrar en base es la suma de ellos. El
      asiento cuadra por construcción; la diferencia contra convertir el total
      en bloque (centavos) queda visible en `base_rounding_delta`.
  S5. Pagos en distinta paridad generan diferencia cambiaria en la cuenta
      FX_DIFFERENCE, nunca una línea desbalanceada.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import (
    ROUND_DOWN, ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal, localcontext,
)
from typing import Iterable, Mapping, Sequence

from .errors import AccountingImbalanceError, ValidationError

ZERO = Decimal("0")
_MODES = {"HALF_UP": ROUND_HALF_UP, "HALF_EVEN": ROUND_HALF_EVEN, "DOWN": ROUND_DOWN}
_PREC = 60


# ----------------------------------------------------------------- utilidades
def to_decimal(value: object, field_name: str) -> Decimal:
    """Acepta Decimal, int o str. Rechaza float y bool (pérdida de precisión)."""
    if isinstance(value, bool) or isinstance(value, float):
        raise ValidationError(f"{field_name}: no se permite float/bool", field=field_name)
    try:
        d = value if isinstance(value, Decimal) else Decimal(str(value))
    except Exception as exc:  # decimal.InvalidOperation
        raise ValidationError(f"{field_name}: número inválido", field=field_name) from exc
    if not d.is_finite():
        raise ValidationError(f"{field_name}: debe ser finito", field=field_name)
    return d


def quantize(value: Decimal, scale: int, mode: str) -> Decimal:
    if mode not in _MODES:
        raise ValidationError(f"Modo de redondeo desconocido: {mode}")
    with localcontext() as ctx:
        ctx.prec = _PREC
        return value.quantize(Decimal(1).scaleb(-scale), rounding=_MODES[mode])


@dataclass(frozen=True)
class RoundingPolicy:
    line_mode: str = "HALF_UP"
    tax_mode: str = "HALF_UP"
    line_scale: int = 2     # decimales de la moneda del documento
    base_scale: int = 2     # decimales de la moneda base
    fx_scale: int = 6

    @staticmethod
    def from_tenant(cfg: Mapping[str, object]) -> "RoundingPolicy":
        return RoundingPolicy(
            line_mode=str(cfg.get("line_mode", "HALF_UP")),
            tax_mode=str(cfg.get("tax_mode", "HALF_UP")),
            line_scale=int(cfg.get("line_scale", 2)),
            base_scale=int(cfg.get("base_scale", cfg.get("line_scale", 2))),
            fx_scale=int(cfg.get("fx_scale", 6)),
        )


# ------------------------------------------------------------------ entradas
@dataclass(frozen=True)
class TaxSpec:
    code: str                 # 'IVA16'
    tax_code: str             # '002'
    kind: str                 # TRANSFERRED | WITHHELD | LOCAL
    rate: Decimal = ZERO
    exempt: bool = False


@dataclass(frozen=True)
class LineInput:
    product_code: str
    unit_code: str
    description: str
    quantity: Decimal
    unit_price: Decimal
    discount: Decimal = ZERO
    taxes: tuple[TaxSpec, ...] = ()


@dataclass(frozen=True)
class InvoiceInput:
    currency: str
    base_currency: str
    exchange_rate: Decimal
    lines: tuple[LineInput, ...]
    global_discount: Decimal = ZERO


# ---------------------------------------------------------------- resultados
@dataclass(frozen=True)
class TaxResult:
    code: str
    tax_code: str
    kind: str
    exempt: bool
    rate: Decimal
    base: Decimal
    amount: Decimal


@dataclass(frozen=True)
class LineResult:
    line_no: int
    amount: Decimal
    discount: Decimal
    global_discount_share: Decimal
    taxable_base: Decimal
    taxes: tuple[TaxResult, ...]


@dataclass(frozen=True)
class TaxTotal:
    kind: str
    tax_code: str
    rate: Decimal
    exempt: bool
    base: Decimal
    amount: Decimal


@dataclass(frozen=True)
class InvoiceTotals:
    currency: str
    base_currency: str
    exchange_rate: Decimal
    lines: tuple[LineResult, ...]
    subtotal: Decimal
    discount_total: Decimal
    tax_transferred: Decimal
    tax_withheld: Decimal
    tax_local: Decimal
    total: Decimal
    tax_totals: tuple[TaxTotal, ...]

    @property
    def net_revenue(self) -> Decimal:
        return self.subtotal - self.discount_total


# ------------------------------------------------------------------- cálculo
def _allocate_global_discount(weights: Sequence[Decimal], global_discount: Decimal,
                              scale: int) -> list[Decimal]:
    """Prorrateo por resto mayor en unidades mínimas; suma exacta == global_discount."""
    if global_discount == ZERO:
        return [ZERO] * len(weights)
    total_w = sum(weights, ZERO)
    if total_w <= ZERO or global_discount > total_w:
        raise ValidationError("Descuento global mayor que la base descontable",
                              global_discount=str(global_discount), base=str(total_w))
    unit = Decimal(1).scaleb(-scale)
    with localcontext() as ctx:
        ctx.prec = _PREC
        raw = [global_discount * w / total_w for w in weights]
        floors = [r.quantize(unit, rounding=ROUND_DOWN) for r in raw]
        remainder_units = int(((global_discount - sum(floors, ZERO)) / unit).to_integral_value())
        order = sorted(range(len(weights)), key=lambda i: (-(raw[i] - floors[i]), i))
        shares = list(floors)
        for i in order:
            if remainder_units == 0:
                break
            if shares[i] + unit <= weights[i]:
                shares[i] += unit
                remainder_units -= 1
    if remainder_units != 0 or sum(shares, ZERO) != global_discount:
        raise ValidationError("No fue posible prorratear el descuento global exactamente")
    return shares


def calculate_invoice(inv: InvoiceInput, policy: RoundingPolicy) -> InvoiceTotals:
    if not inv.lines:
        raise ValidationError("La factura requiere al menos una partida")
    if inv.exchange_rate <= ZERO:
        raise ValidationError("exchange_rate debe ser > 0")
    if inv.currency == inv.base_currency and inv.exchange_rate != Decimal(1):
        raise ValidationError("En moneda base el tipo de cambio debe ser 1")
    fx = quantize(inv.exchange_rate, policy.fx_scale, "HALF_UP")
    if fx != inv.exchange_rate:
        raise ValidationError(f"exchange_rate admite máximo {policy.fx_scale} decimales")
    gd = to_decimal(inv.global_discount, "global_discount")
    if gd < ZERO:
        raise ValidationError("global_discount no puede ser negativo")

    amounts: list[Decimal] = []
    for n, ln in enumerate(inv.lines, 1):
        q, p, d = (to_decimal(ln.quantity, f"lines[{n}].quantity"),
                   to_decimal(ln.unit_price, f"lines[{n}].unit_price"),
                   to_decimal(ln.discount, f"lines[{n}].discount"))
        if q <= ZERO or p < ZERO or d < ZERO:
            raise ValidationError(f"Partida {n}: cantidad>0, precio>=0, descuento>=0", line=n)
        with localcontext() as ctx:
            ctx.prec = _PREC
            amt = quantize(q * p, policy.line_scale, policy.line_mode)
        if quantize(d, policy.line_scale, "HALF_UP") != d:
            raise ValidationError(f"Partida {n}: descuento con más decimales que la moneda", line=n)
        if d > amt:
            raise ValidationError(f"Partida {n}: descuento mayor que el importe", line=n)
        amounts.append(amt)

    if quantize(gd, policy.line_scale, "HALF_UP") != gd:
        raise ValidationError("global_discount con más decimales que la moneda")
    weights = [a - ln.discount for a, ln in zip(amounts, inv.lines)]
    shares = _allocate_global_discount(weights, gd, policy.line_scale)

    line_results: list[LineResult] = []
    groups: dict[tuple[str, str, Decimal, bool], list[Decimal]] = {}
    for n, (ln, amt, share) in enumerate(zip(inv.lines, amounts, shares), 1):
        base = amt - ln.discount - share
        tax_results = []
        for t in ln.taxes:
            if t.kind not in ("TRANSFERRED", "WITHHELD", "LOCAL"):
                raise ValidationError(f"Tipo de impuesto inválido: {t.kind}", line=n)
            rate = to_decimal(t.rate, f"lines[{n}].tax.rate")
            if not (ZERO <= rate <= Decimal(1)):
                raise ValidationError("La tasa debe estar entre 0 y 1", line=n)
            if t.exempt:
                tamt = ZERO
            else:
                with localcontext() as ctx:
                    ctx.prec = _PREC
                    tamt = quantize(base * rate, policy.line_scale, policy.tax_mode)
            tax_results.append(TaxResult(t.code, t.tax_code, t.kind, t.exempt, rate, base, tamt))
            g = groups.setdefault((t.kind, t.tax_code, rate, t.exempt), [ZERO, ZERO])
            g[0] += base
            g[1] += tamt
        line_results.append(LineResult(n, amt, ln.discount, share, base, tuple(tax_results)))

    subtotal = sum(amounts, ZERO)
    discount_total = sum((ln.discount for ln in inv.lines), ZERO) + gd

    def kind_sum(kind: str) -> Decimal:
        return sum((g[1] for (k, *_), g in groups.items() if k == kind), ZERO)

    transferred, withheld, local = kind_sum("TRANSFERRED"), kind_sum("WITHHELD"), kind_sum("LOCAL")
    total = subtotal - discount_total + transferred - withheld + local
    if total < ZERO:
        raise ValidationError("El total no puede ser negativo (retenciones exceden la base)")

    tax_totals = tuple(
        TaxTotal(k, code, rate, ex, g[0], g[1])
        for (k, code, rate, ex), g in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2]))
    )
    return InvoiceTotals(inv.currency, inv.base_currency, inv.exchange_rate, tuple(line_results),
                         subtotal, discount_total, transferred, withheld, local, total, tax_totals)


# ------------------------------------------------------------ libro diario
@dataclass(frozen=True)
class JournalLineSpec:
    account_code: str
    side: str                 # DEBIT | CREDIT
    amount_base: Decimal
    amount_doc: Decimal


@dataclass(frozen=True)
class JournalEntrySpec:
    event_type: str
    doc_currency: str
    base_currency: str
    exchange_rate: Decimal
    lines: tuple[JournalLineSpec, ...]
    base_rounding_delta: Decimal = ZERO   # (S4) informativo


def assert_balanced(lines: Iterable[JournalLineSpec]) -> None:
    d = c = dd = cd = ZERO
    for ln in lines:
        if ln.amount_base <= ZERO:
            raise AccountingImbalanceError("Línea contable con importe base <= 0")
        if ln.side == "DEBIT":
            d += ln.amount_base
            dd += ln.amount_doc
        elif ln.side == "CREDIT":
            c += ln.amount_base
            cd += ln.amount_doc
        else:
            raise AccountingImbalanceError(f"Lado inválido: {ln.side}")
    if d != c or dd != cd:
        raise AccountingImbalanceError(
            "Asiento descuadrado", debit_base=str(d), credit_base=str(c),
            debit_doc=str(dd), credit_doc=str(cd))


def _account(accounts: Mapping[str, str], role: str) -> str:
    try:
        return accounts[role]
    except KeyError as exc:
        raise ValidationError(f"Falta la cuenta contable para el rol {role}", role=role) from exc


def build_issuance_entry(t: InvoiceTotals, accounts: Mapping[str, str],
                         policy: RoundingPolicy, *, credit_note: bool = False,
                         event_type: str | None = None) -> JournalEntrySpec:
    """Emisión (ingreso) o nota de crédito (egreso, lados invertidos).

    Ingreso:  Dr CxC(total)  Dr Retenciones por recuperar | Cr Ingreso neto  Cr IVA  Cr Imp. locales
    """
    fx = t.exchange_rate

    def conv(v: Decimal) -> Decimal:
        with localcontext() as ctx:
            ctx.prec = _PREC
            return quantize(v * fx, policy.base_scale, policy.line_mode)

    revenue_role = "SALES_RETURNS" if credit_note else "REVENUE"
    components = [  # (rol, lado en ingreso, doc, base)
        (revenue_role, "CREDIT", t.net_revenue),
        ("VAT_PAYABLE", "CREDIT", t.tax_transferred),
        ("LOCAL_TAX_PAYABLE", "CREDIT", t.tax_local),
        ("WITHHOLDING_RECEIVABLE", "DEBIT", t.tax_withheld),
    ]
    flip = {"DEBIT": "CREDIT", "CREDIT": "DEBIT"}
    lines: list[JournalLineSpec] = []
    ar_base = ZERO  # CxC en base = suma firmada de componentes (S4)
    for role, side, doc in components:
        if doc == ZERO:
            continue
        base = conv(doc)
        ar_base += base if side == "CREDIT" else -base
        lines.append(JournalLineSpec(_account(accounts, role), side, base, doc))
    ar_side = "DEBIT"
    ar_line = JournalLineSpec(_account(accounts, "AR"), ar_side, ar_base, t.total)
    lines.insert(0, ar_line)
    if credit_note:
        lines = [JournalLineSpec(l.account_code, flip[l.side], l.amount_base, l.amount_doc) for l in lines]
    assert_balanced(lines)
    delta = ar_base - conv(t.total)
    return JournalEntrySpec(event_type or ("CREDIT_NOTE" if credit_note else "INVOICE_ISSUED"),
                            t.currency, t.base_currency, fx, tuple(lines), delta)


def build_reversal_entry(entry: JournalEntrySpec, event_type: str = "CANCELLATION") -> JournalEntrySpec:
    """Contra-asiento exacto (cancelación): mismos importes, lados invertidos."""
    flip = {"DEBIT": "CREDIT", "CREDIT": "DEBIT"}
    lines = tuple(JournalLineSpec(l.account_code, flip[l.side], l.amount_base, l.amount_doc)
                  for l in entry.lines)
    assert_balanced(lines)
    return JournalEntrySpec(event_type, entry.doc_currency, entry.base_currency,
                            entry.exchange_rate, lines, -entry.base_rounding_delta)


def build_payment_entry(*, amount_doc: Decimal, doc_currency: str, base_currency: str,
                        invoice_fx: Decimal, payment_fx: Decimal,
                        accounts: Mapping[str, str], policy: RoundingPolicy) -> JournalEntrySpec:
    """Cobro: Dr Caja (a paridad de pago) / Cr CxC (a paridad de la factura).

    La diferencia cambiaria va a FX_DIFFERENCE (Dr si pérdida, Cr si utilidad).
    """
    if amount_doc <= ZERO:
        raise ValidationError("El pago debe ser > 0")

    def conv(v: Decimal, fx: Decimal) -> Decimal:
        with localcontext() as ctx:
            ctx.prec = _PREC
            return quantize(v * fx, policy.base_scale, policy.line_mode)

    cash_base, ar_base = conv(amount_doc, payment_fx), conv(amount_doc, invoice_fx)
    lines = [
        JournalLineSpec(_account(accounts, "CASH"), "DEBIT", cash_base, amount_doc),
        JournalLineSpec(_account(accounts, "AR"), "CREDIT", ar_base, amount_doc),
    ]
    diff = cash_base - ar_base
    if diff > ZERO:      # cobré más pesos de los que tenía registrados: utilidad
        lines.append(JournalLineSpec(_account(accounts, "FX_DIFFERENCE"), "CREDIT", diff, ZERO))
    elif diff < ZERO:    # pérdida cambiaria
        lines.append(JournalLineSpec(_account(accounts, "FX_DIFFERENCE"), "DEBIT", -diff, ZERO))
    assert_balanced(lines)
    return JournalEntrySpec("PAYMENT", doc_currency, base_currency, payment_fx, tuple(lines))
