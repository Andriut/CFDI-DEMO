"""Pruebas del motor fiscal (Bloque 2). Compatibles con unittest y pytest."""
import random
import unittest
from decimal import Decimal as D

from app.domain.errors import AccountingImbalanceError, ValidationError
from app.domain.tax_engine import (
    InvoiceInput, JournalLineSpec, LineInput, RoundingPolicy, TaxSpec,
    assert_balanced, build_issuance_entry, build_payment_entry,
    build_reversal_entry, calculate_invoice,
)

POL = RoundingPolicy()
IVA16 = TaxSpec("IVA16", "002", "TRANSFERRED", D("0.16"))
IVA0 = TaxSpec("IVA0", "002", "TRANSFERRED", D("0"))
IVA_EX = TaxSpec("IVA_EXENTO", "002", "TRANSFERRED", D("0"), exempt=True)
ISR_RET = TaxSpec("ISR_RET10", "001", "WITHHELD", D("0.10"))
IVA_RET = TaxSpec("IVA_RET", "002", "WITHHELD", D("0.106667"))
ACC = {"AR": "1200", "CASH": "1000", "REVENUE": "4000", "VAT_PAYABLE": "2100",
       "WITHHOLDING_RECEIVABLE": "1300", "SALES_RETURNS": "4100",
       "LOCAL_TAX_PAYABLE": "2200", "FX_DIFFERENCE": "7000"}


def line(q, p, taxes=(IVA16,), disc="0"):
    return LineInput("01010101", "H87", "Item", D(q), D(p), D(disc), tuple(taxes))


def inv(lines, gd="0", cur="MXN", fx="1"):
    return InvoiceInput(cur, "MXN", D(fx), tuple(lines), D(gd))


class TaxEngineTests(unittest.TestCase):
    def test_basic_iva_rounding(self):
        r = calculate_invoice(inv([line("3", "33.33")]), POL)
        self.assertEqual(r.subtotal, D("99.99"))
        self.assertEqual(r.tax_transferred, D("16.00"))      # 15.9984 -> 16.00
        self.assertEqual(r.total, D("115.99"))

    def test_half_up_vs_half_even_is_configurable(self):
        l = inv([line("1", "0.25", taxes=(TaxSpec("X", "002", "TRANSFERRED", D("0.50")),))])
        up = calculate_invoice(l, POL)
        even = calculate_invoice(l, RoundingPolicy(tax_mode="HALF_EVEN"))
        self.assertEqual(up.tax_transferred, D("0.13"))
        self.assertEqual(even.tax_transferred, D("0.12"))

    def test_global_discount_prorated_exactly(self):
        r = calculate_invoice(inv([line("1", "33.33")] * 3, gd="10.00"), POL)
        shares = [l.global_discount_share for l in r.lines]
        self.assertEqual(sum(shares), D("10.00"))
        self.assertEqual(sorted(shares), [D("3.33"), D("3.33"), D("3.34")])
        self.assertEqual(r.discount_total, D("10.00"))

    def test_withholdings_reduce_total(self):
        r = calculate_invoice(inv([line("1", "1000", taxes=(IVA16, ISR_RET, IVA_RET))]), POL)
        self.assertEqual(r.tax_transferred, D("160.00"))
        self.assertEqual(r.tax_withheld, D("100.00") + D("106.67"))
        self.assertEqual(r.total, D("1000") + D("160") - D("206.67"))

    def test_exempt_and_zero_rate(self):
        r = calculate_invoice(inv([line("2", "50", taxes=(IVA_EX,)), line("1", "10", taxes=(IVA0,))]), POL)
        self.assertEqual(r.tax_transferred, D("0.00"))
        self.assertEqual(r.total, D("110.00"))
        self.assertTrue(any(t.exempt for t in r.tax_totals))

    def test_float_rejected(self):
        bad = InvoiceInput("MXN", "MXN", D(1), (LineInput("a", "b", "c", 1.5, D("1")),), D(0))
        with self.assertRaises(ValidationError):
            calculate_invoice(bad, POL)

    def test_discount_greater_than_amount_rejected(self):
        with self.assertRaises(ValidationError):
            calculate_invoice(inv([line("1", "10", disc="10.01")]), POL)
        with self.assertRaises(ValidationError):
            calculate_invoice(inv([line("1", "10")], gd="10.01"), POL)

    def test_fx_must_be_one_in_base_currency(self):
        with self.assertRaises(ValidationError):
            calculate_invoice(inv([line("1", "10")], fx="2"), POL)

    def test_issuance_entry_balanced_mxn(self):
        r = calculate_invoice(inv([line("1", "1000", taxes=(IVA16, ISR_RET))]), POL)
        e = build_issuance_entry(r, ACC, POL)
        assert_balanced(e.lines)
        ar = next(l for l in e.lines if l.account_code == "1200")
        self.assertEqual((ar.side, ar.amount_base, ar.amount_doc), ("DEBIT", r.total, r.total))

    def test_issuance_entry_balanced_usd_with_fx(self):
        r = calculate_invoice(inv([line("7", "19.99"), line("3", "5.55")], cur="USD", fx="17.234567"), POL)
        e = build_issuance_entry(r, ACC, POL)
        assert_balanced(e.lines)                        # no lanza
        self.assertLessEqual(abs(e.base_rounding_delta), D("0.03"))

    def test_credit_note_and_reversal_flip_sides(self):
        r = calculate_invoice(inv([line("2", "100")]), POL)
        e = build_issuance_entry(r, ACC, POL)
        nc = build_issuance_entry(r, ACC, POL, credit_note=True)
        rev = build_reversal_entry(e)
        ar_nc = next(l for l in nc.lines if l.account_code == "1200")
        ar_rev = next(l for l in rev.lines if l.account_code == "1200")
        self.assertEqual(ar_nc.side, "CREDIT")
        self.assertEqual(ar_rev.side, "CREDIT")
        self.assertTrue(any(l.account_code == "4100" for l in nc.lines))

    def test_payment_fx_difference_balanced(self):
        e = build_payment_entry(amount_doc=D("100"), doc_currency="USD", base_currency="MXN",
                                invoice_fx=D("17.00"), payment_fx=D("17.50"), accounts=ACC, policy=POL)
        assert_balanced(e.lines)
        fx = next(l for l in e.lines if l.account_code == "7000")
        self.assertEqual((fx.side, fx.amount_base), ("CREDIT", D("50.00")))
        loss = build_payment_entry(amount_doc=D("100"), doc_currency="USD", base_currency="MXN",
                                   invoice_fx=D("17.50"), payment_fx=D("17.00"), accounts=ACC, policy=POL)
        self.assertEqual(next(l for l in loss.lines if l.account_code == "7000").side, "DEBIT")

    def test_imbalance_detected_to_the_cent(self):
        lines = (JournalLineSpec("1200", "DEBIT", D("100.00"), D("100.00")),
                 JournalLineSpec("4000", "CREDIT", D("99.99"), D("100.00")))
        with self.assertRaises(AccountingImbalanceError):
            assert_balanced(lines)

    def test_missing_account_role_fails_loudly(self):
        r = calculate_invoice(inv([line("1", "10")]), POL)
        with self.assertRaises(ValidationError):
            build_issuance_entry(r, {"AR": "1200"}, POL)

    def test_deterministic(self):
        a = calculate_invoice(inv([line("3", "33.33")], gd="1.00"), POL)
        b = calculate_invoice(inv([line("3", "33.33")], gd="1.00"), POL)
        self.assertEqual(a, b)

    def test_randomized_invariants(self):
        rnd = random.Random(20260101)
        for _ in range(1500):
            n = rnd.randint(1, 8)
            lines = [line(f"{rnd.randint(1, 500)}.{rnd.randint(0, 999):03d}",
                          f"{rnd.randint(0, 9999)}.{rnd.randint(0, 99):02d}",
                          taxes=rnd.choice([(IVA16,), (IVA16, ISR_RET), (IVA0,), (IVA_EX,), ()]))
                     for _ in range(n)]
            gross = sum(l.amount for l in calculate_invoice(inv(lines), POL).lines)
            gd = (gross * D(rnd.randint(0, 30)) / D(100)).quantize(D("0.01"))
            cur, fx = rnd.choice([("MXN", "1"), ("USD", f"{rnd.randint(15, 25)}.{rnd.randint(0, 999999):06d}")])
            r = calculate_invoice(inv(lines, gd=str(gd), cur=cur, fx=fx), POL)
            self.assertEqual(sum(l.global_discount_share for l in r.lines), gd)
            self.assertEqual(r.total, r.subtotal - r.discount_total + r.tax_transferred
                             - r.tax_withheld + r.tax_local)
            self.assertEqual(sum(l.taxable_base for l in r.lines), r.subtotal - r.discount_total)
            if r.total > 0:
                assert_balanced(build_issuance_entry(r, ACC, POL).lines)


if __name__ == "__main__":
    unittest.main()
