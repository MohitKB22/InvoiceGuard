"""The synthetic world: one buyer, eight vendors, their rate cards and contract text.

Contracts are written like real master services agreements: rate clauses sit
next to distractors that also mention rates (overtime multipliers, late-payment
interest, GST), and two vendors have an amendment that changes a rate part-way
through the year. Retrieval has to find the clause that governs on the invoice
date, not merely a clause that mentions the item.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal

BUYER = {
    "name": "Northwind Retail Pvt Ltd",
    "gstin": "27AABCN1234F1Z5",
    "address": "4th Floor, Phoenix Market Tower, Viman Nagar, Pune 411014",
    "ap_email": "ap@northwind.example",
}

CONTRACT_START = date(2026, 1, 1)
CONTRACT_END = date(2027, 12, 31)


@dataclass(frozen=True)
class RateItem:
    sku: str
    name: str
    unit: str  # per <unit>
    rate: Decimal


@dataclass(frozen=True)
class Amendment:
    sku: str
    new_rate: Decimal
    effective: date


@dataclass(frozen=True)
class VendorSpec:
    vendor_id: str
    name: str
    short: str
    gstin: str
    email: str
    contact: str
    phone: str
    bank: str
    account_no: str
    ifsc: str
    address: str
    net_days: int
    invoice_prefix: str
    items: tuple[RateItem, ...]
    amendments: tuple[Amendment, ...] = field(default_factory=tuple)

    @property
    def contract_id(self) -> str:
        return f"MSA-{self.vendor_id}-2026"


D = Decimal

VENDORS: tuple[VendorSpec, ...] = (
    VendorSpec(
        "V1001", "Acme Consulting LLP", "ACME", "27AAKFA4821M1ZQ", "billing@acme-consulting.example",
        "Priya Sharma", "+91 98220 41736", "HDFC Bank", "50100234567890", "HDFC0001234",
        "Baner Road, Pune 411045", 45, "ACME/2026/",
        (
            RateItem("CONS-SR", "Senior Consultant", "hour", D("4500.00")),
            RateItem("CONS-JR", "Junior Consultant", "hour", D("2200.00")),
            RateItem("ARCH-LD", "Lead Architect", "hour", D("6500.00")),
        ),
        (Amendment("CONS-SR", D("4800.00"), date(2026, 7, 1)),),
    ),
    VendorSpec(
        "V1002", "Skyline Cloud Services Pvt Ltd", "SKY", "29AAQCS7712K1Z3", "invoices@skylinecloud.example",
        "Arjun Mehta", "+91 99001 22841", "ICICI Bank", "001405501234", "ICIC0000014",
        "Outer Ring Road, Bengaluru 560103", 30, "SKY-INV-",
        (
            RateItem("CLD-VM-M", "Managed VM (medium)", "instance-month", D("3200.00")),
            RateItem("CLD-STO", "Block storage", "GB-month", D("2.50")),
            RateItem("CLD-SUP", "Premium support plan", "month", D("25000.00")),
        ),
    ),
    VendorSpec(
        "V1003", "Rao Freight & Logistics", "RFL", "27AAGFR3390P1ZK", "accounts@raofreight.example",
        "Sunil Rao", "+91 97300 55128", "State Bank of India", "38912045671", "SBIN0004521",
        "Chakan MIDC, Pune 410501", 60, "RFL/26-27/",
        (
            RateItem("FRT-FTL", "Full truck load, Pune-Mumbai", "trip", D("18500.00")),
            RateItem("FRT-LTL", "Part load freight", "kg", D("14.00")),
            RateItem("WH-PAL", "Warehousing", "pallet-week", D("350.00")),
        ),
    ),
    VendorSpec(
        "V1004", "BrightSpark Facility Services", "BSF", "27AAHFB9081Q1Z7", "billing@brightspark.example",
        "Neha Kulkarni", "+91 98500 77310", "Axis Bank", "917020045612345", "UTIB0000123",
        "Kharadi, Pune 411014", 30, "BSF-",
        (
            RateItem("FAC-CLN", "Office cleaning", "month", D("85000.00")),
            RateItem("FAC-SEC", "Security guard", "shift", D("650.00")),
            RateItem("FAC-PEST", "Pest control", "visit", D("12000.00")),
        ),
        (Amendment("FAC-SEC", D("700.00"), date(2026, 4, 1)),),
    ),
    VendorSpec(
        "V1005", "Inkwell Office Supplies", "INK", "27AAEFI2264R1ZB", "sales@inkwell.example",
        "Rahul Deshpande", "+91 90110 34567", "Kotak Mahindra Bank", "7212345098", "KKBK0001761",
        "Shivajinagar, Pune 411005", 30, "INK-",
        (
            RateItem("OFF-A4", "A4 paper, 75 gsm", "ream", D("290.00")),
            RateItem("OFF-TON", "Toner cartridge", "unit", D("3450.00")),
            RateItem("OFF-CHR", "Ergonomic chair", "unit", D("7900.00")),
        ),
    ),
    VendorSpec(
        "V1006", "Pixel & Pine Marketing", "PNP", "27AAJFP6603S1ZD", "finance@pixelpine.example",
        "Ananya Iyer", "+91 98197 66402", "HDFC Bank", "50200087654321", "HDFC0000240",
        "Koregaon Park, Pune 411001", 45, "PNP-",
        (
            RateItem("MKT-CAMP", "Campaign management", "month", D("120000.00")),
            RateItem("MKT-DES", "Design services", "hour", D("3000.00")),
            RateItem("MKT-ADS", "Ad operations", "hour", D("2500.00")),
        ),
    ),
    VendorSpec(
        "V1007", "Tiffin Box Catering", "TBC", "27AAKFT5540T1ZE", "orders@tiffinbox.example",
        "Farhan Shaikh", "+91 93720 18455", "Bank of Maharashtra", "60123456789", "MAHB0000456",
        "Hadapsar, Pune 411028", 15, "TBC-",
        (
            RateItem("CAT-LUN", "Working lunch", "plate", D("180.00")),
            RateItem("CAT-SNK", "Evening snacks", "plate", D("60.00")),
            RateItem("CAT-EVT", "Event catering package", "event", D("45000.00")),
        ),
    ),
    VendorSpec(
        "V1008", "Vertex Data Labs", "VDL", "29AAMCV1187U1ZF", "ar@vertexdata.example",
        "Kavya Nair", "+91 99860 12093", "Yes Bank", "002281300012345", "YESB0000022",
        "HSR Layout, Bengaluru 560102", 45, "VDL-",
        (
            RateItem("DATA-LBL", "Image labelling", "item", D("12.00")),
            RateItem("DATA-QA", "Label QA review", "item", D("9.00")),
            RateItem("DATA-PM", "Project manager", "hour", D("3800.00")),
        ),
    ),
)


def fmt_inr(amount: Decimal) -> str:
    """Indian digit grouping: 1,20,000.00"""
    q = f"{amount:.2f}"
    whole, frac = q.split(".")
    neg = whole.startswith("-")
    whole = whole.lstrip("-")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        whole = ",".join(groups + [tail])
    return f"{'-' if neg else ''}{whole}.{frac}"


def rate_section(v: VendorSpec, sku: str) -> str:
    for i, item in enumerate(v.items, start=1):
        if item.sku == sku:
            return f"3.{i}"
    raise KeyError(sku)


def rate_clause_id(v: VendorSpec, sku: str, on: date) -> str:
    """The clause that governs the rate for ``sku`` on date ``on``."""
    for k, am in enumerate(v.amendments, start=1):
        if am.sku == sku and on >= am.effective:
            return f"{v.contract_id}#A{k}.1"
    return f"{v.contract_id}#{rate_section(v, sku)}"


def rate_on(v: VendorSpec, sku: str, on: date) -> Decimal:
    for am in v.amendments:
        if am.sku == sku and on >= am.effective:
            return am.new_rate
    return next(i.rate for i in v.items if i.sku == sku)


def contract_text(v: VendorSpec) -> str:
    """Render the vendor's MSA as plain text with numbered clauses."""
    n = len(v.items)
    lines: list[str] = [
        f"CONTRACT_ID: {v.contract_id}",
        f"VENDOR_ID: {v.vendor_id}",
        "TITLE: Master Services Agreement",
        f"EFFECTIVE: {CONTRACT_START.isoformat()}",
        "---",
        "1.1 Parties",
        f"This Master Services Agreement is made between {BUYER['name']} (the \"Buyer\") and "
        f"{v.name}, GSTIN {v.gstin} (the \"Supplier\").",
        "",
        "1.2 Definitions",
        "\"Purchase Order\" means a written order issued by the Buyer through its ERP system. "
        "\"Charges\" means the amounts payable for goods and services under clause 3.",
        "",
        "2.1 Term",
        f"This Agreement is effective from {CONTRACT_START.isoformat()} and continues until "
        f"{CONTRACT_END.isoformat()} unless terminated earlier under clause 10.",
        "",
        "2.2 Renewal",
        "The parties may renew this Agreement by mutual written agreement no later than sixty days "
        "before the end of the Term.",
        "",
    ]
    for i, item in enumerate(v.items, start=1):
        lines += [
            f"3.{i} Rate - {item.name} ({item.sku})",
            f"The Supplier shall charge INR {fmt_inr(item.rate)} per {item.unit} for {item.name} "
            f"({item.sku}). This rate is effective from {CONTRACT_START.isoformat()}.",
            "",
        ]
    lines += [
        f"3.{n + 1} Out-of-Hours Work",
        "Work performed outside business hours at the Buyer's written request is charged at 1.25 "
        "times the applicable rate in this clause 3. Out-of-hours work must be itemised separately.",
        "",
        f"3.{n + 2} Expenses",
        "Pre-approved expenses are reimbursed at cost without mark-up and must be supported by "
        "receipts. Expenses are not chargeable unless approved in writing in advance.",
        "",
        f"3.{n + 3} Taxes",
        "Goods and Services Tax is charged at the prevailing statutory rate in addition to the "
        "Charges and shown separately on each invoice.",
        "",
        "4.1 Payment Terms",
        f"The Buyer shall pay each undisputed invoice within {v.net_days} days of the invoice date "
        f"(Net {v.net_days}). An invoice stating shorter payment terms does not vary this clause.",
        "",
        "4.2 Late Payment",
        "Undisputed amounts that remain unpaid after the due date accrue simple interest at 1% per "
        "month until paid.",
        "",
        "4.3 Disputed Amounts",
        "The Buyer may withhold any amount it disputes in good faith, provided it notifies the "
        "Supplier of the dispute and its reasons within fifteen days of receiving the invoice.",
        "",
        "5.1 Purchase Order Authorisation",
        "The Supplier shall invoice only for goods, services and quantities authorised on a valid "
        "Purchase Order. Quantities in excess of the Purchase Order require a written change order "
        "before they may be invoiced.",
        "",
        "5.2 Acceptance",
        "Deliverables are deemed accepted ten business days after delivery unless the Buyer "
        "notifies the Supplier of a material defect.",
        "",
        "6.1 Invoice Requirements",
        "Each invoice shall reference a valid Purchase Order number issued to the Supplier, show "
        "the Supplier's GSTIN, and itemise Charges using the item codes in clause 3.",
        "",
        "6.2 Duplicate Invoices",
        "Each invoice shall carry a unique invoice number. The Buyer is not liable to pay an invoice "
        "that duplicates an invoice already submitted, and any resubmission must reference the "
        "original invoice number.",
        "",
        "6.3 Invoice Submission",
        f"Invoices are submitted by email to {BUYER['ap_email']} or through the Buyer's supplier "
        "portal, as a PDF document.",
        "",
        "7.1 Price Adjustment",
        "The rates in clause 3 are fixed for the Term. Any change to a rate requires a signed "
        "amendment to this Agreement and applies only from its stated effective date.",
        "",
        "8.1 Confidentiality",
        "Each party shall keep the other party's confidential information secret and use it only "
        "to perform this Agreement.",
        "",
        "9.1 Limitation of Liability",
        "Each party's total liability under this Agreement is limited to the Charges paid in the "
        "twelve months before the claim arose.",
        "",
        "10.1 Termination",
        "Either party may terminate this Agreement on ninety days' written notice. Charges for "
        "services performed before termination remain payable.",
        "",
        "11.1 Governing Law",
        "This Agreement is governed by the laws of India and the courts of Pune have exclusive "
        "jurisdiction.",
        "",
    ]
    for k, am in enumerate(v.amendments, start=1):
        item = next(i for i in v.items if i.sku == am.sku)
        lines += [
            f"A{k}.1 Amendment No. {k} - Revised Rate - {item.name} ({item.sku})",
            f"With effect from {am.effective.isoformat()}, the Supplier shall charge INR "
            f"{fmt_inr(am.new_rate)} per {item.unit} for {item.name} ({item.sku}), replacing the "
            f"rate in clause {rate_section(v, item.sku)} for work performed on or after that date.",
            "",
        ]
    return "\n".join(lines).rstrip() + "\n"
